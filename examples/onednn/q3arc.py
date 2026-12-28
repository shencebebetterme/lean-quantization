"""Run Qwen3 before and after producer folding on both complete ARC test splits."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer

from arc_capture import DIRECT, GROUPS, NAMES, choice_scope, differences, dispatch, recode, words
from certificate import kernel_check
from check import require
from q3route import PINS, SHAPES, SOURCE, diagnostic, route_dnnl
from assets import ROOT, digest, write_json

sys.path.insert(0, str(ROOT / "examples/arc"))
import report

ARC = report.HERE
evaluate = report.evaluate
HERE = Path(__file__).resolve().parent
VOCAB = 151936


def artifacts(cache, graphs, out, *, create=False):
    """Use the approved Qwen3 graphs and allow only the audited op registrations."""
    local = report.load(graphs / "q3fold.json")
    control = report.load(HERE / "evidence/q3fold.json")
    model = cache / SOURCE
    tokenizer = model.parents[1] / "tokenizer.json"
    require(digest(tokenizer) == PINS["assets"][str(tokenizer.relative_to(cache))], "wrong tokenizer")
    library = graphs / "kernel.so"
    build = local["plugin"]["build"]
    require(build["with_onednn"] and digest(library) == build["plugin_sha256"]
            and digest(HERE.parent / "avx2/kernel.cc") == build["source_sha256"], "wrong plugin")
    require(local["graph"] == control["graph"] and digest(model) == local["graph"]["checkpoint_sha256"]
            == PINS["graphs"]["stock"], "wrong checkpoint or graph transformation")
    for key in ("explicit", "folded"):
        require(digest(graphs / f"{key}.onnx") == local["graph"][key + "_sha256"], "wrong graph")
    folded = graphs / "dnnl.onnx"
    require(digest(folded) == local["plugin"]["model_sha256"] == control["plugin"]["model_sha256"],
            "wrong oneDNN candidate")
    explicit = out / "dnnl-explicit.onnx"
    direct = out / "dnnl-direct.onnx"
    if create:
        proof = route_dnnl(graphs / "explicit.onnx", explicit)
        write_json(out / "dnnl.json", proof)
        write_json(out / "direct.json", diagnostic(model, direct))
    else:
        with TemporaryDirectory(dir=out) as tmp:
            proof = route_dnnl(graphs / "explicit.onnx", Path(tmp) / "model.onnx")
            original = diagnostic(model, Path(tmp) / "direct.onnx")
        require(original == report.load(out / "direct.json") and digest(direct) == original["model_sha256"],
                "wrong oneDNN diagnostic control")
        require(proof == report.load(out / "dnnl.json") and digest(explicit) == proof["model_sha256"],
                "wrong oneDNN control")
    paths = {"ort-stock": model, "ort-explicit": graphs / "explicit.onnx",
             "ort-folded": graphs / "folded.onnx", "plain-stock": model,
             "dnnl-explicit": explicit, "dnnl-folded": folded, DIRECT: direct}
    return paths, tokenizer, library


def source_digests():
    """Identify the protocol and its host session independently of the model and plugin."""
    paths = (ARC / "evaluate.py", ROOT / "examples/avx2/workload.py", report.CHECKER,
             HERE / "kernel.hpp", HERE / "q3arc.py", HERE / "arc_capture.py")
    return {str(p.relative_to(ROOT)): digest(p) for p in paths}


def run(cache, graphs, out, jobs, offline, first):
    out.mkdir(parents=True)
    capture = source_digests()
    subprocess.run(["lake", "--wfail", "build", "qgreedy"], cwd=ROOT, check=True)
    evaluate.download(cache, offline)
    paths, tokenizer, library = artifacts(cache, graphs, out, create=True)

    def execute(key):
        require(source_digests() == capture, "capture sources changed before starting " + key)
        cmd = [sys.executable, ARC / "evaluate.py", "--model", paths[key], "--cache", cache,
               "--threads", "4", "--tokenizer", tokenizer, "--output", out / key, "--capture", "--offline"]
        env = {k: v for k, v in os.environ.items() if not k.startswith(("DNNL_", "ONEDNN_"))}
        if first is not None:
            cmd.extend(["--limit", str(first)])
        if key in GROUPS[0]:
            cmd.append("--optimized")
        if key.startswith("dnnl-"):
            cmd.extend(["--plugin", library])
            env["ONEDNN_VERBOSE"] = "1"
        print("Evaluating", key, flush=True)
        with (out / f"{key}.log").open("w") as log:
            subprocess.run(cmd, env=env, stdout=log, check=True)
        require(source_digests() == capture, "capture sources changed while running " + key)
        print("Captured", key, flush=True)

    with ThreadPoolExecutor(jobs) as pool:
        list(pool.map(execute, NAMES))
    write_json(out / "capture-sources.json", capture)


def questions(cache, tokenizer, first):
    evaluate.download(cache, offline=True)
    tok = Tokenizer.from_file(str(tokenizer))
    codes = evaluate.labels(tok)
    rows = list(evaluate.examples(cache, tok, codes, first))
    order = [(name, i) for name, count in evaluate.SIZE.items() for i in range(count)]
    selected = [i for i, (_, j) in enumerate(order) if first is None or j < first]
    require([(q[0], q[1]) for q in rows] == [order[i] for i in selected] and len(order) == 3548,
            "wrong split order")
    h = sha256()
    for _, _, _, _, ids in rows:
        h.update(np.asarray([len(ids), *ids], "<i4"))
    config = dict(protocol="plain-v1", tokenizer_sha256=digest(tokenizer), answer_ids=codes,
                  requests=len(rows), prompts_sha256=h.hexdigest(), tokens=sum(len(q[4]) for q in rows),
                  vocab=VOCAB, threads=4)
    return rows, selected, config


def vocabulary(path, logits):
    """Check first-index argmax on every complete row with the streaming Lean checker."""
    ids = np.argmax(logits.view("<f4"), axis=1).astype("<i4")
    with TemporaryDirectory() as tmp:
        dest = Path(tmp) / "tokens.i32"
        ids.tofile(dest)
        cmd = [ROOT / ".lake/build/bin/qgreedy", "--rows", path / "full.f32", dest, str(VOCAB)]
        verdict = json.loads(subprocess.check_output(cmd))
    require(verdict["accepted"] and verdict["vocab"] == VOCAB and verdict["rows"] == len(ids),
            "Lean rejected the full-vocabulary predictions")
    return dict(**verdict, ids_sha256=sha256(ids).hexdigest()), ids


def checked(key, out, model, plugin, qs, setup, records):
    """Bind each answer to the full vocabulary capture with the ARC suite's Lean checker."""
    path = out / key
    info = report.load(path / "summary.json")
    source = digest(model)
    config = dict(**setup, model_proto_sha256=source, optimized=key in GROUPS[0],
                  files={model.name: dict(sha256=source, bytes=model.stat().st_size)},
                  plugin_sha256=digest(plugin) if key.startswith("dnnl-") else None)
    require(all(info[f] == value for f, value in config.items()) and not info.get("disabled")
            and "snapshot_sha256" not in info, f"wrong run configuration for {key}")
    logits = words(path / "full.f32", len(qs), VOCAB)
    winners = np.fromfile(path / "predicted.i32", "<i4")
    scores = np.fromfile(path / "choices.f32", "<f4").reshape(len(qs), 5)
    require(sha256(winners).hexdigest() == info["predicted_sha256"]
            and sha256(scores).hexdigest() == info["scores_sha256"]
            and info["lean"]["accepted"] and info["lean"]["vocab"] == 5
            and info["lean"]["rows"] == len(qs), "incorrect choice capture")
    audit = recode(records, qs, winners, scores)
    exact, extraction = report.full_check(path, info, qs)
    rows = pq.read_table(path / "decisions.parquet").to_pylist()
    for i, (q, row, result) in enumerate(zip(qs, rows, exact, strict=True)):
        split, ordinal, width, gold, ids = q
        require(row == dict(sample_id=i, split=split, row=ordinal, choices=width, gold=gold,
                            prediction=int(winners[i]), length=len(ids),
                            last_sha256=sha256(logits[i]).hexdigest()), f"wrong metadata at {key}/{i}")
        require(result == [int(winners[i]), *map(report.prove.units, scores[i, :width])],
                f"Lean output mismatch at {key}/{i}")
    splits = {}
    start = 0
    for name, count in Counter(q[0] for q in qs).items():
        end = start + count
        correct = sum(int(winners[i]) == qs[i][3] for i in range(start, end))
        require(info["stats"][name] == dict(rows=count, correct=correct), "wrong split results")
        splits[name] = dict(rows=count, correct=correct, logits_sha256=sha256(logits[start:end]).hexdigest())
        start = end
    data = {k: info[k] for k in ("model_proto_sha256", "optimized", "plugin_sha256", *report.RESULTS)}
    data.update(splits=splits, extraction=extraction, vs_recode=audit)
    if key.startswith("dnnl-"):
        with (out / f"{key}.log").open() as log:
            data["dispatch"] = dispatch(log, [len(q[4]) for q in qs], SHAPES)
    data["vocabulary"], ids = vocabulary(path, logits)
    return data, info["system"], logits, ids


def ranges(qs):
    cut = sum(q[0] == "ARC-Challenge" for q in qs)
    return (("challenge", 0, cut), ("easy", cut, len(qs)), ("all", 0, len(qs)))


def bind_transitions(out, qs, records):
    """Rebuild both halves, including every padding byte, from real oneDNN runs."""
    before, after = "dnnl-folded", DIRECT
    answers = {k: np.fromfile(out / k / "predicted.i32", "<i4") for k in (before, after)}
    scores = {k: np.fromfile(out / k / "choices.f32", "<f4").reshape(len(qs), 5) for k in answers}
    rows = report.compare(before, after, qs, answers, scores)
    require(b"".join(rows) == records, "oneDNN scores or decisions differ from the ARC certificate")
    evidence = report.load(ARC / "evidence/proofs.json")["q3"]
    totals = {}
    for key, start, stop in ranges(qs):
        subset = rows[start:stop]
        observed = report.prove.counts(report.prove.summary(subset))
        fields = ("rows", "recode", "raw", "changed", "lost", "gained", "switched")
        result = dict(zip(fields, observed, strict=True))
        if len(qs) == 3548:
            require(result == evidence[key]["totals"] and
                    sha256(b"".join(subset)).hexdigest() == evidence[key]["records_sha256"],
                    "wrong certificate totals or split order")
        totals[key] = result
    return totals


def verify(cache, graphs, out, first):
    sources = source_digests()
    provenance = out / "capture-sources.json"
    capture = report.load(provenance) if provenance.is_file() else None
    if capture is not None:
        require(capture.keys() == sources.keys()
                and all(len(h) == 64 and all(c in "0123456789abcdef" for c in h) for h in capture.values()),
                "invalid capture source digests")
    subprocess.run(["lake", "--wfail", "build", "qgreedy", "Quantization.Choice",
                    "Quantization.Pair.Column"], cwd=ROOT, check=True)
    paths, tokenizer, plugin = artifacts(cache, graphs, out)
    qs, selected, setup = questions(cache, tokenizer, first)
    records = (ARC / "evidence/q3.bin").read_bytes()
    prior = report.load(ARC / "evidence/proofs.json")["q3"]["all"]
    require(sha256(records).hexdigest() == prior["records_sha256"], "wrong ARC certificate")
    records = b"".join(records[44*i:44*(i+1)] for i in selected)
    runs, systems, captured, ids = {}, {}, {}, {}
    for key in NAMES:
        print("Checking", key, flush=True)
        outcome = checked(key, out, paths[key], plugin, qs, setup, records)
        runs[key], systems[key], captured[key], ids[key] = outcome
    require(all(s == systems[NAMES[0]] for s in systems.values()), "different host or package versions")
    require(runs["plain-stock"]["vs_recode"] == dict(changed_scores=0, changed_winners=0),
            "unoptimized reference differs from the ARC certificate")
    comparisons = {}
    for baseline, explicit, folded in GROUPS:
        for key in (explicit, folded):
            delta = differences(captured[baseline], captured[key])
            comparisons[key] = dict(reference=baseline, **delta)
            require(delta["words"] == 0 and np.array_equal(ids[key], ids[baseline]),
                    f"full-vocabulary mismatch for {key} vs {baseline}: {delta}")
    levels = differences(captured["plain-stock"], captured["ort-stock"])
    diagnostic_run = report.load(out / "direct.json")
    diagnostic_run["vs_folded"] = differences(captured["dnnl-folded"], captured[DIRECT])
    diagnostic_run["transitions"] = bind_transitions(out, qs, records)
    pairs = np.column_stack((ids["dnnl-folded"], ids[DIRECT]))
    scope = {}
    for key, a, b in ranges(qs):
        scope[key] = choice_scope(records[44*a:44*b], pairs[a:b], setup["answer_ids"], VOCAB)
    roots = ["OneDNN.ChoiceScope." + t for t in ("tie", "disagree_iff", "classify", "changes")]
    scope["proof"] = kernel_check((HERE / "ChoiceScope.lean").read_text(), roots, None,
                                  "vocabulary and forced-choice tie rules")
    scope["tokens_sha256"] = sha256(pairs).hexdigest()
    pairs.tofile(out / "q3tokens.i32")
    lengths = [len(q[4]) for q in qs]
    inputs = dict(min=min(lengths), max=max(lengths), distinct=len(set(lengths)),
                  sha256=sha256(np.asarray(lengths, "<i4")).hexdigest())
    same_trace = len({d["dispatch"]["descriptors_sha256"] for d in runs.values() if "dispatch" in d}) == 1
    require(source_digests() == sources, "verification sources changed during replay")
    return dict(**setup, corpus=evaluate.SPLITS, split_order=list(evaluate.SIZE), lengths=inputs,
                same_primitive_sequence=same_trace, explicit_control=report.load(out / "dnnl.json"),
                widths=Counter(q[2] for q in qs), system=systems[NAMES[0]], runs=runs, choice_scope=scope,
                within_level=comparisons, stock_between_levels=levels, direct_control=diagnostic_run,
                arc_records_sha256=prior["records_sha256"], selected_records_sha256=sha256(records).hexdigest(),
                capture_sources_sha256=capture, verification_sources_sha256=sources)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--graphs", type=Path, required=True, help="q3fold.py output including the oneDNN plugin")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--jobs", type=int, default=1, choices=range(1, len(NAMES) + 1))
    p.add_argument("--first", type=int, help="smoke test with the first N questions from each split")
    p.add_argument("--offline", action="store_true")
    p.add_argument("--verify-only", action="store_true", help="recheck all seven local captures offline")
    args = p.parse_args()
    if args.first is not None and not 1 <= args.first <= min(evaluate.SIZE.values()):
        p.error("--first must be between 1 and 1172")
    if not args.verify_only:
        run(args.cache, args.graphs, args.output, args.jobs, args.offline, args.first)
    results = verify(args.cache, args.graphs, args.output, args.first)
    write_json(args.output / "q3arc.json", results)
    print(json.dumps(results["within_level"], sort_keys=True))


if __name__ == "__main__":
    main()
