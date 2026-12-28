#!/usr/bin/env python3
"""Bind ARC rollups to pinned prompts, model files, all final rows and exact decisions."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import struct
import subprocess
import tempfile

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer

import evaluate
import prove
import suite
from assets import ROOT, digest, write_json
from lower import validate

HERE = Path(__file__).resolve().parent
DEPLOY = HERE.parent/"deploy"
CHECKER = HERE.parent/"mlas/Choices.lean"
RESULTS = ("scores_sha256", "final_logits_sha256", "predicted_sha256")


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def pinned(family, key):
    """Use the same graph approvals checked by the model deployment experiments."""
    if family == "qwen":
        report = load(HERE.parent/"qwen/qwen.json")
        token = report["source"]["qwen05/tokenizer.json"]["sha256"]
        if key == "stock":
            source = report["source"]["qwen05/onnx/model_int8.onnx"]
            return token, {"model_int8.onnx": {k: source[k] for k in ("bytes", "sha256")}}
        if key == "auto":
            return token, load(DEPLOY/"evidence/qwen-auto.json")["candidate"]
        graph = report["graphs"]["variants"][key]
        return token, {f"{key}.onnx": {k: graph[k] for k in ("bytes", "sha256")}}
    source = load(DEPLOY/"assets.json")
    token = source[suite.FOLDERS[family]+"/tokenizer.json"]["sha256"]
    report = load(DEPLOY/"evidence"/f"{suite.DEPLOY[family]}.json")
    files = report["scan"]["source"] if key == "stock" else report["models"][key]["candidate"]
    return token, files


def full_check(path, info, questions):
    """Re-extract the choices in Lean, using each model's answer token IDs."""
    rows = len(questions)
    validate(digest(path/"full.f32") == info["final_logits_sha256"]
             and (path/"full.f32").stat().st_size == 4*rows*info["vocab"],
             "incomplete vocabulary capture")
    with tempfile.TemporaryDirectory() as tmp:
        dest = Path(tmp)
        (dest/"widths.u8").write_bytes(bytes(q[2] for q in questions))
        for src, name in [("full.f32", "answer.f32"), ("choices.f32", "answer.choices.f32"),
                          ("predicted.i32", "answer.pred.i32")]:
            (dest/name).symlink_to((path/src).resolve())
        cmd = ["lake", "env", "lean", "-DwarningAsError=true", "--run", CHECKER,
               "--codes", *map(str, info["answer_ids"]), str(info["vocab"]), dest, "answer"]
        checked, = json.loads(subprocess.check_output(cmd, cwd=ROOT))
        widths_hash = digest(dest/"widths.u8")
    validate(len(checked) == rows, "missing checked rows")
    return checked, dict(rows=rows, selected=sum(q[2] for q in questions),
                         vocabulary_values=rows*info["vocab"], widths_sha256=widths_hash,
                         units_sha256=sha256(json.dumps(checked, separators=(",", ":"))
                                              .encode("ascii")).hexdigest())


def checked_mode(family, mode, path, questions, codes, optimized, *, disable=()):
    token_hash, files = pinned(family, mode)
    return checked_capture(family, mode, path, questions, codes, optimized, token_hash, files,
                           disable=disable)


def checked_capture(family, mode, path, questions, codes, optimized, token_hash, files, *, disable=()):
    """Bind a run to independently pinned tokenizer and graph files."""
    info = load(path/"summary.json")
    n = len(questions)
    validate(info["protocol"] == "plain-v1" and info["requests"] == n
             and info.get("disabled", []) == sorted(disable)
             and info["answer_ids"] == codes and info["tokenizer_sha256"] == token_hash
             and info["optimized"] == optimized and info["files"] == files
             and [v["sha256"] for k, v in files.items() if k.endswith(".onnx")]
             == [info["model_proto_sha256"]]
             and bool(info["plugin_sha256"]) == (mode in suite.PLUGIN),
             f"invalid run configuration for {family}/{mode}")

    validate(digest(path/"choices.f32") == info["scores_sha256"] and
             digest(path/"predicted.i32") == info["predicted_sha256"] and
             (path/"choices.f32").stat().st_size == n*20 and
             (path/"predicted.i32").stat().st_size == n*4 and
             info["lean"]["accepted"] and info["lean"]["vocab"] == 5 and
             info["lean"]["rows"] == n, "wrong choice files")
    decisions, evidence = full_check(path, info, questions)
    scores = np.fromfile(path/"choices.f32", "<f4").reshape(n, 5)
    predicted = np.fromfile(path/"predicted.i32", "<i4")
    full = np.memmap(path/"full.f32", "<f4", "r", shape=(n, info["vocab"]))
    rows = pq.read_table(path/"decisions.parquet").to_pylist()
    message = sha256()
    stats = {}
    for i, (row, q, result) in enumerate(zip(rows, questions, decisions, strict=True)):
        split, ordinal, choices, gold, ids = q
        message.update(np.array([len(ids), *ids], "<i4").tobytes())
        best = int(predicted[i])
        validate(row == dict(sample_id=i, split=split, row=ordinal, choices=choices, gold=gold,
                             prediction=best, length=len(ids),
                             last_sha256=sha256(memoryview(full[i])).hexdigest()),
                 f"row metadata mismatch at {family}/{mode}/{i}")
        validate(result == [best, *map(prove.units, scores[i, :choices])],
                 "disagreement with exact Lean decision")
        part = stats.setdefault(split, dict(rows=0, correct=0))
        part["rows"] += 1
        part["correct"] += int(best == gold)
    validate(info["stats"] == stats and info["prompts_sha256"] == message.hexdigest()
             and info["tokens"] == sum(len(q[-1]) for q in questions), "split count mismatch")
    return dict(**info, extraction=evidence), predicted, scores


def compare(base, observed, questions, predicted, scores):
    before, after = predicted[base], predicted[observed]
    records = []
    for i, (_, _, n, gold, _) in enumerate(questions):
        header = struct.pack("4B", n-1, gold, int(before[i]), int(after[i]))
        records.append(header+scores[base][i].tobytes()+scores[observed][i].tobytes())
    return records


def histogram(values):
    return [int((values == j).sum()) for j in range(5)]


def transitions(questions, predictions, scores):
    output = {}
    for mode, ids in predictions.items():
        records = compare("recode", mode, questions, predictions, scores)
        per_split = {}
        for key in ("ARC-Challenge", "ARC-Easy", "overall"):
            at = [i for i, q in enumerate(questions) if key in {q[0], "overall"}]
            values = prove.counts(prove.summary([records[i] for i in at]))
            a = scores["recode"][at].view("<u4")
            b = scores[mode][at].view("<u4")
            per_split[key] = dict(zip(("rows", "recode", "correct", "changed", "lost", "gained",
                                       "switched"), values, strict=True),
                                  answers=histogram(ids[at]),
                                  changed_scores=int(np.count_nonzero(a != b)),
                                  changed_rows=int(np.count_nonzero((a != b).any(axis=1))))
        output[mode] = per_split
    return output


def proofs(records, full, certify):
    indexes = prove.SPLITS if full else {"subset": (0, len(records))}
    results = {}
    for key, (start, end) in indexes.items():
        part = records[start:end]
        if certify:
            with tempfile.TemporaryDirectory() as tmp:
                results[key] = prove.replay(part, start, Path(tmp))
        else:
            results[key] = prove.emit(part, start)[1]
    return results


def run(args):
    family = args.model
    modes = args.modes or suite.MODES[family]
    evaluate.download(args.cache, offline=True)
    tokenizer = args.cache/suite.FOLDERS[family]/"tokenizer.json"
    validate(digest(tokenizer) == pinned(family, "stock")[0], "wrong tokenizer file")
    tok = Tokenizer.from_file(str(tokenizer))
    codes = evaluate.labels(tok)
    qs = list(evaluate.examples(args.cache, tok, codes, args.limit))
    runs, predictions, scores = {}, {}, {}
    for key in modes:
        path = args.input/family/key
        runs[key], predictions[key], scores[key] = checked_mode(family, key, path, qs, codes,
                                                              args.optimized)
        print("Checked", family, key, len(qs), "requests", flush=True)
    for field in ["threads", "prompts_sha256", "system", "vocab", "tokens"]:
        validate(all(x[field] == runs["recode"][field] for x in runs.values()), "regime mismatch")
    validate(len({x["plugin_sha256"] for x in runs.values() if x["plugin_sha256"]}) == 1,
             "mixed plugins")

    if args.require_parity:
        for key, run in runs.items():
            if key == "stock":
                continue  # Stock signed operands can dispatch to a CPU-dependent kernel.
            anchor = "raw" if key in {"raw", "dnnl"} else "recode"
            validate(all(run[k] == runs[anchor][k] for k in RESULTS),
                     f"full logit or choice mismatch {key} vs {anchor}")
    comparison = transitions(qs, predictions, scores)
    records = compare("recode", "raw", qs, predictions, scores)
    evidence = proofs(records, args.limit is None, args.certify)
    result = dict(protocol="plain-v1", model=family, runs=runs, transitions=comparison,
                  width_counts=dict(Counter(q[2] for q in qs)), corpus=evaluate.SPLITS,
                  recode_vs_raw=evidence)

    args.output.mkdir(exist_ok=True, parents=True)
    (args.output/f"{family}.bin").write_bytes(b"".join(records))
    write_json(args.output/f"{family}.json", result)
    print(json.dumps(comparison["raw"], sort_keys=True))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", choices=suite.MODES)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--input", type=Path, required=True, help="suite.py output with full captures")
    p.add_argument("--output", type=Path, required=True, help="destination for .bin and .json")
    p.add_argument("--optimized", action="store_true")
    p.add_argument("--modes", nargs="+")
    p.add_argument("--limit", type=int)
    p.add_argument("--require-parity", action="store_true", help="check ordered/control identity")
    p.add_argument("--certify", action="store_true", help="replay transition proofs in Lean and Nanoda")
    args = p.parse_args()
    if args.modes and (not {"recode", "raw"} <= set(args.modes) <= set(suite.MODES[args.model])
                       or len(set(args.modes)) != len(args.modes)):
        p.error("choose distinct modes including recode and raw")
    if args.limit is not None and args.limit < 1:
        p.error("positive limit required")
    subprocess.run(["lake", "--wfail", "build", "Quantization.Choice"], cwd=ROOT, check=True)
    run(args)


if __name__ == "__main__":
    main()
