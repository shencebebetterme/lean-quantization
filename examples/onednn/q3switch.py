"""Switch one Qwen3 integer projection output at a time and re-run the complete ARC question."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

from arc_capture import DIRECT, dispatch, words
from certificate import HERE, kernel_check
from check import require
from q3arc import (ARC, ROOT, SHAPES, SOURCE, VOCAB, diagnostic, digest, evaluate, questions,
                   report, vocabulary, write_json)
from q3dots import FOLDED, dot_theorems
import switch_records as compact
import switch_repeat
import switch_sweep as sweep


def graphs(args, dest):
    """Recreate both graphs deterministically, with both branches evaluated on identical inputs."""
    kernel = args.graphs / "kernel.so"
    plugin = report.load(args.graphs / "q3fold.json")["plugin"]["build"]
    require(plugin["with_onednn"] and digest(kernel) == plugin["plugin_sha256"]
            and digest(ARC.parent / "avx2/kernel.cc") == plugin["source_sha256"], "wrong plugin")
    direct, hybrid = dest / "direct.onnx", dest / "switch.onnx"
    proof = diagnostic(args.cache / SOURCE, direct)
    sweep.build(direct, hybrid)
    if args.repeat:
        switch_repeat.remove_taps(hybrid, dest / "untapped.onnx")
        proof["untapped_sha256"] = digest(dest / "untapped.onnx")
    return dict(**proof, hybrid_sha256=digest(hybrid), plugin_sha256=digest(kernel))


def launch(args):
    args.output.mkdir(parents=True)
    graphs(args, args.output)

    def execute(key):
        env = {k: v for k, v in os.environ.items() if not k.startswith(("DNNL_", "ONEDNN_"))}
        env.update(ONEDNN_VERBOSE="1", ONEDNN_MAX_CPU_ISA="AVX2")
        if key in sweep.SAMPLES:
            script, log_path = "switch_sweep.py", f"{key}.log"
            extra = ["--dots", args.dots, "--sample", str(key)]
        else:
            script, log_path = "switch_repeat.py", f"{key}.repeat.log"
            extra = ["--case", key]
        cmd = [sys.executable, HERE / script, "--cache", args.cache, "--graphs", args.graphs,
               "--output", args.output, *extra]
        print(script, key, flush=True)
        with (args.output / log_path).open("w") as log:
            subprocess.run(cmd, env=env, stdout=log, check=True)

    with ThreadPoolExecutor(args.jobs) as pool:
        list(pool.map(execute, sweep.SAMPLES))
        if args.repeat:
            list(pool.map(execute, switch_repeat.KEYS))


def certificate(witnesses, answers):
    """Check the entire centered dot, exactly one clipped word and the answer transition."""
    parts, roots = dot_theorems(witnesses)
    scope = (HERE / "ChoiceScope.lean").read_text().splitlines()
    imports = [line for line in scope if line.startswith("import ")]
    parts.insert(0, "\n".join(["import Quantization.Choice", *imports]))
    parts.append("""
def countClips : Nat → Nat → Nat → Nat
  | 0, _, _ => 0
  | n+1, a, w =>
    let t := scan 0 1 a w
    (if t.raw = t.clipped then 0 else 1) + countClips n (a/65536) (w/65536)
""")
    for key in sorted(witnesses):
        e, _, _ = witnesses[key]
        row = answers[key]
        rec = hex(int.from_bytes(row, "little"))
        radius = report.prove.bound(row)[0]
        require(row[2] != row[3], "no answer switch")
        parts.append(f"""
theorem isolated{key} :
    countClips {e['k']//2} a{key} b{key} = 1 ∧
    ({e['observed']} : Int) - ({e['exact']}) = ({e['clipped']}) - ({e['raw']}) := by
  decide +kernel

theorem changed{key} :
    let r := {rec}
    Quantization.Choice.check {radius} r = true ∧
    Quantization.Choice.check ({radius}+1) r = false ∧
    (Quantization.Choice.recompute r).recode = {row[2]} ∧
    (Quantization.Choice.recompute r).raw = {row[3]} ∧
    Quantization.Choice.label r = {row[1]} := by
  decide +kernel
""")
        roots.extend([f"OneDNN.Arc.isolated{key}", f"OneDNN.Arc.changed{key}"])
    parts.append("end OneDNN.Arc")
    parts.extend(line for line in scope if not line.startswith("import "))
    roots.extend(["Quantization.Choice.check_iff", "Quantization.Choice.Valid.breaks"])
    roots.extend(["OneDNN.Intervention." + key for key in ("toggle_eq", "prune", "requires_clip")])
    return kernel_check("\n".join(parts), roots, None, "Qwen3 cell switches and exact answer margins")


def confirm(runtime, sites, feed, e, direct, reference):
    """Replay the selected trial in a fresh session with one Boolean changed."""
    for _, key, _, w in sites:
        feed[key] = np.full((1, e["m"], w.shape[1]), direct, dtype=bool)
    name, mask, taps, weight = sites[e["site"]]
    r, j = e["row"], e["column"]
    names = ["logits", *taps]
    before = runtime.run(names, feed)
    feed[mask][0, r, j] = not direct
    after = runtime.run(names, feed)
    require(sha256(before[0][0, -1]).hexdigest() == reference
            and sha256(after[0][0, -1]).hexdigest() == e["logits_sha256"], "different replay logits")
    require(all(np.array_equal(b, a) for b, a in zip(before[1:-1], after[1:-1], strict=True))
            and np.count_nonzero(before[-1] != after[-1]) == 1, "expected a single changed result")
    _, act, z, pair, exact, selected = before
    require(np.array_equal(selected, pair if direct else exact)
            and after[-1][0, r, j] == (exact if direct else pair)[0, r, j], "wrong mask polarity")
    observed = sweep.cell(name, e["site"], r, j, act, z.item(), weight, int(pair[0, r, j]), int(exact[0, r, j]))
    require(all(e[k] == v for k, v in observed.items()), "changed site or operands")
    return act[0, r].tobytes(), weight[:, j].tobytes()


def checked(path, record, ref, q, codes, direct):
    info = report.load(path / "result.json")
    trials = list(sweep.RECORD.iter_unpack((path / "trials.bin").read_bytes()))
    n = 1 + len(trials)
    require(info["count"] == n-1 and info["direct"] == direct and info["length"] == len(q[-1])
            and info["answer"] == ref["answer"] == record[2+int(direct)]
            and info["baseline"] == ref["final_logits_sha256"], "incorrect sweep baseline")
    if direct:
        require(n-1 == ref["changed"], "wrong direct candidates")
    logits = words(path / "full.f32", n, VOCAB)
    offset = 4 + 20*int(direct)
    baseline = record[offset:offset+20]
    pad = bytes.fromhex("ffff7fff")
    scores = baseline + b"".join(t[-1]+pad for t in trials)
    (path / "choices.f32").write_bytes(scores)
    predictions = np.asarray(info["observed"], "<i4")
    predictions.tofile(path / "predicted.i32")
    require(sha256(logits[0]).hexdigest() == info["baseline"] and predictions.shape == (n,),
            "incorrect first row or answer count")
    config = dict(final_logits_sha256=digest(path / "full.f32"), answer_ids=codes, vocab=VOCAB)
    _, extraction = report.full_check(path, config, [q]*n)
    greedy, tokens = vocabulary(path, logits)
    require(int(tokens[0]) == ref["unrestricted"], "wrong free-token baseline")
    packed = b"".join(compact.RECORD.pack(*trial, int(tok))
                      for trial, tok in zip(trials, tokens[1:], strict=True))
    stats = compact.analyze(packed, info["answer"], ref["unrestricted"], len(q[-1]))
    e = info["witness"]
    require((e is None) == (stats["first"] is None), "unexpected witness")
    if e:
        idx = e["index"]
        require(idx == stats["first"] and sha256(logits[idx+1]).hexdigest() == e["logits_sha256"]
                and predictions[idx+1] == e["answer"] and trials[idx][-1].hex() == e["scores"],
                "unexpected intervention output")
    run = dict(stats=stats, baseline=info["baseline"], length=info["length"], answer=info["answer"],
               records_sha256=sha256(packed).hexdigest(), witness=e, extraction=extraction,
               final_logits_sha256=config["final_logits_sha256"], vocabulary=greedy)
    return run, packed, baseline


def reversed_run(out, key, graph, run):
    """Recover the second run's logit digest from the first capture in the new execution order."""
    folder = out / key
    info = report.load(folder / "repeat.json")
    count = run["stats"]["cells"]
    data = words(folder / "full.f32", count+1, VOCAB)
    expected = sha256()
    for idx in (0, 0, *range(count, 0, -1), 0):
        expected.update(data[idx])
    controls = {tuple(x[:3]) for x in sweep.RECORD.iter_unpack((folder / "trials.bin").read_bytes())}
    omitted = next((i, 0, 0) for i in range(len(switch_repeat.SHAPES)*28) if (i, 0, 0) not in controls)
    require(info["untapped_sha256"] == graph["untapped_sha256"]
            and info["reverse_sha256"] == expected.hexdigest() and info["rows"] == count+3
            and tuple(info["control"]) == omitted, "repeat differs from original logits or controls")
    with (out / f"{key}.repeat.log").open() as log:
        info["dispatch"] = dispatch(log, [run["length"]]*info["rows"], SHAPES)
    return info


def verify(args):
    out = args.output
    subprocess.run(["lake", "--wfail", "build", "qgreedy", "Quantization.Choice",
                    "Quantization.Pair.Column"], cwd=ROOT, check=True)
    with TemporaryDirectory(dir=out) as tmp:
        graph = graphs(args, Path(tmp))
    require(digest(out / "direct.onnx") == graph["model_sha256"]
            and digest(out / "switch.onnx") == graph["hybrid_sha256"], "changed control graph")
    if args.repeat:
        require(digest(out / "untapped.onnx") == graph["untapped_sha256"], "changed repeat graph")
    sites = sweep.matrices(out / "direct.onnx")
    require([b.shape for _, _, _, b in sites] == list(compact.SHAPES)*28, "unexpected node order")
    runtime = evaluate.session(out / "switch.onnx", 4, args.graphs / "kernel.so", False)
    tokenizer = (args.cache / SOURCE).parents[1] / "tokenizer.json"
    qs, _, meta = questions(args.cache, tokenizer, None)
    archive = (ARC / "evidence/q3.bin").read_bytes()
    require(sha256(archive).hexdigest() == report.load(ARC / "evidence/proofs.json")["q3"]["all"]["records_sha256"],
            "unexpected answer certificate")
    dots = report.load(args.dots)
    runs, logs, witnesses, answers = {}, {}, {}, {}
    table = bytearray()
    for sample in sweep.SAMPLES:
        lengths = []
        q = qs[sample]
        source = archive[44*sample:44*(sample+1)]
        for direct, mode in ((False, FOLDED), (True, DIRECT)):
            key = f"{sample}-{int(direct)}"
            print("Checking", key, flush=True)
            ref = dots["runs"][mode][str(sample)]
            run, packed, initial = checked(out / key, source, ref, q, meta["answer_ids"], direct)
            lengths.extend([len(q[-1])]*(run["stats"]["cells"]+1))
            table.extend(packed)
            runs[key] = run
            if args.repeat:
                run["repeat"] = reversed_run(out, key, graph, run)
            e = run["witness"]
            if e:
                x = sweep.inputs(runtime, q[-1])
                a, w = confirm(runtime, sites, x, e, direct, run["baseline"])
                require(a == (out / key / "a.u8").read_bytes() and w == (out / key / "b.i8").read_bytes()
                        and sha256(a).hexdigest() == e["activation_sha256"]
                        and sha256(w).hexdigest() == e["weight_sha256"], "different witness bytes")
                label = sample*10+int(direct)
                pair = bytes([3, q[3], run["answer"], e["answer"]]) + initial + bytes.fromhex(e["scores"]+"ffff7fff")
                witnesses[label] = e, a, w
                answers[label] = pair
                e["radius_units"] = str(report.prove.bound(pair)[0])
        with (out / f"{sample}.log").open() as log:
            logs[sample] = dispatch(log, lengths, SHAPES)
    del sites, runtime
    proof = certificate(witnesses, answers)
    summary = dict(graph=graph, sweeps=runs, dispatch=logs, proof=proof, records_sha256=sha256(table).hexdigest(),
                   arc_records_sha256=sha256(archive).hexdigest(), questions=list(sweep.SAMPLES))
    (out / "q3switch.bin").write_bytes(table)
    write_json(out / "q3dots.json", dots)
    write_json(out / "q3switch.json", summary)
    print(json.dumps(compact.replay(out), sort_keys=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("cache", "graphs", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--dots", type=Path, default=HERE / "evidence/q3dots.json")
    parser.add_argument("--jobs", type=int, choices=(1, 2, 3, 4), default=1)
    parser.add_argument("--repeat", action="store_true", help="also run all trials without taps in reverse order")
    parser.add_argument("--verify-only", action="store_true",
                        help="check local trial logs and replay the selected mask transitions")
    args = parser.parse_args()
    if not args.verify_only:
        launch(args)
    verify(args)


if __name__ == "__main__":
    main()
