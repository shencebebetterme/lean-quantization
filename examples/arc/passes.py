#!/usr/bin/env python3
"""Capture and audit all subsets of three optimizations on the original Qwen2.5 ONNX."""
import argparse
import filecmp
from hashlib import sha256
from pathlib import Path
import json
import subprocess
import sys

import numpy as np
import onnx
from tokenizers import Tokenizer

import report
import evaluate
import suite
from assets import digest, write_json
from lower import validate

HERE = Path(__file__).resolve().parent

DISABLE = {"norm": "SimplifiedLayerNormFusion", "scale": "MatMulScaleFusion",
           "div": "DivMulFusion", "rule": "Level1_RuleBasedTransformer"}
CUBE = ("on", "norm", "scale", "norm-scale", "div", "norm-div", "scale-div", "norm-scale-div")
CORE = tuple("stock-" + s for s in ("off", *CUBE))
EXTRA = ("stock-norm-scale-rule",) + tuple(
    f"{mode}-{s}" for mode in ("perm", "auto") for s in ("off", "scale-div", "norm-scale-rule"))


def policy(name):
    mode, spec = name.split("-", 1)
    disabled = [] if spec in ("off", "on") else [DISABLE[k] for k in spec.split("-")]
    return mode, spec != "off", disabled


def capture(args, names):
    evaluate.download(args.cache, offline=args.offline)
    tokenizer = args.cache / "qwen05/tokenizer.json"
    for name in names:
        mode, opt, disabled = policy(name)
        path = suite.artifact(args.cache, args.qwen, args.deploy, "qwen", mode)
        dest = args.input / name
        cmd = [sys.executable, HERE / "evaluate.py", "--output", dest, "--cache", args.cache,
               "--model", path, "--tokenizer", tokenizer, "--threads", str(args.threads),
               "--offline", "--capture", "--snapshot"]
        if opt:
            cmd += ["--optimized"]
        if args.limit:
            cmd += ["--limit", str(args.limit)]
        for key in disabled:
            cmd += ["--disable", key]
        print("Capturing", name, flush=True)
        subprocess.run(cmd, check=True)


def division_inputs(path):
    """Determine whether the integer or missing-axis cases apply to this export."""
    graph = onnx.load(path).graph
    initial = {t.name: t for t in graph.initializer}
    producer = {o: n for n in graph.node for o in n.output if o}
    found = []
    for n in graph.node:
        if n.op_type != "Div" or n.domain:
            continue
        numerator, denominator = n.input
        one = onnx.numpy_helper.to_array(initial[numerator])
        validate(one.shape == () and one.dtype == np.float32 and one.item() == 1
                 and producer[denominator].op_type == "Sqrt", f"unexpected Div at {n.name}")
        found.append(n.name)
    validate(len(set(found)) == len(found) == 49, "wrong number of floating scalar reciprocals")
    return sorted(found)


def plan(path):
    """Audit every constant and activation edge in the 168 quantized projections."""
    tool = HERE / "policy_graph.py"
    return json.loads(subprocess.check_output([sys.executable, tool, path]))


def same_bytes(a, b):
    return all(filecmp.cmp(a / filename, b / filename, shallow=False)
               for filename in ("full.f32", "choices.f32", "predicted.i32"))


def compare(a, b, meta, rows):
    """Count changes over the full vocabulary, including scores outside the options."""
    shape = (rows, meta["vocab"])
    base = np.memmap(a / "full.f32", "<u4", "r", shape=shape)
    test = np.memmap(b / "full.f32", "<u4", "r", shape=shape)
    changed = different = 0
    for i in range(0, rows, 32):
        unequal = base[i:i+32] != test[i:i+32]
        changed += int(unequal.any(axis=1).sum())
        different += int(unequal.sum())
    validate((different == 0) == same_bytes(a, b), "inconsistent complete equality")
    return {"changed_vocabulary_rows": changed, "changed_words": different}

def check(args, names):
    evaluate.download(args.cache, offline=True)
    source = args.cache / "qwen05/onnx/model_int8.onnx"
    token = args.cache / "qwen05/tokenizer.json"
    pin, graph = report.pinned("qwen", "stock")
    validate(digest(token) == pin and digest(source) == graph[source.name]["sha256"], "wrong source or tokenizer")
    tok = Tokenizer.from_file(str(token))
    codes = evaluate.labels(tok)
    qs = list(evaluate.examples(args.cache, tok, codes, args.limit))
    baseline = args.input / "stock-off"
    runs, predicted, scores = {}, {}, {}
    original = plan(source)
    plans = {"stock": original["projection_inputs_sha256"]}
    for name in names:
        mode, enabled, disabled = policy(name)
        path = args.input / name
        info, predicted[name], scores[name] = report.checked_mode(
            "qwen", mode, path, qs, codes, enabled, disable=disabled)
        snapshot = path / "compiled.onnx"
        validate(digest(snapshot) == info["snapshot_sha256"], f"modified compiled graph {name}")
        inventory = plan(snapshot)
        identity = inventory["projection_inputs_sha256"]
        validate(identity == plans.setdefault(mode, identity), f"projection changed at {name}")
        runs[name] = {**info, "inventory": inventory, **compare(baseline, path, info, len(qs))}
        print("Checked", name, len(qs), "rows,", runs[name]["changed_words"], "changed word(s)", flush=True)
    for key in ("threads", "prompts_sha256", "system", "vocab", "tokens", "answer_ids"):
        validate(all(x[key] == runs["stock-off"][key] for x in runs.values()), "mixed policies for " + key)
    # The shared transition format calls the left side "recode". Here it is
    # the untouched stock graph at ORT_DISABLE_ALL.
    transitions = report.transitions(qs, {**predicted, "recode": predicted["stock-off"]},
                                      {**scores, "recode": scores["stock-off"]})
    del transitions["recode"]
    args.output.mkdir(parents=True)
    saved = {}
    for name in names:
        data = b"".join(report.compare("stock-off", name, qs, predicted, scores))
        h = sha256(data).hexdigest()
        if h not in saved:
            saved[h] = name
            (args.output / f"{name}.bin").write_bytes(data)
        runs[name]["paired"] = {"key": saved[h], "sha256": h}
    # Scope the minimum to all eight subsets of the three flags.
    compatible = [k for k in CORE[1:] if runs[k]["changed_words"] == 0]
    minimal = [k for k in compatible if not any(
        set(policy(j)[2]) < set(policy(k)[2]) for j in compatible)]
    data = dict(runs=runs, transitions=transitions, corpus=evaluate.SPLITS,
                scalar_divisions=division_inputs(source), source=original, exact=compatible,
                minimal=minimal, limit=args.limit)
    write_json(args.output / "policies.json", data)
    print("Minimal disabling sets (full vocabulary):", minimal)
    if args.expect_two:
        validate(compatible == ["stock-scale-div", "stock-norm-scale-div"]
                 and minimal == ["stock-scale-div"], "policy changed on this CPU or compiler build")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["capture", "check"])
    p.add_argument("--input", type=Path, required=True, help="directory of raw captures, created by capture")
    p.add_argument("--output", type=Path, help="new directory for the audited record")
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--qwen", type=Path)
    p.add_argument("--deploy", type=Path)
    p.add_argument("--controls", action="store_true", help="include the rule-group control, perm and auto")
    p.add_argument("--only", nargs="+", choices=CORE + EXTRA, help="capture particular runs in separate processes")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--limit", type=int, help="first N questions of each split")
    p.add_argument("--offline", action="store_true")
    p.add_argument("--expect-two", action="store_true", help="require the published minimum on this run")
    args = p.parse_args()
    names = CORE + EXTRA if args.controls else CORE
    if args.threads < 1 or (args.limit is not None and args.limit < 1):
        p.error("positive threads and limit required")
    if args.action == "capture":
        if any(policy(n)[0] != "stock" for n in (args.only or names)) and not (args.qwen and args.deploy):
            p.error("controls need --qwen and --deploy")
        capture(args, args.only or names)
    else:
        if args.only or not args.output:
            p.error("check requires --output and audits the whole policy family")
        check(args, names)


if __name__ == "__main__":
    main()
