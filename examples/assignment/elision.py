#!/usr/bin/env python3
"""Replay optimal gather elision, check the deployed graph and compare all ARC vocabulary rows."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ARC = HERE.parent / "arc"
DEPLOY = HERE.parent / "deploy" / "check.py"
sys.path.insert(0, str(ARC))
import report
from report import evaluate, suite, validate, digest, load, write_json


def same_bytes(a, b):
    if a.stat().st_size != b.stat().st_size:
        return False
    with a.open("rb") as left, b.open("rb") as right:
        while chunk := left.read(1 << 20):
            if chunk != right.read(len(chunk)):
                return False
        return not right.read(1)


def reference(family, cache, path):
    """Use the pinned tokenizer, corpus, recode graph and Lean extraction check."""
    evaluate.download(cache, offline=True)
    tokenizer = cache / suite.FOLDERS[family] / "tokenizer.json"
    validate(digest(tokenizer) == report.pinned(family, "recode")[0], "unexpected tokenizer")
    tok = report.Tokenizer.from_file(str(tokenizer))
    codes = evaluate.labels(tok)
    questions = list(evaluate.examples(cache, tok, codes, None))
    info, winners, scores = report.checked_mode(family, "recode", path, questions, codes, False)
    published = report.prove.read(ARC / "evidence" / f"{family}.bin")
    for row, q, winner, values in zip(published, questions, winners, scores, strict=True):
        validate(row[:3] == bytes((q[2]-1, q[3], int(winner))) and row[4:24] == values.tobytes(),
                 "the recode run differs from the published ARC evidence")
    return info


def compare(base, info, run, deployment):
    actual = load(run / "summary.json")
    validate("model.onnx" in deployment["candidate"] and actual["files"] == deployment["candidate"] and
             actual["model_proto_sha256"] == deployment["candidate"]["model.onnx"]["sha256"],
             "ARC ran on a different model")
    for key in ("protocol", "requests", "vocab", "answer_ids", "prompts_sha256", "tokens",
                "tokenizer_sha256", "threads", "system", "optimized", "plugin_sha256",
                "stats", "lean", *report.RESULTS):
        validate(info[key] == actual[key], f"different ARC field {key}")
    validate(not actual.get("disabled"), "unexpected optimizer settings")
    for name in ("choices.f32", "predicted.i32", "full.f32"):
        validate(same_bytes(base / name, run / name), f"different capture {name}")
    left, right = (report.pq.read_table(p / "decisions.parquet") for p in (base, run))
    validate(left.equals(right), "ARC row metadata differs")


def python_json(*args):
    return json.loads(subprocess.check_output([sys.executable, *args], cwd=ROOT))


def deployment(family, cache, out, reuse, jobs, threads):
    name = suite.DEPLOY[family]
    model = cache / suite.FOLDERS[family] / "onnx/model_int8.onnx"
    archive = HERE / "orders" / f"cover-{name}-activation.json"
    plan = out / "plan.json"
    summary = python_json(HERE / "ordercover.py", model, plan, "--elide", "--certificates", archive)
    layouts = ["--layouts", "--jobs", str(jobs)] if jobs else []
    lower = python_json(HERE / "witness.py", model, archive, "--elide", "--plan", plan, *layouts)
    write_json(out / "witness.json", lower)
    ordered, arc = reuse or (out / "ordered", out / "arc")
    args = [model, "--method", "order", "--plan", plan, "--candidate", ordered]
    if family == "q3":
        args.append("--ort-extensions")
    if not reuse:
        python_json(DEPLOY, "repair", *args)
    actual = python_json(DEPLOY, "verify", *args)
    validate(actual == load(ordered / "report.json"), "deployment report differs from re-verification")
    write_json(out / "verify.json", actual)
    validate(actual["source"] == report.pinned(family, "stock")[1] and
             actual["source"][model.name]["sha256"] == lower["model_sha256"] and
             actual["transform"]["plan_sha256"] == lower["plan_sha256"] == digest(plan),
             "source or schedule mismatch")
    changed = actual["transform"]["gathers"]
    tables = actual["transform"]["tables"]
    prices = [p["moved"] for p in actual["proof"]["tables"]]
    validate(actual["activation_groups"] == summary["groups"] and
             actual["checked"] == summary["projections"] and
             changed == summary["changed_sites"] == lower["minimum_changed_sites"] and
             tables == summary["nonidentity_tables"] == lower["minimum_nonidentity"] and
             sum(prices) == summary["minimum"] == lower["lower_bound"] and
             sorted(prices) == sorted(t for g in lower["groups"] for t in g["table_costs"]),
             "installed orders differ from the certified costs")
    for a, b in zip(summary["widths"], lower["groups"], strict=True):
        validate((a["k"], a["moved"], a["sites"], a["weights"]) ==
                 (b["k"], b["table_costs"], b["sites"], b["bytes"]), "inconsistent width")
    if not reuse:
        subprocess.run([sys.executable, ARC / "evaluate.py", "--model", ordered / "model.onnx",
                        "--cache", cache, "--tokenizer", cache / suite.FOLDERS[family] / "tokenizer.json",
                        "--output", arc, "--threads", str(threads), "--offline", "--capture"],
                       check=True, cwd=ROOT, stdout=sys.stderr)
    return actual, lower, arc


def run(family, cache, base, out, reuse, jobs):
    out.mkdir(parents=True, exist_ok=False)
    subprocess.run(["lake", "--wfail", "build", "qorderdual", "qorder", "qgreedy"],
                   cwd=ROOT, stdout=sys.stderr, check=True)
    info = reference(family, cache, base)
    actual, lower, arc = deployment(family, cache, out, reuse, jobs, info["threads"])
    compare(base, info, arc, actual)
    # K bytes per changed site for one row of an explicit U8 gather.
    sites = lower["groups"]
    before = sum(g["k"] * g["sites"] for g in sites)
    after = sum(g["k"] * g["minimum_changed_sites"] for g in sites)
    result = dict(model=suite.DEPLOY[family], source=actual["source"], reference=info["files"],
                  candidate=actual["candidate"],
                  plan_sha256=actual["transform"]["plan_sha256"], projections=actual["checked"],
                  sites=actual["activation_groups"], gathers=actual["transform"]["gathers"],
                  tables=actual["transform"]["tables"], moved=lower["lower_bound"],
                  witness_bytes=sum(g["distinct_bytes_with_routes"] for g in sites),
                  gathered_width=after, omitted_width=before-after, arc={k: info[k] for k in
                  ("protocol", "optimized", "plugin_sha256", "requests", "tokens", "tokenizer_sha256",
                   "prompts_sha256", "stats", "vocab", "extraction",
                   "threads", "system", *report.RESULTS)})
    write_json(out / "result.json", result)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("family", choices=("qwen", "q3", "he"))
    p.add_argument("cache", type=Path, help="pinned model, tokenizer and ARC cache")
    p.add_argument("reference", type=Path, help="unoptimized ARC recode capture with full.f32")
    p.add_argument("output", type=Path, help="new directory for the plan, model and captures")
    p.add_argument("--reuse", nargs=2, type=Path, metavar=("ORDERED", "ARC"),
                   help="verify existing ordered graph and ARC capture without repeating inference")
    p.add_argument("--layouts", type=int, metavar="JOBS",
                   help="add complete matrix proofs using JOBS independent workers")
    args = p.parse_args()
    if args.layouts is not None and args.layouts < 1:
        p.error("--layouts requires a positive worker count")
    reuse = [p.resolve() for p in args.reuse] if args.reuse else None
    result = run(args.family, args.cache.resolve(), args.reference.resolve(), args.output.resolve(),
                 reuse, args.layouts)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
