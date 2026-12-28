#!/usr/bin/env python3
"""Compare exact signed exports to deliberate approximations on the whole SST-2 split."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import random
import time

from run import WORK, build_lean
from sst2 import BATCH, HERE, N, acquire, digest, inputs, schedules, table, validate, write_json
from results import replay, save

import numpy as np
import onnx
import onnxruntime as ort

from compact import EXACT, POLICIES, export
from graphs import checked
from inference import session
from lower import CUSTOM

MODELS = dict(reference="recode", raw="full-raw", reduced="reduced", split="split")
COLUMNS = (*MODELS, "sparse", *POLICIES)
LINKS = [("reference", k) for k in COLUMNS if k != "reference"] + [
    ("clip", k) for k in ("large32", "large64", "ff1", "reduced")]
IDENTICAL = [("reference", k) for k in ("split", "sparse", *EXACT)]
SEED = 20261228
WARMUP = 3


def prepare(cache, out, verify=False):
    meta = checked(cache, out)
    folder = out / "repair"
    folder.mkdir(parents=True, exist_ok=True)
    paths = {k: out / f"{v}.onnx" for k, v in MODELS.items()}

    def put(name, body):
        path = folder / f"{name}.onnx"
        if verify:
            validate(path.read_bytes() == body, f"stale or modified {name} graph")
        else:
            path.write_bytes(body)
        paths[name] = path

    graph = onnx.load(paths["raw"])
    edits = [n for n in graph.graph.node if n.op_type == CUSTOM["raw"]]
    validate(len(edits) == 38, "unexpected custom graph")
    for node in edits:
        node.op_type = CUSTOM["sparse"]
    put("sparse", graph.SerializeToString(deterministic=True))
    stats = {}
    for key in POLICIES:
        body, report = export(out / "full.onnx", key)
        put(key, body)
        stats[key] = report
        print(f"{key:9s} {report['kept']:6d} kept   {report['side_macs']:12d} extra MACs", flush=True)
    profiles = dict(models={k: digest(p) for k, p in paths.items()}, stats=stats,
                    source=meta["models"]["full"]["sha256"], plugin=meta["build"]["plugin_sha256"])
    if verify:
        validate(json.loads((folder / "profiles.json").read_text(encoding="utf-8")) == profiles,
                 "signed graph profile mismatch")
    else:
        write_json(folder / "profiles.json", profiles)
    return paths, profiles


def summarize(timings):
    summary = {}
    validate(sorted(timings) == sorted(COLUMNS), "bad latency columns")
    for k, samples in timings.items():
        validate(len(samples) == N // BATCH and min(samples) > 0, "bad latency samples")
        ms = np.array(samples) / 1e6
        ratios = ms / (np.array(timings["reference"]) / 1e6)
        summary[k] = dict(p50_ms=float(np.median(ms)), p95_ms=float(np.percentile(ms, 95)),
                          median_ratio_to_reference=float(np.median(ratios)))
    return summary


def measure(cache, out, dest, paths, profiles):
    x, y = inputs(cache)
    custom = ("split", "raw", "sparse")
    runners = {k: session(p, 4, out / "kernel.so" if k in custom else None) for k, p in paths.items()}
    scores = {k: np.empty((N, 2), dtype="<f4") for k in runners}
    plan = schedules()["ordered"]
    timings = {k: [] for k in runners}
    rng = random.Random(SEED)
    order = sorted(runners)
    for step in range(-WARMUP, len(plan)):
        ids = plan[max(step, 0)]
        feed = {k: v[ids] for k, v in x.items()}
        rng.shuffle(order)
        for k in order:
            runner = runners[k]
            start = time.perf_counter_ns()
            values = runner.run(None, feed)
            elapsed = time.perf_counter_ns() - start
            if step >= 0:
                logits, = values
                validate(logits.shape == (BATCH, 2) and logits.dtype == np.float32, "bad logits")
                timings[k].append(elapsed)
                scores[k][ids] = logits
            del values
        if step >= 0 and (step % 10 == 0 or step == len(plan)-1):
            print(f"Batch {step+1}/{len(plan)}", flush=True)
    dest.mkdir(exist_ok=True, parents=True)
    save(dest / "logits.csv", scores, COLUMNS)
    latency = summarize(timings)
    for key in COLUMNS:
        print(f"{key:10s} correct {(scores[key].argmax(1) == y).sum():3d} "
              f"p50 {latency[key]['p50_ms']:.2f} ms", flush=True)
    cpu = Path("/proc/cpuinfo").read_text().split("\n\n")[0]
    cpu = next(s.split(":", 1)[1].strip() for s in cpu.splitlines() if s.startswith("model name"))
    return dict(profiles=profiles, latency=latency, times_ns=timings, seed=SEED,
                threads=4, warmup=WARMUP, cpu=cpu, affinity=sorted(os.sched_getaffinity(0)),
                runtime=ort.__version__, inputs={k: sha256(v.tobytes()).hexdigest() for k, v in x.items()})


def verify_capture(capture):
    validate(capture["latency"] == summarize(capture["times_ns"]), "latency metrics changed")
    profiles = capture["profiles"]
    for key in POLICIES:
        p = profiles["stats"][key]
        validate(p["kept"] + p["dropped"] == 246852 and
                 (p["dropped"] == 0) == (key in EXACT) and p["sha256"] == profiles["models"][key],
                 "invalid correction profile")
        validate(sum(t["side_weights"] for t in p["layers"]) == p["side_weights"] and
                 sum(t["repaired_adjacencies"] for t in p["layers"]) == p["repaired_adjacencies"]
                 and 255*max(t["max_column_dropped_l1"] for t in p["layers"]) ==
                 p["max_abs_error_bound"], "layer report mismatch")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "verify", "measure", "replay"))
    parser.add_argument("--cache", type=Path, default=WORK / "cache")
    parser.add_argument("--out", type=Path, default=WORK / "run")
    parser.add_argument("--evidence", type=Path, default=HERE / "evidence/signed")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--nanoda", action="store_true")
    args = parser.parse_args()
    cache, out = args.cache.resolve(), args.out.resolve()
    acquire(cache, offline=args.offline, data_only=args.action == "replay")
    if args.action != "replay":
        paths, profiles = prepare(cache, out, verify=args.action == "verify")
    if args.action == "verify":
        from residual_audit import audit
        write_json(out / "repair/integers.json", audit(cache, out, paths))
    if args.action in ("prepare", "verify"):
        return
    build_lean()
    run = args.action == "measure"
    evidence = out / "evidence/signed" if run else args.evidence
    capture = (measure(cache, out, evidence, paths, profiles) if run else
               json.loads((evidence / "capture.json").read_text(encoding="utf-8")))
    verify_capture(capture)
    _, labels = table(cache)
    proof = replay(evidence, out / "signed", labels, nanoda=args.nanoda, create=run,
                   columns=COLUMNS, links=LINKS, identical=IDENTICAL)
    if run:
        write_json(evidence / "capture.json", dict(**capture, logits=proof))


if __name__ == "__main__":
    main()
