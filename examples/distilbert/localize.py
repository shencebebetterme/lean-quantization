#!/usr/bin/env python3
"""Counterfactual graph experiments at all 38 projections and all six encoder blocks."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from run import WORK, build_lean
from sst2 import HERE, acquire, inputs, schedules, table, validate, write_json
from results import replay, save

import onnx
from graphs import HEAD, PRE, checked
from inference import forward, session
from lower import CUSTOM


def plan(layers):
    sites = {r["index"]: r["name"] for r in layers}
    validate(len(layers) == len(sites) == len(set(sites.values())) == 38 and
             {HEAD, PRE} <= set(sites.values()), "expected 38 distinct projections")
    jobs = {"raw": sorted(sites), "split": []}
    for index in sites:
        jobs[f"site-{index}"] = [index]
    for block in range(6):
        inside = [i for i, name in sites.items() if f"/layer.{block}/" in name]
        validate(len(inside) == 6, "bad encoder block")
        jobs[f"only-{block}"] = sorted(inside)
        jobs[f"fix-{block}"] = sorted(sites.keys() - set(inside))
    return jobs


def generate(cache, out, dest, threads):
    info = checked(cache, out)
    m = onnx.load(out / "full-raw.onnx")
    layers = info["audits"]["full"]["layers"]
    jobs = plan(layers)
    raw = {i: n for i, n in enumerate(m.graph.node) if n.op_type == CUSTOM["raw"]}
    validate({i: n.name for i, n in raw.items()} == {r["index"]: r["name"] for r in layers},
             "site IDs no longer match")
    x, y = inputs(cache)
    schedule = schedules()["ordered"]
    scores = {}
    graphs = {}
    for key, direct in jobs.items():
        for i, node in raw.items():
            node.op_type = CUSTOM["raw" if i in direct else "split"]
        body = m.SerializeToString(deterministic=True)
        graphs[key] = sha256(body).hexdigest()
        if key in ("raw", "split"):
            path = "full-raw" if key == "raw" else key
            validate(graphs[key] == info["models"][path]["sha256"], "endpoint hash mismatch")
        logits = forward(session(body, threads, out / "kernel.so"), x, schedule)
        print(f"{key:10s} correct {(logits.argmax(1) == y).sum():3d}, "
              f"positive {logits.argmax(1).sum():3d}", flush=True)
        scores[key] = logits
    dest.mkdir(parents=True, exist_ok=True)
    save(dest / "logits.csv", scores, jobs)
    return dict(threads=threads, plugin_sha256=info["build"]["plugin_sha256"], graphs=graphs,
                sites=[dict(index=r["index"], name=r["name"]) for r in layers])


def audit(output, evidence, labels, *, nanoda, capture=None):
    if capture is None:
        data = json.loads((evidence / "capture.json").read_text(encoding="utf-8"))
    else:
        data = capture
    jobs = plan(data["sites"])
    validate(sorted(jobs) == sorted(data["graphs"]), "incomplete graph list")
    links = [(base, other) for base in ("split", "raw") for other in sorted(jobs)
             if other != "split" and base != other]
    result = replay(evidence, output, labels, nanoda=nanoda, create=capture is not None,
                    columns=jobs, links=links, identical=[])
    if capture is not None:
        write_json(evidence / "capture.json", dict(**capture, logits=result))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("measure", "replay"))
    parser.add_argument("--cache", type=Path, default=WORK / "cache")
    parser.add_argument("--out", type=Path, default=WORK / "run")
    parser.add_argument("--evidence", type=Path, default=HERE / "evidence/layers")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--nanoda", action="store_true")
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    cache, out = args.cache.resolve(), args.out.resolve()
    run = args.action == "measure"
    acquire(cache, offline=args.offline, data_only=not run)
    build_lean()
    evidence = out / "evidence/layers" if run else args.evidence
    capture = generate(cache, out, evidence, args.threads) if run else None
    _, y = table(cache)
    audit(out / "layers", evidence, y, nanoda=args.nanoda, capture=capture)


if __name__ == "__main__":
    main()
