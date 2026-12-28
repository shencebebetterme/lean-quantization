#!/usr/bin/env python3
"""Recompile the MobileNetV2 classifier, replay the intervened lanes or do both."""

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from certificates import HERE, model_data, observations, replay
from experiment import experiment, load
from network import check, invoke, suffix
from probe import first_layer, intervene


def graphs(cache, offline, output):
    report, layers, cases = experiment(cache, offline, output)
    result = output / "results.json"
    result.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    check(result.read_bytes() == (HERE / "results.json").read_bytes(),
          "result drift, compare exported results.json with the checked-in file")
    replay("Proof.lean", model_data(layers, report["crop_witness"], cases["crop"].scores), output)
    print("10 compiled graphs × 2 inputs passed, including the single-output builds.", flush=True)


def sweep(cache, offline, output):
    model, lite, layers, _, inputs = load(cache, offline)
    scores = invoke(lite, 0, inputs["crop"])
    check(int(scores.argmax()) == 653, "unexpected original decision")
    trace = first_layer(layers[0], model.subgraphs[0].tensors, lite)
    tail = suffix(model, 1)
    rows = []
    for event in intervene(trace, tail):
        rows.append(event)
        if len(rows) % 100 == 0:
            print(f"  {len(rows)} individual interventions", flush=True)
    replay("Sensitivity.lean", observations(layers[0].op.scales, rows), output)
    print(f"{len(rows)} interventions, {sum(e[5] > e[4] for e in rows)} changed winners, "
          f"{sum(e[5] == e[4] for e in rows)} ties.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    base = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    parser.add_argument("--cache", type=Path, default=base / "lean-quantization" / "coral",
                        help="directory for the three SHA-256 checked Coral assets")
    parser.add_argument("--offline", action="store_true", help="refuse network access on cache misses")
    parser.add_argument("--export", type=Path, help="keep artifacts in a new directory")
    parser.add_argument("--part", choices=["all", "graphs", "sweep"], default="all")
    args = parser.parse_args()
    with TemporaryDirectory() as tmp:
        output = args.export or Path(tmp)
        if args.export:
            output.mkdir(parents=True)
        if args.part != "sweep":
            graphs(args.cache, args.offline, output)
        if args.part != "graphs":
            sweep(args.cache, args.offline, output)


if __name__ == "__main__":
    main()
