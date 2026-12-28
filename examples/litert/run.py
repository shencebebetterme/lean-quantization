#!/usr/bin/env python3
"""Recompile MobileNetV2, certify its channel parameters and replay individual interventions."""

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from board import audit
from certificates import HERE, graph_data, model_data, observations, replay
from channels import measure, recorded, render
from experiment import experiment, load
from network import check, invoke, suffix
from probe import first_layer, intervene


def export_comparisons(report, cases, output):
    """Keep small raw logits and scores from the real executions as board-checker controls."""
    for name, case in cases.items():
        for mode, logits in case.logits.items():
            raw = output / mode / f"{name}.logits"
            scores = output / mode / f"{name}.scores"
            raw.write_bytes(logits.tobytes())
            scores.write_bytes(case.scores[mode].tobytes())
            observed = audit(report, output / f"{name}.i8", logits=raw, scores=scores)
            expected = case.results[mode]
            check(observed["logits"]["changed"] == expected["changed_logits"]
                  and observed["scores"]["changed"] == expected["changed_scores"]
                  and observed["scores"]["observed_first_max"] == expected["winner"],
                  "board checker disagrees with measured output")
            if not observed["matches_reference"]:
                check(mode in observed["matching_controls"], "missed control signature")


def graphs(cache, offline, output, guest):
    report, layers, cases = experiment(cache, offline, output, guest)
    result = output / "results.json"
    result.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    check(result.read_bytes() == (HERE / "results.json").read_bytes(),
          "result drift, compare exported results.json with the checked-in file")
    replay("Proof.lean", model_data(layers, report["crop_witness"], cases["crop"].scores), output)
    export_comparisons(report, cases, output)
    for filename in ("board.py", "NOTICE.md", "LICENSE-CORAL.txt"):
        shutil.copyfile(HERE / filename, output / filename)
    if guest is not None:
        guest.finish(output)
    print("10 host graphs × 2 inputs passed, including the single-output builds.", flush=True)


def channels(cache, offline, output):
    model, _, layers, _, _ = load(cache, offline)
    source = (HERE / "Proof.lean").read_text(encoding="utf-8")
    check("-- BEGIN GENERATED\n" + graph_data(layers) + "\n" in source,
          "graph descriptors differ from Proof.lean")
    raw = measure(model, layers)
    check(raw == recorded(), "convolution parameters differ from channels.csv.gz")
    (output / "channels.csv").write_bytes(raw)
    (output / "Calibrated.lean").write_text(render(raw), encoding="utf-8")
    if not (output / "Proof.lean").exists():
        (output / "Proof.lean").write_text(source, encoding="utf-8")
    print("Replaying the 18,057 measured channels with Lean and Nanoda", flush=True)
    subprocess.run([sys.executable, HERE / "replay_proofs.py", "--channels"], check=True)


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
    parser.add_argument("--part", choices=["all", "graphs", "sweep", "channels"], default="all")
    parser.add_argument("--aarch64", action="store_true",
                        help="also cross-compile every graph and run under QEMU Cortex-A76")
    args = parser.parse_args()
    if args.export and args.export.exists():
        parser.error("--export requires a new directory")
    if args.aarch64 and args.part not in ("all", "graphs"):
        parser.error("--aarch64 needs --part graphs or --part all")
    with TemporaryDirectory() as tmp:
        output = args.export or Path(tmp)
        if args.export:
            output.mkdir(parents=True)
        if args.part in ("all", "graphs"):
            guest = None
            if args.aarch64:
                from arm64 import Guest
                guest = Guest(Path(tmp) / "tools", args.cache / "aarch64", args.offline)
            graphs(args.cache, args.offline, output, guest)
        if args.part in ("all", "channels"):
            channels(args.cache, args.offline, output)
        if args.part in ("all", "sweep"):
            sweep(args.cache, args.offline, output)


if __name__ == "__main__":
    main()
