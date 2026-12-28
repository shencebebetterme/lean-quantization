#!/usr/bin/env python3
"""Build and verify the pinned ONNX decoder experiments. No inference is needed."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

from check import Decoder, new_directory
from tensors import validate
from assets import ROOT, fetch, write_json

HERE = Path(__file__).resolve().parent
PINS = json.loads((HERE/"assets.json").read_text(encoding="utf-8"))
MODELS = {
    "qwen3": ("Qwen3-0.6B-ONNX", (1024, 271)),
    "helium": ("helium-1-preview-2b-ONNX", (2560, 1278)),
    "granite": ("granite-3.0-2b-instruct", None),
}


def prepare(guard, name, directory, *, controls=False, baseline=False, auto=False):
    _, pivot = MODELS[name]
    plan = HERE/"plans"/f"{name}.json" if pivot else None
    results = dict(scan=guard.snapshot(), models={})
    models = results["models"]
    if pivot:
        print("Replaying the isolated row in Lean and Nanoda", flush=True)
        results["obstruction"] = guard.impossible(*pivot)["obstruction"]
        print("Checking signed operands and Gather tables", flush=True)
        models["perm"] = guard.repair(directory/"perm", "order", plan)
    else:
        print("Checking unmodified signed operands", flush=True)
        models["stock"] = guard.direct()
    print("Checking every recoded weight and zero point", flush=True)
    models["recode"] = guard.repair(directory/"recode", "recode")
    if auto:
        models["auto"] = guard.repair(directory/"auto")
    if baseline:
        models["baseline"] = guard.repair(directory/"baseline", "order",
                                         HERE/"plans/helium-baseline.json")
    if controls:
        print("Building optional measurement graphs", flush=True)
        jobs = [("raw", "raw", None), ("sparse", "sparse", None)]
        if pivot:
            jobs.append(("safe", "raw", plan))
        if baseline:
            jobs.append(("baseline-safe", "raw", HERE/"plans/helium-baseline.json"))

        for key, kernel, table in jobs:
            dest = directory/key
            dest.mkdir()
            action = guard.write(dest, "order" if table else "direct", table, route=kernel)
            graph = dest/"model.onnx"
            if table:
                models[key] = guard.checked(graph, action)
                target = "perm" if key == "safe" else "baseline"
                validate(models[key]["proof"] == models[target]["proof"], "different layout")
            else:
                models[key] = dict(transform=action, candidate=guard.bound(graph),
                                   proof=None, measurement_only=True)
    write_json(directory/"report.json", results)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["fetch", "prepare"])
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("--cache", type=Path, default=ROOT/".work/avx2/cache")
    parser.add_argument("--output", type=Path, help="a new output directory for this decoder")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--controls", action="store_true", help="also emit AVX2 plugin graphs")
    parser.add_argument("--baseline", action="store_true", help="also emit the first Helium plan")
    parser.add_argument("--auto", action="store_true", help="also build the generic hybrid repair")
    parser.add_argument("--tmp", type=Path, help="temporary disk for checks")
    args = parser.parse_args()
    if args.baseline and args.model != "helium":
        parser.error("--baseline only applies to Helium")
    dest = args.output or ROOT/".work/deploy"/args.model
    if args.action == "prepare":
        new_directory(dest)
    inputs = fetch(args.cache, {args.model}, offline=args.offline, pins=PINS)
    print("Verified", len(inputs), "pinned files", flush=True)
    if args.action == "fetch":
        return

    subprocess.run(["lake", "--wfail", "build", "qorder"], cwd=ROOT, check=True)
    source = args.cache/MODELS[args.model][0]/"onnx/model_int8.onnx"
    guard = Decoder(source, extensions=args.model == "qwen3", require_all=True, tmp=args.tmp)
    with tempfile.TemporaryDirectory(dir=dest.parent) as work:
        result = prepare(guard, args.model, Path(work), controls=args.controls,
                         baseline=args.baseline, auto=args.auto)
        new_directory(dest)
        Path(work).rename(dest)
    print("Checked", result["scan"]["checked"], "MatMulInteger sites")
    print("Wrote", dest/"report.json")


if __name__ == "__main__":
    main()
