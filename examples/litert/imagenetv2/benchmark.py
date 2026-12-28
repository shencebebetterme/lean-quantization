"""Run interleaved single-core IREE benchmarks of the four checked stem programs."""

import argparse
from collections import Counter
from hashlib import sha256
from importlib.metadata import version
import json
from math import isfinite
import os
from pathlib import Path
from statistics import median
import subprocess

import artifact
from corpus import check
import run_catalog


# A four-treatment Williams design. In each group of four blocks every
# candidate runs once at each position and once after each other candidate.
MODES = ("single", "mixed", "integer", "sparse")
ORDER = ((0, 1, 3, 2), (1, 2, 0, 3), (2, 3, 1, 0), (3, 0, 2, 1))
ROUNDS = 3
WARMUP = 0.05
MIN_TIME = 0.2
PUBLISHED = (artifact.ROOT / "timing-a.json", artifact.ROOT / "timing-b.json")


def schedule():
    return [[MODES[i] for i in row] for row in ORDER] * ROUNDS


def measure(directory, name):
    cmd = ["iree-benchmark-module", "--device=local-sync", "--function=main",
           f"--module={directory / name / 'model.vmfb'}",
           f"--input=1x224x224x3xi8=@{directory / 'input.bin'}",
           f"--benchmark_min_time={MIN_TIME}s", f"--benchmark_min_warmup_time={WARMUP}",
           "--benchmark_repetitions=1", "--benchmark_format=json"]
    data = json.loads(subprocess.check_output(cmd))
    run, = data["benchmarks"]
    check(run["run_name"] == "BM_main/process_time/real_time" and
          run["run_type"] == "iteration" and run["threads"] == 1 and run["time_unit"] == "ms",
          "unexpected benchmark protocol")
    return {"name": name, "iterations": run["iterations"], "cpu_ms": run["cpu_time"],
            "wall_ms": run["real_time"]}


def summarize(blocks):
    check([[r["name"] for r in block] for block in blocks] == schedule(), "changed benchmark order")
    for block in blocks:
        for run in block:
            check(run["iterations"] >= 1 and all(0 < run[key] and isfinite(run[key])
                  for key in ("wall_ms", "cpu_ms")), "invalid timing measurement")
    report = {}
    for key in ("wall_ms", "cpu_ms"):
        results = [{r["name"]: r[key] for r in block} for block in blocks]
        ratios = [r["integer"] / r["sparse"] for r in results]
        report[key] = {
            "medians": {m: median(r[m] for r in results) for m in MODES},
            "dense_over_sparse_median": median(ratios),
            "sparse_faster_blocks": sum(q > 1 for q in ratios),
            "dense_over_sparse_range": [min(ratios), max(ratios)],
        }
    return report


def verify(record):
    packages = artifact.read(artifact.ROOT.parents[2] / "results.json")["packages"]
    check(record["iree_runtime"] == packages["iree-base-runtime"] and
          record["iree_compiler"] == packages["iree-base-compiler"] and
          record["device"] == "local-sync" and record["target"] == "generic x86-64",
          "unexpected IREE configuration")
    counts = Counter((a, b) for names in schedule() for a, b in zip(names, names[1:]))
    check(len(counts) == 12 and set(counts.values()) == {ROUNDS}, "unbalanced predecessor counts")
    check(record["summary"] == summarize(record["blocks"]), "changed benchmark summary")
    check(record["warmup_seconds"] == WARMUP and record["minimum_seconds"] == MIN_TIME,
          "changed warmup or timing setting")
    check(record["input_sha256"] == artifact.read(artifact.ROOT / "catalog.json")["input_i8_sha256"],
          "changed sweep input")
    for name in MODES:
        check(record["mlir"][name] == sha256(run_catalog.source(name)).hexdigest(),
              f"{name}: unexpected MLIR input")


def sample(args):
    run_catalog.run(argparse.Namespace(export=args.export, aarch64=False, litert=False))
    old = os.sched_getaffinity(0)
    cpu = min(old) if args.cpu is None else args.cpu
    check(cpu in old, "requested CPU is outside the current affinity mask")
    model = next(line.partition(":")[2].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                 if line.startswith("model name"))
    blocks = []
    try:
        os.sched_setaffinity(0, {cpu})
        for i, order in enumerate(schedule(), 1):
            block = [measure(args.export, name) for name in order]
            blocks.append(block)
            print(f"Block {i}: " + ", ".join(f"{r['name']} {r['wall_ms']:.3f} ms" for r in block),
                  flush=True)
    finally:
        os.sched_setaffinity(0, old)
    result = {
        "processor": model, "cpu": cpu, "device": "local-sync", "target": "generic x86-64",
        "iree_runtime": version("iree-base-runtime"), "iree_compiler": version("iree-base-compiler"),
        "input_sha256": sha256((args.export / "input.bin").read_bytes()).hexdigest(),
        "mlir": {m: sha256((args.export / m / "model.mlir").read_bytes()).hexdigest() for m in MODES},
        "warmup_seconds": WARMUP, "minimum_seconds": MIN_TIME, "blocks": blocks,
        "summary": summarize(blocks),
    }
    verify(result)
    (args.export / "benchmark.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", type=Path, help="compile and measure locally in a new directory")
    parser.add_argument("--cpu", type=int, help="pin to this logical processor instead of the first allowed")
    args = parser.parse_args()
    if args.export and args.export.exists() or args.cpu is not None and not args.export:
        parser.error("--export must name a new directory. --cpu requires --export")
    results = [sample(args)] if args.export else [artifact.read(path) for path in PUBLISHED]
    for result in results:
        verify(result)
        print(result["processor"])
        print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
