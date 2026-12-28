#!/usr/bin/env python3
"""Paired end-to-end CPU inference measurements for the two full models."""
import argparse
import gc
import json
import os
from pathlib import Path
import random
import sys
import time

os.environ["ONEDNN_MAX_CPU_ISA"] = "AVX2"
os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = "1"

import numpy as np

from assets import HERE, MODEL, write_json
from lower import validate
from workload import BATCH, batch, environments, session
sys.path.insert(0, str(HERE.parent/"qwen"))
import decode

SEED = 20261228


def summarize(samples, reference):
    """Percentile interval for the median paired latency ratio. Single host, no population claim."""
    x = np.asarray(samples)
    ratio = x / np.asarray(reference)
    rng = np.random.default_rng(SEED)
    boot = np.median(rng.choice(ratio, size=(2000, len(x)), replace=True), axis=1)
    return dict(p50_ms=float(np.median(x)), p95_ms=float(np.percentile(x, 95)),
                reference="raw", median_ratio=float(np.median(ratio)),
                interval=np.percentile(boot, [2.5, 97.5]).tolist(), latency_ms=x.tolist())


def measure(sessions, feed, count, warmup, output_names=None):
    """Construct feeds outside the timed section. Reuse sessions and randomize execution order."""
    rng = random.Random(SEED)
    values = {key: [] for key in sessions}
    keys = sorted(sessions)
    gc.collect()
    for i in range(-warmup, count):
        x = feed(max(i, 0))
        rng.shuffle(keys)
        for key in keys:
            s = sessions[key]
            start = time.perf_counter_ns()
            result = s.run(output_names, x)
            ns = time.perf_counter_ns()-start
            if i >= 0:
                values[key].append(ns/1e6)
            del result
    return {key: summarize(v, values["raw"]) for key, v in values.items()}


def minilm(cache, out, threads, count, warmup):
    variants = json.loads((out/"models.json").read_text(encoding="utf-8"))["variants"]
    sessions = {"stock": session(cache/MODEL, threads)}
    for key, spec in variants.items():
        plugin = out/"kernel.so" if spec["engine"] != "ort" else None
        sessions[key] = session(out/f"{key}.onnx", threads, plugin)
    with np.load(out/"test.npz") as z:
        x = dict(z)
    return {"batch16_length64": measure(sessions, lambda i: batch(x, (i % 193)*BATCH), count, warmup)}


def qwen(cache, out, threads, count, warmup):
    names = ["stock", "raw", "perm", "safe", "recode", "sparse"]
    if (out/"dnnl.onnx").exists():
        names.extend(["dnnl", "dnnl-safe"])
    sessions = {name: decode.runtime(cache, out, name, threads) for name in names}
    tokenizer = decode.Tokenizer.from_file(str(cache/"qwen05/tokenizer.json"))
    ids = decode.encode(tokenizer, decode.CAPITAL)
    x = decode.feed(ids)
    logits, *past = sessions["recode"].run(None, x)
    y = decode.feed([int(logits[0, -1].argmax())], past)
    return {"prefill26": measure(sessions, lambda _: x, count, warmup),
            "decode1_past26": measure(sessions, lambda _: y, count, warmup)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=["minilm", "qwen"])
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="prepared graph directory")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--count", type=int, default=101)
    parser.add_argument("--warmup", type=int, default=5)
    args = parser.parse_args()
    validate(args.count > 0 and args.warmup >= 0 and args.threads > 0, "invalid measurement settings")
    fn = minilm if args.model == "minilm" else qwen
    values = fn(args.cache, args.output, args.threads, args.count, args.warmup)

    write_json(args.output/"timings.json", dict(model=args.model, runs=args.count, seed=SEED,
               warmup=args.warmup, threads=args.threads, system=environments(),
               affinity=sorted(os.sched_getaffinity(0)), measurements=values))
    for case, report in values.items():
        for key, v in report.items():
            print(f"{case} {key:25s} {v['p50_ms']:.3f} ms p50  {v['p95_ms']:.3f} ms p95")


if __name__ == "__main__":
    main()
