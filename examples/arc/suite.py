#!/usr/bin/env python3
"""Re-run a model's ARC variants. Keep ORT sessions in separate processes."""
import argparse
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
FOLDERS = {
    "qwen": "qwen05",
    "q3": "Qwen3-0.6B-ONNX",
    "he": "helium-1-preview-2b-ONNX",
    "ibm": "granite-3.0-2b-instruct",
}
DEPLOY = {"q3": "qwen3", "qwen": "qwen", "he": "helium", "ibm": "granite"}
COMMON = ("recode", "raw", "stock")
ORDERED = COMMON + ("safe", "perm", "auto")
MODES = {
    "qwen": ORDERED + ("dnnl", "dnnl-safe"),
    "q3": ORDERED,
    "he": ORDERED + ("sparse", "baseline", "baseline-safe"),
    "ibm": COMMON,
}
PLUGIN = {"raw", "safe", "sparse", "dnnl", "dnnl-safe", "baseline-safe"}


def artifact(cache, qwen, deploy, family, key):
    if key == "stock":
        name = "model_int8.onnx"
        return cache/FOLDERS[family]/"onnx"/name
    if family == "qwen" and key != "auto":
        return qwen/f"{key}.onnx"
    return deploy/DEPLOY[family]/key/"model.onnx"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", choices=MODES)
    for option in ("cache", "qwen", "deploy", "output"):
        p.add_argument(f"--{option}", required=True, type=Path)
    p.add_argument("--modes", nargs="+")
    p.add_argument("--capture", action="store_true")
    p.add_argument("--optimized", action="store_true")
    p.add_argument("--offline", action="store_true")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--limit", type=int)

    args = p.parse_args()
    family = args.model
    keys = args.modes or MODES[family]
    if not set(keys) <= set(MODES[family]) or len(set(keys)) != len(keys):
        p.error(f"choose distinct modes from {MODES[family]}")
    for key in keys:
        print(f"Running {family} {key}", flush=True)
        path = artifact(args.cache, args.qwen, args.deploy, family, key)
        cmd = [sys.executable, HERE/"evaluate.py", "--cache", args.cache,
               "--tokenizer", args.cache/FOLDERS[family]/"tokenizer.json",
               "--model", path, "--threads", str(args.threads),
               "--output", args.output/family/key]
        if key in PLUGIN:
            cmd += ["--plugin", args.qwen/"kernel.so"]
        if args.limit is not None:
            cmd += ["--limit", str(args.limit)]
        for flag in ("offline", "optimized", "capture"):
            if getattr(args, flag):
                cmd += [f"--{flag}"]
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
