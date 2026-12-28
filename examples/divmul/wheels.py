#!/usr/bin/env python3
"""Reproduce pinned CPU wheel observations without replacing an installed ORT."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
DEFAULT = json.loads((HERE / "evidence/wheels.json").read_text())


def run(entry, output, cache):
    version, name = entry["version"], entry["file"]
    path = cache / name
    pip = [sys.executable, "-m", "pip", "--disable-pip-version-check"]
    if not path.is_file():
        subprocess.run([*pip, "download", "--only-binary=:all:", "--no-deps", "--dest", cache,
                        "onnxruntime==" + version], check=True)
    if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != entry["sha256"]:
        raise ValueError("expected the recorded wheel (Linux x86-64, CPython 3.13): " + name)
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run([*pip, "install", "--no-index", "--no-deps", "--no-compile", "--target", tmp, path],
                       check=True, stdout=subprocess.DEVNULL)
        dest = output / (version + ".json")
        env = dict(os.environ, PYTHONPATH=tmp, PYTHONNOUSERSITE="1")
        subprocess.run([sys.executable, HERE / "survey.py", "--expect", "affected", "--output", dest],
                       env=env, check=True)
    actual = json.loads(dest.read_text())
    want = dict(DEFAULT["observations"], onnxruntime=version)
    if actual.pop("python").split(".")[:2] != want.pop("python").split(".")[:2] or actual != want:
        raise ValueError("changed results for " + version)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True, help="new directory for run records")
    p.add_argument("--cache", type=Path, required=True, help="cached wheels or destination for pip download")
    p.add_argument("--version", choices=[r["version"] for r in DEFAULT["wheels"]])
    args = p.parse_args()
    args.output.mkdir(parents=True)
    args.cache.mkdir(parents=True, exist_ok=True)
    for item in DEFAULT["wheels"]:
        if not args.version or args.version == item["version"]:
            run(item, args.output, args.cache)


if __name__ == "__main__":
    main()
