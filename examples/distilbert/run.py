#!/usr/bin/env python3
"""End-to-end DistilBERT SST-2 quantization, deployment and certificate replay."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import subprocess
import sys

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ.setdefault("LEAN_NUM_THREADS", "4")

from sst2 import (HERE, LENGTH, N, ROOT, acquire, digest, schedules,
                  table, validate, write_json)
from results import replay, save

WORK = ROOT / ".work/distilbert"


def build_lean():
    subprocess.run(["lake", "--wfail", "build", "Quantization.Pair.Head", "Quantization.Linear"],
                   cwd=ROOT, check=True)


def recode(out, nanoda):
    cert = out / "weights"
    cmd = [sys.executable, ROOT / "scripts/linear_recode.py",
           out / "full.onnx", out / "recode.onnx", cert]
    if cert.exists():
        cmd.append("--verify")
    if nanoda:
        cmd.append("--nanoda")
    result = subprocess.run(cmd, cwd=ROOT, check=True, capture_output=True, text=True)
    info = json.loads(result.stdout)
    validate((info["status"], info["layers"], info["weights"], info["zero_points"]) ==
             ("proved", 38, 43058688, 42242), "incomplete recode proof")
    report = json.loads((cert / "report.json").read_text(encoding="utf-8"))
    for key in ("source_sha256", "target_sha256", "proof_sha256"):
        info[key] = report[key]
    write_json(out / "recode.json", info)
    print("Verified integer recode", info, flush=True)
    return info


def record(out, x, y, scores, info, traces, threads, nanoda):
    import numpy as np
    import onnx
    import onnxruntime as ort
    import pyarrow
    import tokenizers

    evidence = out / "evidence"
    evidence.mkdir(exist_ok=True)
    save(evidence / "logits.csv", scores)
    logits = replay(evidence, out / "decisions", y, nanoda=nanoda, create=True)
    cpu = Path("/proc/cpuinfo").read_text().split("\n\n")[0]
    cpu = next(s.split(":", 1)[1].strip() for s in cpu.splitlines() if s.startswith("model name"))
    schedule = {k: dict(shape=list(v.shape), sha256=sha256(v.tobytes()).hexdigest())
                for k, v in schedules().items()}
    capture = dict(
        environment=dict(python=platform.python_version(), cpu=cpu, threads=threads,
                         numpy=np.__version__, onnx=onnx.__version__, onnxruntime=ort.__version__,
                         pyarrow=pyarrow.__version__, tokenizers=tokenizers.__version__),
        input=dict(pins_sha256=digest(HERE / "assets.json"), rows=N, sequence_length=LENGTH,
                   max_tokens=int(x["attention_mask"].sum(1).max()), schedule=schedule,
                   hashes={k: sha256(a.tobytes()).hexdigest() for k, a in x.items()}),
        models=info, logits=logits, onednn=traces)
    proof = out / "recode.json"
    if proof.is_file():
        cert = json.loads(proof.read_text(encoding="utf-8"))
        validate(cert["source_sha256"] == info["models"]["full"]["sha256"] and
                 cert["target_sha256"] == info["models"]["recode"]["sha256"], "stale weight proof")
        capture["recode"] = cert
    write_json(evidence / "capture.json", capture)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("fetch", "prepare", "recode", "measure", "all", "replay"))
    parser.add_argument("--cache", type=Path, default=WORK / "cache")
    parser.add_argument("--out", type=Path, default=WORK / "run")
    parser.add_argument("--evidence", type=Path, default=HERE / "evidence", help="replay input")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--onednn-prefix", type=Path, help="also run oneDNN AVX2 and AVX512_CORE_VNNI")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--nanoda", action="store_true", help="also run leanchecker and Nanoda")
    parser.add_argument("--cxx", default="g++")
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    cache, out = args.cache.resolve(), args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    action = args.action
    if action in ("fetch", "prepare", "all", "measure", "replay"):
        acquire(cache, offline=args.offline, data_only=action == "replay")
    if action in ("all", "measure", "replay", "recode"):
        build_lean()
    if action == "replay":
        _, y = table(cache)
        replay(args.evidence, out / "replay", y, nanoda=args.nanoda)
    if action in ("all", "prepare"):
        from graphs import prepare
        prepare(cache, out, args.onednn_prefix, args.cxx)
    if action in ("all", "recode"):
        recode(out, args.nanoda)
    if action in ("all", "measure"):
        from graphs import checked
        from inference import measure
        info = checked(cache, out)
        x, y, scores, traces = measure(cache, out, info, args.threads)
        record(out, x, y, scores, info, traces, args.threads, args.nanoda)


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as err:
        print(err.stderr or err.stdout or err, file=sys.stderr)
        sys.exit(2)
