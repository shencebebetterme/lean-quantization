#!/usr/bin/env python3
"""Run standard ONNX exports and independent AVX2 controls on the same Haswell-v2 guest."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from run import WORK, build_lean
from sst2 import HERE, N, acquire, digest, inputs, schedules, table, validate, write_json
from results import replay, save

import numpy as np
import onnxruntime as ort
import onnxruntime.capi.onnxruntime_pybind11_state as runtime

from graphs import checked
from inference import classify

MLAS = HERE.parent / "mlas"
sys.path.insert(0, str(MLAS))
from audit import check_trace
from verify import launch
sys.path.pop(0)

MODELS = {"full": "full", "recode": "recode", "raw": "full-raw", "split": "split"}
FEATURES = dict(avx2="1", fma="1", xcr0="0x7", avx512f="0", avx512vnni="0",
                avxvnni="0", avxvnniint8="0", amxtile="0")
COLUMNS = [f"{cpu}/{model}" for cpu in ("guest", "native") for model in MODELS]
LINKS = [
    ("guest/recode", "guest/full"), ("guest/split", "guest/raw"),
    ("guest/recode", "guest/split"), ("guest/full", "guest/raw"),
    ("native/recode", "native/full"), ("native/recode", "native/split"),
    ("native/recode", "guest/recode"), ("native/full", "guest/full"),
    ("native/raw", "guest/raw"), ("native/split", "guest/split"),
]


def check_cpu(qemu, work):
    exe = work / "cpu"
    subprocess.run(["cc", "-O2", MLAS / "cpu.c", "-o", exe], check=True)
    guest = [qemu, "-cpu", "Haswell-v2"]
    result = {}
    for cpu, prefix in (("guest", guest), ("native", [])):
        raw = subprocess.check_output([*prefix, exe], text=True)
        result[cpu] = dict(kv.split("=") for kv in raw.split())
    validate(result["guest"] == FEATURES,
             "expected AVX2 and FMA with no VNNI or AMX")
    return result


def generate(cache, out, destination, qemu, jobs):
    info = checked(cache, out)
    data, _ = inputs(cache)
    qemu = Path(shutil.which(qemu) or qemu).resolve(strict=True)
    guest = [qemu, "-cpu", "Haswell-v2"]
    traces = {}
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        work = Path(tmp)
        cpu = check_cpu(qemu, work)
        path = work / "inputs.npz"
        np.savez(path, **data)

        def run(key):
            file = out / f"{MODELS[key]}.onnx"
            output = work / f"{key}.f32"
            args = [HERE / "worker.py", file, path, output]
            if key in ("raw", "split"):
                launch(guest, [*args, "--plugin", out / "kernel.so"])
            else:
                trace = work / f"{key}.asm"
                launch(guest, args, trace=trace)
                expected = {"U8U8"} if key == "recode" else {"U8S8"}
                check_trace(trace, expected)
                traces[key] = sorted(expected)
            validate(output.stat().st_size == N * 8, "incomplete guest output")
            return f"guest/{key}", np.fromfile(output, "<f4").reshape(N, 2)

        with ThreadPoolExecutor(max_workers=jobs) as pool:
            scores = dict(pool.map(run, ("split", "raw", "full", "recode")))
    for key in MODELS:
        scores[f"native/{key}"] = classify(key, cache, out, data, schedules()["ordered"], 4)
    destination.mkdir(parents=True, exist_ok=True)
    save(destination / "logits.csv", scores, COLUMNS)
    return dict(
        qemu=subprocess.check_output([qemu, "--version"], text=True).splitlines()[0],
        qemu_sha256=digest(qemu), cpu=cpu, guest_model="Haswell-v2",
        ort_version=ort.__version__, ort_build=ort.get_build_info(),
        ort_extension_sha256=digest(Path(runtime.__file__)), translated_fragments=traces,
        plugin_sha256=info["build"]["plugin_sha256"],
        models={k: info["models"][v]["sha256"] for k, v in MODELS.items()},
        inputs={k: sha256(v.tobytes()).hexdigest() for k, v in data.items()})


def check_capture(capture):
    validate(capture["cpu"]["guest"] == FEATURES and capture["guest_model"] == "Haswell-v2" and
             capture["ort_version"] == "1.24.4" and "2d924974ef" in capture["ort_build"],
             "unexpected CPU or runtime record")
    validate(capture["translated_fragments"] == dict(full=["U8S8"], recode=["U8U8"]),
             "unexpected translation record")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("measure", "replay"))
    parser.add_argument("--cache", type=Path, default=WORK / "cache")
    parser.add_argument("--out", type=Path, default=WORK / "run")
    parser.add_argument("--evidence", type=Path, default=HERE / "evidence/deploy")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--jobs", type=int, choices=(1, 2, 3, 4), default=1)
    parser.add_argument("--qemu", default="qemu-x86_64")
    parser.add_argument("--nanoda", action="store_true")
    args = parser.parse_args()
    cache, out = args.cache.resolve(), args.out.resolve()
    run = args.action == "measure"
    acquire(cache, offline=args.offline, data_only=not run)
    build_lean()
    evidence = out / "evidence/deploy" if run else args.evidence
    if run:
        capture = generate(cache, out, evidence, args.qemu, args.jobs)
    else:
        capture = json.loads((evidence / "capture.json").read_text(encoding="utf-8"))
    check_capture(capture)
    _, y = table(cache)
    identical = [("guest/full", "guest/raw"), ("guest/recode", "guest/split"),
                 ("native/recode", "native/split")]
    result = replay(evidence, out / "deploy", y, nanoda=args.nanoda, create=run,
                    columns=COLUMNS, links=LINKS, identical=identical)
    if run:
        write_json(evidence / "capture.json", dict(**capture, logits=result))


if __name__ == "__main__":
    main()
