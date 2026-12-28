#!/usr/bin/env python3
"""Probe the physical matrices of a local ONNX decoder on a CPU or a Haswell guest."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

import onnxruntime as ort

from make import HERE, fixture, load, prepare, file_hash, validate
from census_report import summarize, write_json


def execute(root, mode, qemu, library):
    guest = mode.startswith("haswell")
    argv = [qemu, "-cpu", "Haswell-v2"] if guest else []
    argv += [sys.executable, HERE/"worker.py", root, root/f"{mode}.i32"]
    if mode.endswith("-opt"):
        argv.append("--optimized")
    if mode in {"raw", "dnnl"}:
        argv += ["--engine", mode, "--library", library]
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
               ONEDNN_MAX_CPU_ISA="AVX2", ONEDNN_VERBOSE="1")
    log = root/f"{mode}.log"
    with log.open("w", encoding="utf-8") as f:
        result = subprocess.run(argv, stdout=f, stderr=f, env=env)
    validate(result.returncode == 0, f"{mode} execution failed, see {log}")


def cpu(root, qemu):
    src = HERE.parent/"mlas/cpu.c"
    exe = root/"cpu"
    subprocess.run(["cc", "-O2", src, "-o", exe], check=True)
    line = subprocess.check_output([qemu, "-cpu", "Haswell-v2", exe], text=True).strip()
    flags = dict(x.split("=") for x in line.split())
    validate(flags["avx2"] == "1" and all(flags[x] == "0" for x in
             ("avx512f","avx512vnni","avxvnni","avxvnniint8","amxtile")), "wrong guest ISA")
    return dict(guest=flags, qemu=file_hash(qemu))


def run(args):
    data, source = load(args.model, args.ort_extensions) if args.model else fixture()
    root = args.output.resolve()
    prepare(data, source, root)
    del data
    modes = ["host","host-opt"]
    env = dict(onnxruntime=ort.__version__, threads=4, provider="CPUExecutionProvider")
    if args.qemu:
        env.update(cpu(root, args.qemu))
        modes += ["haswell","haswell-opt"]
    if args.library:
        validate((root/"raw.onnx").is_file(), "the AVX2 controls require an all-signed export")
        env["library"] = file_hash(args.library)
        modes += ["raw"]
        if args.dnnl:
            modes.append("dnnl")
    write_json(root/"runtime.json", env)
    for key in modes:
        print("Running", key, flush=True)
        execute(root, key, args.qemu, args.library)

    result = summarize(root, modes)
    ok = True
    for mode, arm in result["runs"].items():
        observed = result["recovered"][arm["sha256"]]
        print(mode, "/".join(arm["matches"]), "contract,",
              observed["active_columns"], "affected columns,", observed["clips"], "clips")
        if mode in {"raw", "dnnl"}:
            validate("paired" in arm["matches"], f"unexpected {mode} behavior")
        elif args.require_wide:
            ok &= "wide" in arm["matches"]
    if args.certify and (root/"observed.bin").exists() and (root/"observed.bin").stat().st_size:
        with (root/"proof.json").open("w", encoding="utf-8") as dest:
            subprocess.run([sys.executable, HERE/"proof.py", root/"observed.bin"],
                           stdout=dest, check=True)
    print("Complete comparison in", root/"report.json")
    return ok


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, help="local export, omit for the cancellation fixture")
    parser.add_argument("--output", required=True, type=Path, help="new, private directory")
    parser.add_argument("--ort-extensions", action="store_true")
    parser.add_argument("--qemu", type=Path, help="path to qemu-x86_64 for the Haswell control")
    parser.add_argument("--library", type=Path, help="optional AVX2 custom operators")
    parser.add_argument("--dnnl", action="store_true", help="also test oneDNN through --library")
    parser.add_argument("--certify", action="store_true", help="kernel replay affected columns")
    parser.add_argument("--require-wide", action="store_true",
                        help="exit 1 for a narrow result from a standard ONNX graph")
    args = parser.parse_args()
    if args.dnnl and not args.library:
        parser.error("--dnnl requires --library")
    try:
        ok = run(args)
    except (ValueError, RuntimeError, OSError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
