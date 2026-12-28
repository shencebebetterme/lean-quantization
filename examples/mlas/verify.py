"""Replay fixed MiniLM graphs on the ORT CPU EP with and without AVX-512 VNNI."""

import argparse
import filecmp
import hashlib
import json
import os
import shlex
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import onnx
import onnxruntime as ort

from audit import audit, check, check_trace, dynamic_names, expose

HERE = Path(__file__).resolve().parent
MODEL = "mini/onnx/model_qint8_avx512_vnni.onnx"
GRAPHS = {
    "original": "4278337fd0ff3c68bfb6291042cad8ab363e1d9fbc43dcb499fe91c871902474",
    "recode": "0ac1cc07023a1cb1ae57c725c2b621304e8efb754b7f27b56479af9b98149824",
    "halves": "fa70c5d5dbe6e8506a293bf7736fb74b41daacd1dc32d72f97a798570815e43e",
    "residual": "aef700edc359013e6730578fd9e177caf18e90c4ce9709f725c24b4e194ff58e",
}
CONTROLS = {
    "raw": "fa75955e54a6c15902b54b006fe2152ed4a5dd7688de0ca0651fedbb40dd0738",
    "split": "81c7a42d357eec0238a95fb7d596e3910dc9a28f5f2bd4b26c3253ac8820b394",
    "sparse": "bc3f6ab9ddee1a0e212f917fbcff8bdc9820cece3a221bd66717f8aa29c56d8e",
}
INPUTS = {
    16: "8f912c700af5d6a9f4a73b00bce39ac74da6877d2fe249fa8245b9459b9f61fd",
    3080: "05d6251d34ed386cc51b8ead262eaab79fdf6d31870e5afd3ce478afde72317a",
}
# False is the widened path. True is the path with possible pair saturation.
HIDDEN = {
    False: "566bb55b0c056f77f654c3f02406434307818c4dc53a44332075c0421438bbc4",
    True: "d1378e5ddeba4852b1f959b52ffd0c94fdb408c8491f9e3b30a8c0170fdbd03c",
}
BOUNDARIES = {
    False: "0f79e7ce2009c29c352d78b08d9440e4c7c8c8cb4709b4e39ab5dac364c3fa23",
    True: "867cdb20ff92c6930267fa30f779d66bb709de9c1605c77b729ca9d0a83ff628",
}


def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def validate_arrays(data, rows):
    check(sorted(data) == ["attention_mask", "input_ids", "token_type_ids"], "input names")
    digest = hashlib.sha256()
    for name in sorted(data):
        value = data[name]
        check(value.shape == (rows, 64) and value.dtype == np.int64, "input shape or type")
        digest.update(value.tobytes())
    check(digest.hexdigest() == INPUTS[rows], f"unexpected input bytes for {rows} rows")
    return data["attention_mask"][:16].astype(bool)


def validate_inputs(path, rows):
    with np.load(path, allow_pickle=False) as data:
        return validate_arrays(data, rows)


def check_cpu(work, guest, guest_only):
    exe = work / "cpu"
    subprocess.run(["cc", "-O2", HERE / "cpu.c", "-o", exe], check=True)
    for prefix in ([guest] if guest_only else [guest, []]):
        line = subprocess.check_output([*prefix, exe], text=True).strip()
        print("guest" if prefix else "host", line, flush=True)
        cpu = dict(field.split("=") for field in line.split())
        if prefix:
            check(all(cpu[key] == "0" for key in
                      ["avx512f", "avx512vnni", "avxvnni", "avxvnniint8", "amxtile"]),
                  "expected a guest without AVX-512, VNNI or AMX")
        else:
            check(cpu["avx512vnni"] == "1" and cpu["amxtile"] == "0",
                  "native comparison needs AVX-512 VNNI without AMX, or use --guest-only")


def launch(prefix, args, *, trace=None, dynamic=False):
    cmd = list(prefix)
    if dynamic:
        cmd.extend(["-d", "in_asm,exec"])
    elif trace:
        cmd.extend(["-d", "in_asm", "-D", trace])
    cmd.extend([sys.executable, *args])
    print(shlex.join(map(str, cmd)), flush=True)
    env = {**os.environ, "OPENBLAS_NUM_THREADS": "1"}
    if not dynamic:
        subprocess.run(cmd, env=env, check=True)
        return
    # Stream several GiB of execution events. Keep only the windows around
    # the two 16-column row fragments for the block/entry check.
    pattern = "vpmaddubsw %ymm0, %ymm2, %ymm3|vpmaddwd %ymm0, %ymm2, %ymm3"
    with trace.open("wb") as logfile, subprocess.Popen(cmd, env=env, stderr=subprocess.PIPE) as proc:
        with proc.stderr:
            grep = subprocess.run(["grep", "-aE", "-B18", "-A92", pattern], stdin=proc.stderr,
                                  stdout=logfile, env={**env, "LC_ALL": "C"})
        check(proc.wait() == 0 and grep.returncode == 0, "failed to capture QEMU block entries")


def run(prefix, model, data, out, *, trace=None, taps=None, library=None, dynamic=False):
    args = [HERE / "replay.py", model, data, out]
    if taps:
        args.extend(["--taps", taps])
    if library:
        args.extend(["--library", library])
    launch(prefix, args, trace=trace, dynamic=dynamic)


def fixtures(args, work):
    guest = [args.qemu, "-cpu", "Haswell-v2"]
    print(ort.get_build_info(), flush=True)
    subprocess.run([args.qemu, "--version"], check=True)
    check_cpu(work, guest, args.guest_only)
    paths = {k: args.output / f"{k}.onnx" for k in GRAPHS}
    paths["original"] = args.cache / MODEL
    for key, path in paths.items():
        check(sha256(path) == GRAPHS[key], f"unexpected graph bytes in {path}")
    if args.custom:
        for key, digest in CONTROLS.items():
            check(sha256(args.output / f"{key}.onnx") == digest, f"unexpected {key} graph")
        build = json.loads((args.output / "build.json").read_text(encoding="utf-8"))
        check(sha256(args.output / "kernel.so") == build["plugin_sha256"] and
              sha256(HERE.parent / "avx2/kernel.cc") == build["source_sha256"],
              "run avx2 prepare again after changes to the control library or its source")

    return guest, paths


def verify(args, work):
    guest, paths = fixtures(args, work)
    ids = args.output / "ids.npz"
    mask = validate_inputs(ids, 16)
    reference = None
    original = onnx.load(paths["original"]) if args.audit else None
    cases = [(guest, k) for k in GRAPHS]
    if not args.guest_only:
        cases.insert(0, ([], "original"))
    for prefix, key in cases:
        saturated = bool(prefix) and key == "original"
        label = key if prefix else "native"
        out = work / f"{label}.bin"
        dynamic = args.exec_trace and bool(prefix) and key in ("original", "recode")
        trace = work / "guest.asm" if (args.audit and prefix) or dynamic else None
        run(prefix, paths[key], ids, out, trace=trace, dynamic=dynamic)
        check(sha256(out) == HIDDEN[saturated], f"{label} hidden state mismatch")
        if not saturated:
            if reference is None:
                reference = out
            elif not filecmp.cmp(reference, out, shallow=False):
                raise ValueError(f"{label} differs from {reference.name}")

        if trace:
            expected = {"U8U8", "U8S8"} if key != "recode" else {"U8U8"}
            check_trace(trace, expected, dynamic=dynamic)
            trace.unlink()
        if args.audit:
            model = original if key == "original" else onnx.load(paths[key])
            exposed, taps, hidden = work / "inspect.onnx", work / "taps.npz", work / "inspect.bin"
            names = sorted(dynamic_names(original) | dynamic_names(model))
            expose(model, names, exposed)
            run(prefix, exposed, ids, hidden, taps=taps)
            check(sha256(hidden) == HIDDEN[saturated], "extra outputs changed the graph result")
            digest = audit(original, model, names, taps, mask, saturated=saturated)
            check(digest == BOUNDARIES[saturated], f"{label} intermediate mismatch")
            taps.unlink()

    if args.custom:
        for variant in CONTROLS:
            for prefix in ([guest] if args.guest_only else [guest, []]):
                out = work / "control.bin"
                run(prefix, args.output / f"{variant}.onnx", ids, out, library=args.output / "kernel.so")
                check(sha256(out) == HIDDEN[variant == "raw"], f"custom {variant} mismatch")
    print("PASS  first 16 examples")


def options(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--cache", type=Path, required=True, help="model cache")
    parser.add_argument("--output", type=Path, required=True, help="prepare directory")
    parser.add_argument("--qemu", default="qemu-x86_64", help="QEMU Linux user emulator")
    parser.add_argument("--guest-only", action="store_true", help="skip native VNNI comparison")
    parser.add_argument("--custom", action="store_true", help="load the local avx2 control library")
    return parser


if __name__ == "__main__":
    parser = options(__doc__)
    parser.add_argument("--audit", action="store_true", help="translation log and integer outputs")
    parser.add_argument("--exec-trace", action="store_true",
                        help="also match QEMU block entries for original and recode (requires grep)")
    with tempfile.TemporaryDirectory(prefix="mlas-") as tmp:
        verify(parser.parse_args(), Path(tmp))
