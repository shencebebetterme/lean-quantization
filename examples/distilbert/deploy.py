#!/usr/bin/env python3
"""Run standard ONNX exports and independent AVX2 controls on the same Haswell-v2 guest."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

from run import WORK, build_lean
from sst2 import HERE, N, acquire, digest, inputs, schedules, table, validate, write_json
from results import read, replay, save

import numpy as np
import onnxruntime as ort
import onnxruntime.capi.onnxruntime_pybind11_state as runtime

from graphs import checked
from inference import forward, session

MLAS = HERE.parent / "mlas"
sys.path.insert(0, str(MLAS))
from audit import check_trace
from verify import launch
sys.path.pop(0)

MODELS = {"full": "full", "recode": "recode", "raw": "full-raw", "split": "split"}
EXTRA = {"optimized-full": "full", "optimized-recode": "recode",
         "compact": "repair/compact", "unguarded": None}
SAMPLE = np.r_[248:256, 520:528]
FEATURES = dict(avx2="1", fma="1", xcr0="0x7", avx512f="0", avx512vnni="0",
                avxvnni="0", avxvnniint8="0", amxtile="0")
COLUMNS = [f"{cpu}/{model}" for cpu in ("guest", "native") for model in MODELS]
MORE = [f"{cpu}/{model}" for cpu in ("guest", "native") for model in EXTRA]
LINKS = [
    ("guest/recode", "guest/full"), ("guest/split", "guest/raw"),
    ("guest/recode", "guest/split"), ("guest/full", "guest/raw"),
    ("native/recode", "native/full"), ("native/recode", "native/split"),
    ("native/recode", "guest/recode"), ("native/full", "guest/full"),
    ("native/raw", "guest/raw"), ("native/split", "guest/split"),
]
EXTENDED_LINKS = [
    (f"{cpu}/{a}", f"{cpu}/{b}")
    for cpu in ("guest", "native") for a, b in (
        ("optimized-recode", "optimized-full"), ("full", "optimized-full"),
        ("recode", "optimized-recode"), ("recode", "compact"), ("full", "compact"),
        ("compact", "unguarded"), ("recode", "unguarded"))
] + [(f"native/{k}", f"guest/{k}") for k in EXTRA]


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


def fragment(key):
    return "U8U8" if key.endswith("recode") else "U8S8"


def graph_paths(out, extended, work):
    paths = {key: out / f"{name}.onnx" for key, name in MODELS.items()}
    if extended:
        from gathers import diagnostic
        paths.update({key: out / f"{name}.onnx" for key, name in EXTRA.items() if name})
        validate(paths["compact"].is_file(), "run signed.py prepare to create repair/compact.onnx")
        # The negative control only lives in the temporary measurement directory.
        body, _ = diagnostic(out)
        paths["unguarded"] = work / "diagnostic.onnx"
        paths["unguarded"].write_bytes(body)
    return paths


def guest_scores(work, out, qemu, jobs, paths, data, *, sample=False):
    guest = [qemu, "-cpu", "Haswell-v2"]
    traces = {}
    path = work / "inputs.npz"
    count = len(SAMPLE) if sample else N
    cohort = {k: v[SAMPLE] for k, v in data.items()} if sample else data
    np.savez(path, **cohort)

    def run(key):
        output = work / f"{key}.f32"
        args = [HERE / "worker.py", paths[key], path, output]
        if key.startswith("optimized-"):
            args.append("--optimized")
        if sample:
            args.append("--sample")
        if key in ("raw", "split"):
            launch(guest, [*args, "--plugin", out / "kernel.so"])
        else:
            trace = work / f"{key}.asm"
            launch(guest, args, trace=trace)
            expected = {fragment(key)}
            check_trace(trace, expected)
            traces[key] = sorted(expected)
        validate(output.stat().st_size == count * 8, "incomplete guest output")
        return f"guest/{key}", np.fromfile(output, "<f4").reshape(count, 2)

    order = ("compact", "unguarded", "split", "raw", "full", "recode",
             "optimized-full", "optimized-recode")
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        scores = dict(pool.map(run, [k for k in order if k in paths]))
    validate(len(scores) == len(paths), "unexpected deployment graph")
    return scores, traces


def generate(cache, out, destination, qemu, jobs, extended=False):
    info = checked(cache, out)
    data, _ = inputs(cache)
    qemu = Path(shutil.which(qemu) or qemu).resolve(strict=True)
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        work = Path(tmp)
        paths = graph_paths(out, extended, work)
        hashes = {key: digest(path) for key, path in paths.items()}
        cpu = check_cpu(qemu, work)
        scores, traces = guest_scores(work, out, qemu, jobs, paths, data)
        for key, file in paths.items():
            plugin = out / "kernel.so" if key in ("raw", "split") else None
            native = session(file, 4, plugin, optimized=key.startswith("optimized-"))
            scores[f"native/{key}"] = forward(native, data, schedules()["ordered"])
            validate(digest(file) == hashes[key], "model changed during measurement")
    destination.mkdir(parents=True, exist_ok=True)
    save(destination / "logits.csv", scores, COLUMNS + MORE if extended else COLUMNS)
    return dict(
        qemu=subprocess.check_output([qemu, "--version"], text=True).splitlines()[0],
        qemu_sha256=digest(qemu), cpu=cpu, guest_model="Haswell-v2",
        ort_version=ort.__version__, ort_build=ort.get_build_info(),
        ort_extension_sha256=digest(Path(runtime.__file__)), translated_fragments=traces,
        plugin_sha256=info["build"]["plugin_sha256"],
        models=hashes,
        inputs={k: sha256(v.tobytes()).hexdigest() for k, v in data.items()})


def check_capture(capture):
    validate(capture["cpu"]["guest"] == FEATURES and capture["guest_model"] == "Haswell-v2" and
             capture["ort_version"] == "1.24.4" and "2d924974ef" in capture["ort_build"],
             "unexpected CPU or runtime record")
    hashes = capture["models"]
    extended = "compact" in hashes
    expected = MODELS | EXTRA if extended else MODELS
    originals = [k for k in expected if not k.startswith("optimized-")]
    validate(set(hashes) == set(expected) and
             all(re.fullmatch("[a-f0-9]{64}", h) for h in hashes.values()) and
             len({hashes[k] for k in originals}) == len(originals) and
             all(hashes[k] == hashes[k.removeprefix("optimized-")] for k in hashes),
             "inconsistent graph hashes")
    validate(capture["translated_fragments"] == {k: [fragment(k)] for k in expected
                                                 if k not in ("raw", "split")},
             "unexpected translation record")
    return extended


def attest(evidence, out, labels, nanoda, capture=None):
    create = capture is not None
    if not create:
        capture = json.loads((evidence / "capture.json").read_text(encoding="utf-8"))
    extended = check_capture(capture)
    identical = [("guest/full", "guest/raw"), ("guest/recode", "guest/split"),
                 ("native/recode", "native/split")]
    if extended:
        identical.extend((f"{cpu}/recode", f"{cpu}/compact") for cpu in ("guest", "native"))
    result = replay(evidence, out / "deploy", labels, nanoda=nanoda, create=create,
                    columns=COLUMNS + MORE if extended else COLUMNS,
                    links=LINKS + EXTENDED_LINKS if extended else LINKS, identical=identical)
    if create:
        write_json(evidence / "capture.json", dict(**capture, logits=result))


def check_sample(observed, scores, traces):
    validate(set(observed) == {f"guest/{k}" for k in traces}, "sample missing graphs")
    for key, values in observed.items():
        validate(values.dtype == np.dtype("<f4") and values.shape == (len(SAMPLE), 2) and
                 values.tobytes() == scores[key][SAMPLE].tobytes(), f"sample logits changed at {key}")


def sample(cache, out, evidence, qemu, jobs):
    """Check two complete batches on the guest using only standard ONNX graphs."""
    meta = json.loads((evidence / "capture.json").read_text(encoding="utf-8"))
    extended = check_capture(meta)
    scores = read(evidence / "logits.csv", COLUMNS + MORE if extended else COLUMNS)
    checked(cache, out)
    data, _ = inputs(cache)
    validate(meta["inputs"] == {k: sha256(v.tobytes()).hexdigest() for k, v in data.items()},
             "input hash mismatch")
    qemu = Path(shutil.which(qemu) or qemu).resolve(strict=True)
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        work = Path(tmp)
        check_cpu(qemu, work)
        all_paths = graph_paths(out, extended, work)
        paths = {k: all_paths[k] for k in meta["translated_fragments"]}
        for key, file in paths.items():
            validate(meta["models"][key] == digest(file), f"unexpected {key} model")
        observed, traces = guest_scores(work, out, qemu, jobs, paths, data, sample=True)
        validate(traces == meta["translated_fragments"], "sample kernel trace mismatch")
        check_sample(observed, scores, traces)
        print(f"Matched {len(observed)} guest runs × {len(SAMPLE)} rows × 2 score words", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("measure", "replay", "sample"),
                        help="measure full runs, replay score proofs, or replay and rerun two guest batches")
    parser.add_argument("--cache", type=Path, default=WORK / "cache")
    parser.add_argument("--out", type=Path, default=WORK / "run")
    parser.add_argument("--evidence", type=Path, default=HERE / "evidence/deploy")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--extended", action="store_true",
                        help="also measure optimized stock graphs, compact and an unsafe control")
    parser.add_argument("--jobs", type=int, choices=(1, 2, 3, 4), default=1)
    parser.add_argument("--qemu", default="qemu-x86_64")
    parser.add_argument("--nanoda", action="store_true")
    args = parser.parse_args()
    if args.extended and args.action != "measure":
        parser.error("replay and sample detect the recorded variants automatically")
    cache, out = args.cache.resolve(), args.out.resolve()
    run = args.action == "measure"
    acquire(cache, offline=args.offline, data_only=args.action == "replay")
    build_lean()
    evidence = out / "evidence/deploy" if run else args.evidence
    capture = generate(cache, out, evidence, args.qemu, args.jobs, args.extended) if run else None
    _, y = table(cache)
    attest(evidence, out, y, args.nanoda, capture)
    if args.action == "sample":
        sample(cache, out, evidence, args.qemu, args.jobs)


if __name__ == "__main__":
    main()
