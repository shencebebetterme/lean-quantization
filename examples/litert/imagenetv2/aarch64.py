"""Cross-compile five IREE partitions and replay a prepared panel on emulated Cortex-A76."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import multiprocessing
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

import artifact
import capture
import sparse
from arm64 import CPU, TRIPLE, Guest
from audit import EVIDENCE, directory, load, write
from corpus import SPLITS, check
from cpu import compile_program
from device import CACHE, compare, inputs, read_batch, references, version_check
from experiment import equal
from lowering import run_graph
from network import INPUT, RGB, invoke
from protocol import STEM
from stem import Partition, Runner, witness
from witnesses import COUNTS, lane_rows


def compile_guest(root, guest):
    path = root / "aarch64.vmfb"
    subprocess.run(["iree-compile", "--mlir-disable-threading", "--iree-input-type=tosa",
                    "--iree-hal-target-backends=llvm-cpu",
                    f"--iree-llvmcpu-target-triple={TRIPLE}", f"--iree-llvmcpu-target-cpu={CPU}",
                    root / "model.mlir", "-o", path], check=True)
    return path, guest.invoke


def cut_data(panel):
    data = {}
    folder = directory(STEM)
    for name in dict.fromkeys(item.split for item in panel):
        selected = {item.index for item in panel if item.split == name}
        doc = load(folder / f"{name}.json")
        rows = lane_rows(folder / f"{name}.lanes.xz", doc["cases"]["lane_sha256"])
        for i, row in enumerate(rows):
            if i in selected:
                data[name, i] = row
    return [data[item.split, item.index] for item in panel]


def trace_summary(record):
    fields = ("translated_sites", "smlal", "smlal2")
    counts = Counter(tuple(row[k] for k in fields) for row in record["traces"])
    return {
        "executable_sha256": record["executable_sha256"],
        "site_counts": [{"runs": n, **dict(zip(fields, key, strict=True))}
                        for key, n in sorted(counts.items())],
    }


def evaluate(name, args, panel, original):
    rt = Runner(args.cache)
    program = (sparse.program(rt) if name == "sparse" else
               Partition(name, rt.q, rt.table).serialize([rt.layer], taps=True))
    digest = sha256(program).hexdigest()
    if name != "sparse":
        for split in SPLITS:
            pinned = load(directory(STEM) / f"{split}.json")
            check(digest == pinned["tosa_sha256"][name], f"{name}: changed TOSA graph")
    root = args.export / name
    expected = original if name == "sparse" else references(panel, name)
    cuts = cut_data(panel) if name == "single" else [None] * len(panel)
    scores = args.export / f"{name}.u8"
    body_digest = sha256()
    changes = 0
    with TemporaryDirectory() as tmp, scores.open("xb") as stream:
        # One private tool directory per guest so translation logs cannot clash.
        guest = Guest(Path(tmp) / "tools", args.cache / "aarch64", True)
        _, runners = compile_program(root, program, floating=(name == "mixed"))
        if name == "sparse":
            sparse.verify(root)
        else:
            artifact.verify(name, root, program)
        runners.append(compile_guest(root, guest))
        rows = zip(inputs(args.batch, panel), original, expected, cuts, strict=True)
        for raw, baseline, target, cut in rows:
            rgb = np.frombuffer(raw, dtype=np.uint8).reshape(RGB)
            base = invoke(rt.full, 0, rgb)
            check(base.tobytes() == baseline, "default runtime differs from published scores")
            equal(invoke(rt.debug, 0, rgb), base, "tap control")
            feed = rt.debug.get_tensor(INPUT)
            measured = rt.debug.get_tensor(110)
            equal(invoke(rt.tail, 110, measured), base, "cut control")
            # run_graph checks Arm TOSA and both independent CLI builds.
            # Its return is the last runtime's output, here the AArch64 module.
            output, = run_graph(program, runners, feed, 1)
            body_digest.update(output.tobytes())
            count = int(np.count_nonzero(output != measured))
            changes += count
            if cut is not None:
                n, _, _ = COUNTS.unpack_from(cut)
                check(count == n and witness(rt.layer, rt.q, feed, measured, output) ==
                      cut[COUNTS.size:], "guest produced a different scalar discrepancy")
            if name in ("mixed", "integer", "sparse"):
                equal(output, measured, "guest repair")
            value = invoke(rt.tail, 110, output).tobytes()
            check(value == target, f"{name}: rejoined scores changed")
            stream.write(value)
        record = guest.report[name]
        check(len(record["traces"]) == len(panel), f"{name}: missing translated sites")
    with scores.open("rb") as result:
        summary = compare(panel, original, result)
    return {
        "tosa_sha256": digest, "stem_sha256": body_digest.hexdigest(),
        "stem_changes": changes, **trace_summary(record), "against_default": summary,
    }


def replay(args):
    version_check("numpy", "iree-base-compiler", "iree-base-runtime", "ai-edge-litert", "tosa-tools")
    panel = read_batch(args.batch)
    original = references(panel, "default")
    capture.model_files(args.cache, args.offline)
    if not args.offline:
        # Fetch and verify the pinned guest tools once before creating workers.
        with TemporaryDirectory() as tmp:
            Guest(Path(tmp) / "tools", args.cache / "aarch64", False)
    args.export.mkdir(mode=0o700, parents=True)
    with ProcessPoolExecutor(max_workers=args.workers,
                             mp_context=multiprocessing.get_context("spawn")) as pool:
        tasks = {name: pool.submit(evaluate, name, args, panel, original) for name in (*STEM[1:], "sparse")}
        modules = {name: task.result() for name, task in tasks.items()}
    check(modules["mixed"]["stem_sha256"] == modules["integer"]["stem_sha256"] ==
          modules["sparse"]["stem_sha256"],
          "repaired guest outputs differ")
    report = {
        "cpu": CPU, "target": TRIPLE, "emulator": "QEMU 7.2.22",
        "count": len(panel), "input_bytes": len(panel) * 224 * 224 * 3,
        "distinct_inputs": len({item.digest for item in panel}),
        "stem_codes_per_module": len(panel) * 112 * 112 * 32,
        "modules": modules,
    }
    write(args.export / "guest.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=Path, required=True, help="an output from device.py pack")
    parser.add_argument("--export", type=Path, required=True, help="fresh local export directory")
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--workers", type=int, choices=range(1, 6), default=1)
    args = parser.parse_args()
    report = replay(args)
    manifest = load(args.batch / "batch.json")
    if manifest["split"] == "all" and manifest["limit"] is None:
        check(report == load(EVIDENCE / "aarch64.json"), "guest report differs from published run")
    print(f"Checked {report['count']} selected inputs on five Cortex-A76 modules under QEMU.")


if __name__ == "__main__":
    main()
