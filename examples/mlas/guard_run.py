"""Replay three ONNX correction rules on the Qwen2.5 ARC prefix."""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from arc_proof import pack
from arc_scores import certify, summarize
from audit import check
from direct import COLS, VOCAB, WIDTH, digest
from row_guard import emit
from guard_proof import COUNT, MODES, PAIRS, groups, metadata, unpack, certify as certify_trace
from verify import HERE, launch, sha256


def single_site(work):
    """Bind OnePair.Guard.correct to these exact weights and Gather."""
    root = HERE.parents[1]
    tensors = unpack()
    for key in ("activation.u8", "points.u8", "raw.i32", "exact.i32"):
        (work/key).write_bytes(tensors[key])
    measured = json.loads(subprocess.check_output(
        ["lake", "env", "lean", "-DwarningAsError=true", "--run", HERE/"OnePair.lean",
         work/"original.s8", work/"adjacent.s8", work/"order.txt", "1123", "62", work], cwd=root, text=True))
    check(measured == [-7, -127], "unexpected unsafe pair for guard experiment")


def collect(args, graphs, directory, prompts, library, native, wide):
    reference = metadata()
    modes = ["guest", "tap"] + (["native"] if native else [])
    guest = [args.qemu, "-cpu", "Haswell-v2"]
    with tempfile.TemporaryDirectory(prefix="guard-", dir=directory) as tmp:
        work = Path(tmp)
        inputs = work/"ids.json"
        inputs.write_text(json.dumps(prompts))
        names = {f"{kind}-{mode}": (kind, mode) for kind in modes for mode in MODES}
        for name, (kind, mode) in names.items():
            src = graphs["raw" if kind == "native" else "stock"]
            out = work/f"{name}.onnx"
            fingerprint = emit(src, out, mode, taps=kind != "guest", control=kind == "native")
            check(fingerprint == reference["graphs"][name], f"changed guard graph {name}")
            if args.replay:
                out.unlink()
        if wide:
            names["wide-row"] = ("wide", "row")

        def run(item):
            name, (kind, mode) = item
            diagnostic = kind in ("native", "tap")
            out = directory/(name + (".npz" if diagnostic else ".f32"))
            if args.replay or (args.resume and out.exists()):
                return
            temp = work/out.name
            model = "guest-row" if kind == "wide" else name
            command = [HERE/("guard_worker.py" if diagnostic else "arc_worker.py"),
                       work/f"{model}.onnx", inputs, temp]
            if not diagnostic:
                command.append("qwen25")
            if kind == "native":
                command.extend(["--library", library])
            launch(guest if kind in ("guest", "tap") else [], command)
            temp.replace(out)

        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            list(pool.map(run, names.items()))


def evidence(directory, lengths, *, native, wide):
    """Compare raw/adjusted tensors and final logits using complete bytes."""
    n = len(lengths)
    arrays, outputs = {}, {}
    for mode in MODES:
        key = "guest-"+mode
        logits = (directory/f"{key}.f32").read_bytes()
        check(len(logits) == n*VOCAB*4, "incomplete vocabulary capture")
        outputs[key] = np.frombuffer(logits, "<f4").reshape(n, VOCAB)
    if wide:
        outputs["wide-row"] = np.fromfile(directory/"wide-row.f32", "<f4").reshape(n, VOCAB)
    for route in ["tap"] + (["native"] if native else []):
        for mode in MODES:
            with np.load(directory/f"{route}-{mode}.npz", allow_pickle=False) as data:
                a, zero, raw, changed, logits = (data[key] for key in
                                                ("activation", "zero", "raw", "changed", "scores"))
                check(a.shape == (COUNT, WIDTH) and zero.shape == (n,) and a.dtype == zero.dtype == np.uint8
                      and raw.shape == changed.shape == (COUNT, COLS) and raw.dtype == changed.dtype == np.int32
                      and logits.shape == (n, VOCAB) and logits.dtype == np.dtype("<f4"), "invalid diagnostics")
                for key, tensor in [("activation.u8", a), ("points.u8", np.repeat(zero, lengths)),
                                    ("raw.i32", raw), (mode+".i32", changed)]:
                    value = tensor.tobytes()
                    check(arrays.setdefault(key, value) == value, f"changed integer tensor {key}")
                if route == "tap":
                    check(logits.tobytes() == outputs["guest-"+mode].tobytes(), "diagnostic changed logits")
                else:
                    outputs["native-"+mode] = logits
    arrays["scores.f32"] = b"".join(outputs["guest-"+m][17].tobytes() for m in ("pair", "exact"))
    return outputs, arrays


def run(args, graphs, directory, prompts, questions, codes, full, results, library):
    folder = directory/"guards"
    folder.mkdir(exist_ok=True)
    native, wide = "native-raw" in full, "native-stock" in full
    collect(args, graphs, folder, prompts, library, native, wide)
    lengths = list(map(len, prompts))
    outputs, tensors = evidence(folder, lengths, native=native, wide=wide)
    check(outputs["guest-exact"].tobytes() == full["adjacent"].tobytes(),
          "exact post-correction differs from the single adjacent swap")
    if wide:
        check(outputs["wide-row"].tobytes() == full["native-stock"].tobytes(),
              "centered row guard changed widening-backend results")
    expected = metadata()
    check(lengths == expected["lengths"] and tensors == unpack(), "guard capture changed")
    records = groups(expected)
    certify_trace(expected, tensors, records)
    widths = np.array([q["choices"] for q in questions], dtype=np.uint8)
    widths.tofile(folder/"widths.u8")
    runs = {}
    for key, output in outputs.items():
        check(digest(output) == expected["outputs"][key], f"changed {key} vocabulary")
        path = folder/f"{key}.f32"
        if key.startswith("native-"):
            output.tofile(path)
        runs[key] = summarize(folder, key, output, questions, codes, widths)
    certify(folder, runs)
    all_runs = results | runs
    for name, (left, right) in PAIRS.items():
        if left in all_runs and right in all_runs:
            actual = [pack(*triple) for triple in zip(questions, all_runs[left]["rows"],
                                                       all_runs[right]["rows"], strict=True)]
            check(actual == records[name], f"changed four-choice scores in {name}")
    fingerprint = {k: v for k, v in expected["graphs"].items()
                   if native or not k.startswith("native-")}
    return dict(graphs=fingerprint, results=runs, tensors=expected["tensors"])
