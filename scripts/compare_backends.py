"""Compare exhaustive signed-byte tables in Lean, ONNX and TOSA implementations."""

import argparse
import io
import json
import subprocess
from importlib.metadata import version
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx.reference import ReferenceEvaluator
from tosa_tools import tosa_reference_model as reference_model

from inspect_onnx import BINARY, inspect_model
from make_example import make_model
from tosa_graph import tosa_graph

CASES = {
    "half": (1, 2, 0, 0),
    "identity": (1, 1, 0, 0),
    "input_min": (1, 2, -128, 0),
    "input_max": (1, 2, 127, 0),
    "output_min": (1, 2, 0, -128),
    "output_max": (1, 2, 0, 127),
    "negative_shifted": (3, 4, 13, -4),
    "saturating": (3, 2, -127, 126),
    "hidden": (1, 256, -1, 127),
    "shift_62": (1, 2**32, 0, 0),
    "large_ratio": (2**21, 1, 7, -5),
    "channels": ([1, 2, 3, 0.5, 1.5, 0.0078125], [2] * 6, 13, -4),
    "broadcast": (1, [1, 2, 4, 8], -17, 19),
}


def lean_table(channel):
    args = [str(channel[k]) for k in ("multiplier", "shift", "input_zero_point", "output_zero_point")]
    rows = subprocess.check_output([BINARY, "rows", *args], text=True, timeout=20)
    return np.genfromtxt(io.StringIO(rows), names=True, delimiter=",", dtype=np.int64)


def onnx_runners(model):
    """Build all three evaluators once per isolated probe graph."""
    yield "reference", ReferenceEvaluator(model)
    for opt in ("ORT_DISABLE_ALL", "ORT_ENABLE_ALL"):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = opts.inter_op_num_threads = 1
        opts.graph_optimization_level = getattr(ort.GraphOptimizationLevel, opt)
        yield opt, ort.InferenceSession(model.SerializeToString(), sess_options=opts,
                                       providers=["CPUExecutionProvider"])


def compare_edge(name, edge, export=None, generated=None):
    # Isolate the pair. A user-supplied graph is never run.
    channels, per_channel = edge["channels"], edge["per_channel"]
    a, b = ([c[k] for c in channels] for k in ("input_scale", "output_scale"))
    iz, oz = channels[0]["input_zero_point"], channels[0]["output_zero_point"]
    model = generated if generated is not None else make_model(
        a if per_channel else a[0], b if per_channel else b[0], iz, oz)
    x = np.arange(-128, 128, dtype=np.int8)
    if per_channel:
        x = np.repeat(x[:, None], len(channels), axis=1)
    outputs = {key: session.run(None, {"x": x})[0] for key, session in onnx_runners(model)}
    ref = outputs.pop("reference")
    tosa = tosa_graph(list(x.shape), channels, per_channel)
    values, status = reference_model.run(tosa, [x])
    if status != reference_model.GraphStatus.TOSA_VALID:
        raise AssertionError(f"{name} returned {status}")
    target = values[0]
    corrected = tosa_graph(list(x.shape), channels, per_channel, repair=True)
    fixed, fixed_status = reference_model.run(corrected, [x])
    if fixed_status != reference_model.GraphStatus.TOSA_VALID:
        raise AssertionError(f"{name} correction graph returned {fixed_status}")
    repaired = fixed[0]
    np.testing.assert_array_equal(repaired, ref, strict=True, err_msg=f"{name}: TOSA repair")
    for label, observed in [("ONNX reference", ref), *outputs.items(), ("TOSA", target)]:
        if observed.dtype != np.int8 or observed.shape != x.shape:
            raise AssertionError(f"{name} {label} has incorrect type or shape")
    tables = np.stack([lean_table(c) for c in channels], axis=-1).reshape(x.shape)
    pairs = [
        ("x", x), ("onnx", ref), ("corrected", ref), ("rvv_rne", ref),
        ("tosa", target), ("rvv_rnu", target), *(("onnx", out) for out in outputs.values()),
    ]
    for key, expected in pairs:
        np.testing.assert_array_equal(tables[key], expected, err_msg=f"{name}: {key}")
    diffs = int((ref != target).sum())
    if diffs != sum(c["mismatches"] for c in channels):
        raise AssertionError(f"{name}: scan and runtime disagree on mismatch count")
    if export:
        directory = export / name
        directory.mkdir()
        (directory / "source.onnx").write_bytes(model.SerializeToString())
        (directory / "target.tosa").write_bytes(tosa)
        (directory / "repaired.tosa").write_bytes(corrected)
        np.save(directory / "repaired.npy", repaired, allow_pickle=False)
        (directory / "scan.json").write_text(json.dumps(edge, indent=2) + "\n", encoding="utf-8")
        for filename, data in [("x", x), ("onnx", ref), ("tosa", target)]:
            np.save(directory / f"{filename}.npy", data, allow_pickle=False)
    print(f"{name:<20} {x.size:>5} values  {diffs:>4} ONNX/TOSA differences  0 oracle errors")
    return x.size, diffs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, help="extract supported edges instead of built-in cases")
    parser.add_argument("--export", type=Path, help="new directory for isolated graphs and tensors")
    args = parser.parse_args()
    generated = {}
    if args.model:
        report = inspect_model(onnx.load_model(args.model, load_external_data=False))
        if report["status"] == "unsupported":
            raise ValueError("unsupported edge, run scripts/inspect_onnx.py for details")
        edges = {f"edge_{i}": edge for i, edge in enumerate(report["edges"])}
    else:
        generated = {name: make_model(*values) for name, values in CASES.items()}
        edges = {name: inspect_model(model)["edges"][0] for name, model in generated.items()}
    if args.export:
        args.export.mkdir()
    for package in ("onnx", "onnxruntime", "tosa-tools"):
        print(f"{package} {version(package)}")
    counts, diffs = zip(*(compare_edge(name, edge, args.export, generated.get(name))
                          for name, edge in edges.items()))
    print(f"Passed {len(edges)} graph pairs, {sum(counts)} values, {sum(diffs)} cross-standard "
          "differences, 0 after correction")


if __name__ == "__main__":
    main()
