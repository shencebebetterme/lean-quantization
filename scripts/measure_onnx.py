"""Measure an isolated scalar int8 DQ → Q edge and fit a single TOSA RESCALE.

Exit 0 only for a replayed table proof and matching serialized target.
Exit 1 retains negative evidence. Exit 2 means unsupported input or failure.
No inference about arbitrary devices or IEEE-754 implementations is made.
"""

import argparse
import csv
import hashlib
import json
import math
import platform
import subprocess
import sys
import tempfile
import warnings
from fractions import Fraction
from importlib.metadata import version
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper

from compare_backends import onnx_runners
from inspect_onnx import direct_edges, edge_operands
from make_example import make_model
from measured_record import MAX_POSITIONS, record
from observed_table import DOMAIN, fit, ideal_outputs
from sweep_tosa import observe, probes
from tosa_graph import tosa_graph

DEFAULT_LIMIT = 1 << 22


def isolate(model, output_name, limit):
    """Copy only approved scalar parameters and standard operator attributes."""
    pairs, constants, tensors = direct_edges(model)
    if output_name is not None:
        pairs = [(dq, q) for dq, q in pairs if q.output[0] == output_name]
    if len(pairs) != 1:
        raise ValueError("select one direct pair with --edge QUANTIZE_OUTPUT_NAME")
    dq, q = pairs[0]
    shape, a, b, iz, oz = edge_operands(dq, q, constants, tensors)
    if a.ndim or b.ndim:
        raise ValueError("measurement requires scalar scales and zero points")
    if shape is None or any(d is None or d <= 0 for d in shape):
        raise ValueError("measurement requires a static, nonempty tensor")
    if math.prod(shape) > limit:
        raise ValueError("input exceeds --max-elements, raise it for a larger probe")
    if not all(np.isfinite(x) and x >= np.finfo(np.float32).tiny for x in (a, b)):
        raise ValueError("expected positive normal binary32 scales")
    if dq.overload or q.overload:
        raise ValueError("overloaded operators are unsupported")
    probe = make_model(a, b, iz, oz)
    for info in (probe.graph.input[0], probe.graph.output[0]):
        info.CopyFrom(helper.make_tensor_value_info(info.name, TensorProto.INT8, shape))
    for original, node in zip((dq, q), probe.graph.node, strict=True):
        node.attribute.extend(original.attribute)
    onnx.checker.check_model(probe, full_check=True)
    edge = {
        "input": dq.input[0], "intermediate": q.input[0], "output": q.output[0], "shape": shape,
        "input_zero_point": iz, "output_zero_point": oz,
        "input_scale": float(a), "output_scale": float(b),
        "input_scale_bits": f"0x{int(a.view(np.uint32)):08x}",
        "output_scale_bits": f"0x{int(b.view(np.uint32)):08x}",
    }
    return probe, edge


def differences(frames, outputs):
    """Require even repeated occurrences of one code to agree with its first observation."""
    xs = frames.ravel()
    if not np.array_equal(xs[:256], np.arange(-128, 128, dtype=np.int8)):
        raise ValueError("incomplete or reordered signed-byte sweep")
    baseline = outputs["reference"][:256]
    expected = baseline[xs.astype(np.int16) + 128]
    bad = np.zeros(xs.size, dtype=bool)
    for values in outputs.values():
        bad |= values != expected
    if not bad.any():
        return None
    k = int(bad.argmax())
    frame, lane = divmod(k, math.prod(frames.shape[1:]))
    return {"inputs": np.unique(xs[bad]).tolist(),
            "first": {"x": int(xs[k]), "frame": frame, "flat_lane": lane,
                      "first_reference": int(expected[k]),
                      **{key: int(y[k]) for key, y in outputs.items()}}}


def replay_target(folder, frames, outputs, edge, candidate):
    profile = {**candidate, "input_zero_point": edge["input_zero_point"],
               "output_zero_point": edge["output_zero_point"]}
    binary = tosa_graph(edge["shape"], [profile], False)
    path = folder / "target.tosa"
    path.write_bytes(binary)
    worker = Path(__file__).with_name("sweep_tosa.py")
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        work = Path(tmp) / "run"
        run = subprocess.run([sys.executable, worker, path, work, *map(str, edge["shape"])],
                             capture_output=True, text=True, timeout=300)
        if run.returncode:
            raise ValueError("TOSA replay failed: " + (run.stdout + run.stderr)[-1200:])
        (work / "target.mlir").rename(path.with_suffix(".mlir"))
        (folder / "tosa.log").write_text(run.stdout + run.stderr, encoding="utf-8")
        values = np.load(work / "observed.npy", allow_pickle=False)
    if values.dtype != np.int8 or values.shape != (frames.size,):
        raise ValueError("invalid TOSA sweep output")
    outputs["tosa"] = values
    conflict = differences(frames, outputs)
    if conflict:
        path.rename(folder / "rejected.tosa")
        path.with_suffix(".mlir").rename(folder / "rejected.mlir")
        return {"status": "target_disagreement", "target_disagreement": conflict}
    return {"status": "measured_fit", "target_sha256": hashlib.sha256(binary).hexdigest()}


def audit(folder, raw, output_name, limit):
    probe, edge = isolate(onnx.load_model_from_string(raw), output_name, limit)
    binary = probe.SerializeToString()
    (folder / "probe.onnx").write_bytes(binary)
    frames = probes(edge["shape"])
    iz, oz = edge["input_zero_point"], edge["output_zero_point"]
    ratio = Fraction(edge["input_scale"]) / Fraction(edge["output_scale"])
    ideal = ideal_outputs(ratio, iz, oz)
    outputs = {}
    with warnings.catch_warnings(record=True) as caught, np.errstate(all="warn"):
        warnings.simplefilter("always", RuntimeWarning)
        for name, runner in onnx_runners(probe):
            if name == "reference":
                operators = [type(op).__name__ for op in runner.rt_nodes_]
            try:
                outputs[name] = observe(frames, lambda x: runner.run(None, {"x": x}))
            except Exception as error:
                raise ValueError(f"{name} could not evaluate the extracted pair: {error}") from error
    if set(outputs) != {"reference", "ORT_DISABLE_ALL", "ORT_ENABLE_ALL"}:
        raise ValueError("incomplete ONNX runtime coverage")
    alerts = sorted({str(w.message) for w in caught if issubclass(w.category, RuntimeWarning)})
    table = outputs["reference"][:256].tolist()
    conflict = differences(frames, outputs)
    report = {
        "scope": "isolated signed int8 edge, measured table only, fixed zero points",
        "source_sha256": hashlib.sha256(raw).hexdigest(),
        "probe_sha256": hashlib.sha256(binary).hexdigest(),
        "edge": edge, "stored_scale_ratio": str(ratio),
        "versions": {p: version(p) for p in ("onnx", "onnxruntime", "numpy", "tosa-tools")},
        "platform": platform.platform(), "provider": "CPUExecutionProvider",
        "reference_operators": operators,
        "input_count": 256, "frames": len(frames), "positions_per_runtime": frames.size,
        "reference_vs_exact_ratio_inputs": [x for x in DOMAIN if table[x + 128] != ideal[x + 128]],
        "runtime_disagreement": conflict, "runtime_warnings": alerts, "kernel_replay": False,
    }
    if conflict or alerts:
        report["status"] = "runtime_disagreement" if conflict else "runtime_warning"
    else:
        candidate, witness = fit(folder, table, iz, oz, ratio, report["reference_vs_exact_ratio_inputs"])
        report.update(candidate=candidate, conflict_rows=witness, kernel_replay=True)
        if candidate is None:
            report["status"] = "no_single_rescale"
        else:
            report.update(replay_target(folder, frames, outputs, edge, candidate))
    if (report["status"] in ("measured_fit", "no_single_rescale")
            and frames.size <= MAX_POSITIONS and len(edge["shape"]) <= 32):
        (folder / "capture.json").write_bytes(record(report, frames, outputs))
    with (folder / "rows.csv").open("w", newline="") as fp:
        writer = csv.writer(fp)
        writer.writerow(["x", "exact_ratio", *outputs])
        writer.writerows(zip(DOMAIN, ideal, *(y[:256] for y in outputs.values()), strict=True))
    (folder / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


def measure(model, output, *, edge=None, max_elements=DEFAULT_LIMIT):
    if output.exists():
        raise FileExistsError(f"output must be a new directory: {output}")
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        folder = Path(tmp) / "evidence"
        folder.mkdir()
        report = audit(folder, model.read_bytes(), edge, max_elements)
        folder.rename(output)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path, help="new directory for evidence")
    parser.add_argument("--edge", help="Q output name, required for multiple direct edges")
    parser.add_argument("--max-elements", type=int, default=DEFAULT_LIMIT,
                        help="limit elements per frame (default %(default)s)")
    args = parser.parse_args()
    try:
        report = measure(args.model, args.output, edge=args.edge, max_elements=args.max_elements)
    except Exception as error:
        print(f"measure_onnx: {error}", file=sys.stderr)
        return 2
    print(json.dumps(report, allow_nan=False))
    return 0 if report["status"] == "measured_fit" else 1


if __name__ == "__main__":
    sys.exit(main())
