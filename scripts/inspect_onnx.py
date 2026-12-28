"""Audit direct top-level ONNX DequantizeLinear -> QuantizeLinear edges.

Only exact signed-byte, unblocked opset 23 profiles are certified. The model
is never executed. Exit 0 means matching output codes on all inspected edges,
1 means a counterexample and 2 means incomplete coverage or invalid input.
"""

import argparse
import json
import math
import subprocess
import sys
from fractions import Fraction
from functools import lru_cache
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

BINARY = Path(__file__).resolve().parents[1] / ".lake/build/bin/qaudit"


def is_exact_normal(value):
    """Check that a rational is exactly zero or a normal binary32 number."""
    if not value:
        return True
    n, d = abs(value.numerator), value.denominator
    if d & (d - 1):
        return False
    exponent = n.bit_length() - d.bit_length()
    significand = n // (n & -n)
    return -126 <= exponent <= 127 and significand.bit_length() <= 24


@lru_cache(maxsize=4096)
def parameters(a, b, iz, oz):
    """Find the largest usable shift preserving a/b exactly, or decline."""
    if not all(math.isfinite(x) and x > 0 for x in (a, b)):
        raise ValueError("scales must be finite and positive")
    src, dst = Fraction(a), Fraction(b)
    if not is_exact_normal(src) or not is_exact_normal(dst):
        raise ValueError("expected normal binary32 scales")
    ratio = src / dst
    if ratio.denominator & (ratio.denominator - 1):
        raise ValueError(f"non-dyadic scale ratio {ratio} has no exact TOSA profile")
    for shift in range(62, 1, -1):
        m = ratio * (1 << shift)
        if m.denominator == 1 and 0 < m.numerator < (1 << 31):
            break
    else:
        raise ValueError(f"ratio {ratio} exceeds the exact scale32 representation")
    for x in range(-128, 128):
        dq = (x - iz) * src
        if not is_exact_normal(dq) or not is_exact_normal(dq / dst):
            raise ValueError(f"binary32 intermediate at x={x} is inexact, subnormal or out of range")
    return m.numerator, shift, iz, oz


def mask_plan(profile):
    """Compile the reduced ratio to an input-bit test, see MaskPlan.fromRatio."""
    m, s, iz, _ = profile
    ratio = Fraction(m, 1 << s)
    a, d = ratio.numerator, ratio.denominator
    if d == 1 or d > 256:
        return {"width": 0, "mask": 0, "residue": 1}
    width = d.bit_length()
    mask = (1 << width) - 1
    residue = (iz + (d // 2) * (a % 4)) & mask
    return {"width": width, "mask": mask, "residue": residue}


@lru_cache(maxsize=4096)
def scan(profile):
    run = subprocess.run([BINARY, "scan", *map(str, profile)], capture_output=True,
                         text=True, timeout=20)
    if run.returncode:
        raise ValueError(run.stderr.strip() or f"qaudit failed with status {run.returncode}")
    return json.loads(run.stdout)


def read_constants(graph):
    """Read only static initializers and tensor-valued Constant nodes."""
    dynamic = {item.name for item in graph.input}
    constants = {t.name: t for t in graph.initializer if t.name not in dynamic}
    for node in graph.node:
        if node.domain == "" and node.op_type == "Constant":
            for attr in node.attribute:
                if attr.name == "value" and attr.type == onnx.AttributeProto.TENSOR:
                    constants[node.output[0]] = attr.t
    return constants


def read_operand(node, constants, shape):
    if len(node.input) != 3 or not all(node.input):
        raise ValueError("expected explicit input, scale and zero point")
    attrs = {a.name: helper.get_attribute_value(a) for a in node.attribute}
    if attrs.get("block_size", 0):
        raise ValueError("blocked quantization is outside this checker")
    dtype = TensorProto.FLOAT if node.op_type == "DequantizeLinear" else TensorProto.INT8
    if attrs.get("output_dtype", 0) not in (0, dtype):
        raise ValueError("expected FLOAT dequantization and INT8 quantization")
    if attrs.get("precision", 0) not in (0, TensorProto.FLOAT):
        raise ValueError("expected binary32 division")
    arrays = []
    for name in node.input[1:]:
        if name not in constants:
            raise ValueError(f"{name!r} is not a static constant")
        tensor = constants[name]
        if onnx.external_data_helper.uses_external_data(tensor):
            raise ValueError("external scale or zero-point data")
        arrays.append(numpy_helper.to_array(tensor))
    scale, zp = arrays
    if scale.dtype != np.float32 or zp.dtype != np.int8:
        raise ValueError("expected FLOAT scales and INT8 zero points")
    if scale.shape != zp.shape or scale.ndim > 1 or not scale.size:
        raise ValueError("expected matching scalar or vector parameters")
    if scale.ndim:
        rank = len(shape)
        if rank < 2 or attrs.get("axis", 1) not in (-1, rank - 1):
            raise ValueError("per-axis scales must use the last axis of a rank >= 2 tensor")
        if shape[-1] != scale.size:
            raise ValueError("expected a statically known final dimension equal to the scale length")
        if np.any(zp != zp[0]):
            raise ValueError("TOSA RESCALE needs a shared zero point across channels")
    return scale, int(zp.flat[0])


def edge_operands(dq, q, constants, tensors):
    """Common shape and operand checks before choosing a numerical model."""
    source = tensors.get(dq.input[0])
    if source is None or source.elem_type != TensorProto.INT8:
        raise ValueError("cannot establish INT8 input type")
    shape = [d.dim_value if d.HasField("dim_value") else None for d in source.shape.dim]
    a, iz = read_operand(dq, constants, shape)
    b, oz = read_operand(q, constants, shape)
    return shape if source.HasField("shape") else None, a, b, iz, oz


def inspect_edge(dq, q, constants, tensors):
    shape, a, b, iz, oz = edge_operands(dq, q, constants, tensors)
    aa, bb = np.broadcast_arrays(a, b)
    channels = []
    for i, (src, dst) in enumerate(zip(aa.flat, bb.flat, strict=True)):
        src, dst = float(src), float(dst)
        try:
            profile = parameters(src, dst, iz, oz)
            result = scan(profile)
        except ValueError as error:
            raise ValueError(f"channel {i}: {error}") from error
        channels.append({"channel": i, "input_scale": src, "output_scale": dst,
                         "repair": mask_plan(profile), **result})
    return {"input_shape": shape,
            "per_channel": bool(aa.ndim), "channels": channels,
            "equivalent": all(c["equivalent"] for c in channels)}


def direct_edges(model):
    """Validate a self-contained opset-23 model and find direct top-level pairs."""
    if [op.version for op in model.opset_import if not op.domain] != [23]:
        raise ValueError("expected default-domain ONNX opset 23")
    if any(onnx.external_data_helper.uses_external_data(t) for t in model.graph.initializer):
        raise ValueError("use a self-contained model, external initializers are out of scope")
    onnx.checker.check_model(model)
    graph = onnx.shape_inference.infer_shapes(model, check_type=True, strict_mode=True).graph
    tensors = {v.name: v.type.tensor_type for v in [*graph.input, *graph.output, *graph.value_info]
               if v.type.HasField("tensor_type")}
    for t in graph.initializer:
        tensors.setdefault(t.name, helper.make_tensor_type_proto(t.data_type, t.dims).tensor_type)
    constants = read_constants(graph)
    producers = {n.output[0]: n for n in graph.node
                 if not n.domain and n.op_type == "DequantizeLinear"}
    pairs = [(producers[q.input[0]], q) for q in graph.node
             if not q.domain and q.op_type == "QuantizeLinear" and q.input[0] in producers]
    if not pairs:
        raise ValueError("no direct top-level DequantizeLinear -> QuantizeLinear edge")
    return pairs, constants, tensors


def inspect_model(model):
    pairs, constants, tensors = direct_edges(model)
    edges = []
    for dq, q in pairs:
        edge = {"input": dq.input[0], "intermediate": q.input[0], "output": q.output[0]}
        try:
            edge.update(inspect_edge(dq, q, constants, tensors))
        except ValueError as error:
            edge["unsupported"] = str(error)
        edges.append(edge)
    status = "equivalent"
    if any(not e.get("equivalent") for e in edges):
        status = "mismatch"
    if any("unsupported" in e for e in edges):
        status = "unsupported"
    return {"scope": "direct top-level signed int8 DQ -> Q edges", "status": status, "edges": edges}


def lean_certificate(report):
    """Recheck extracted profiles with Lean, without embedding model-supplied names."""
    if report["status"] == "unsupported":
        raise ValueError("cannot emit a certificate for unsupported edges")
    lines = [
        "import Quantization", "", "open Quantization", "",
        "-- Arithmetic of extracted profiles only. Check graph extraction separately.",
    ]
    for edge_id, edge in enumerate(report["edges"]):
        for c in edge["channels"]:
            name = f"edge{edge_id}_channel{c['channel']}"
            m, s = c["multiplier"], c["shift"]
            iz, oz = c["input_zero_point"], c["output_zero_point"]
            ratio = Fraction(c["input_scale"]) / Fraction(c["output_scale"])
            a, b = ratio.numerator, ratio.denominator
            e = b.bit_length() - 1
            plan = c["repair"]
            width, mask, residue = plan["width"], plan["mask"], plan["residue"]
            lines.extend([
                "", f"def {name} : Params := ⟨{m}, {s}, {iz}, {oz}⟩",
                f"theorem {name}_legal : {name}.Legal :=",
                f"  ({name}.valid_iff).mp (by decide +kernel)",
                f"theorem {name}_ratio (x : Int) :",
                f"    {name}.onnx x = quantize (dequantize x {a} ({iz})) {b} ({oz}) := by",
                f"  exact {name}.onnx_of_ratio x {a} (b := {b}) (by decide) (by decide +kernel)",
                f"theorem {name}_mask : (2 : Nat) ^ {width} - 1 = {mask} := by decide",
                f"theorem {name}_graph (x : Int) (hx : Int8Value x) :",
                f"    ((MaskPlan.mk {width} {residue}).lower {name} x).toInt = {name}.onnx x := by",
                f"  have h : MaskPlan.mk {width} {residue} = MaskPlan.fromRatio {a} {e} ({iz}) := by",
                "    decide +kernel",
                "  rw [h]",
                f"  exact MaskPlan.lower_eq (a := {a}) (e := {e}) {name}_legal hx",
                "    (by decide +kernel) (by decide +kernel)",
            ])
            if c["equivalent"]:
                lines.extend([
                    f"theorem {name}_safe (x : Int) (hx : Int8Value x) :",
                    f"    {name}.onnx x = {name}.tosa x :=",
                    f"  (({name}.accept_iff).mp (by decide +kernel)).2 x hx",
                ])
            else:
                x = c["first_mismatch"]["x"]
                lines.extend([
                    f"theorem {name}_witness :",
                    f"    Int8Value ({x}) ∧ {name}.onnx ({x}) ≠ {name}.tosa ({x}) := by",
                    "  decide +kernel",
                    f"theorem {name}_fix (x : Int) : {name}.repaired x = {name}.onnx x :=",
                    f"  Params.repaired_eq {name}_legal x",
                ])
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--emit-lean", type=Path, metavar="FILE", help="write a new Lean proof file")
    args = parser.parse_args()
    try:
        model = onnx.load_model(args.model, load_external_data=False)
        report = inspect_model(model)
        if args.emit_lean and report["status"] != "unsupported":
            proof = lean_certificate(report)
            with args.emit_lean.open("x", encoding="utf-8") as out:
                out.write(proof)
    except Exception as error:
        print(json.dumps({"status": "unsupported", "error": str(error)}))
        return 2
    print(json.dumps(report, indent=2, allow_nan=False))
    return {"equivalent": 0, "mismatch": 1, "unsupported": 2}[report["status"]]


if __name__ == "__main__":
    sys.exit(main())
