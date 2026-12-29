"""Schema and canonical ONNX text for the per-axis QDQ transpose experiment."""

import json
import math
from pathlib import Path
import re

from measured_record import RUNNERS, fields, integer, require, unique

ROOT = Path(__file__).resolve().parents[1]
FORMAT = "onnx-qdq-axis-v1"
SIDES = ("source", "target")
RUNS = ("calibration", "probe")
LIMIT = 65536


def reject_number(_):
    raise ValueError("only integers are allowed")


def load(path):
    with path.open("rb") as stream:
        raw = stream.read(LIMIT + 1)
    require(len(raw) <= LIMIT, "file exceeds 64 KiB")
    data = json.loads(raw.decode("utf-8"), object_pairs_hook=unique,
                      parse_float=reject_number, parse_constant=reject_number)
    return raw, data


def vector(values, size, lo, hi):
    require(type(values) is list and len(values) == size, f"expected {size} integers")
    for value in values:
        integer(value, lo, hi)


def axis(q, rank):
    return 1 if q["axis"] is None else integer(q["axis"], -rank, rank - 1) % rank


def output_shape(plan):
    return [plan["shape"][d] for d in plan["perm"]]


def validate_plan(plan):
    fields(plan, ("shape", "perm", *SIDES))
    shape = plan["shape"]
    require(type(shape) is list and 2 <= len(shape) <= 6, "rank outside 2..6")
    rank = len(shape)
    vector(shape, rank, 1, 64)
    size = math.prod(shape)
    require(size <= 64, "tensor has more than 64 elements")
    vector(plan["perm"], rank, 0, rank - 1)
    require(sorted(plan["perm"]) == list(range(rank)), "invalid permutation")
    for side, dims in zip(SIDES, (shape, output_shape(plan)), strict=True):
        q = plan[side]
        fields(q, ("axis", "steps", "zeros"))
        n = dims[axis(q, rank)]
        require(n >= 2, "per-axis quantization needs at least two channels in this profile")
        vector(q["steps"], n, 1, 256)
        require(all(s & (s - 1) == 0 for s in q["steps"]), "scales must be powers of two")
        vector(q["zeros"], n, -128, 127)
    return size


def graph(plan, side):
    """The exact text parsed by ONNX. Use only validated integers and fixed templates."""
    q = plan[side]
    shape = plan["shape"]
    out = output_shape(plan)
    steps = ", ".join(str(s / 16) for s in q["steps"])  # exact short dyadics
    zeros = ", ".join(map(str, q["zeros"]))
    attr = "" if q["axis"] is None else f'<axis = {q["axis"]}>'
    transpose = f'Transpose<perm = {plan["perm"]}>'
    n = len(q["steps"])
    header = f"""<ir_version: 10, opset_import: ["" : 23]>
{side}(float{shape} X) => (int8{out} Q, float{out} Y)
< float[{n}] Scale = {{{steps}}}, int8[{n}] Zero = {{{zeros}}} >
"""
    if side == "source":
        return header + f"""{{
  B = QuantizeLinear{attr}(X, Scale, Zero)
  A = DequantizeLinear{attr}(B, Scale, Zero)
  Q = {transpose}(B)
  Y = {transpose}(A)
}}
"""
    return header + f"""{{
  T = {transpose}(X)
  Q = QuantizeLinear{attr}(T, Scale, Zero)
  Y = DequantizeLinear{attr}(Q, Scale, Zero)
}}
"""


def validate(data):
    fields(data, ("format", "versions", "plan", "graphs", *RUNS))
    require(data["format"] == FORMAT, "unsupported format")
    fields(data["versions"], ("onnx", "onnxruntime", "numpy"))
    require(all(type(v) is str and re.fullmatch(r"[0-9][0-9a-zA-Z.+_-]{0,47}", v)
                for v in data["versions"].values()), "invalid version")
    size = validate_plan(data["plan"])
    fields(data["graphs"], SIDES)
    for side in SIDES:
        require(data["graphs"][side] == graph(data["plan"], side),
                f"{side} graph does not match plan")
    for name in RUNS:
        run = data[name]
        fields(run, ("input", *SIDES))
        vector(run["input"], size, -32768, 32767)
        for side in SIDES:
            fields(run[side], RUNNERS)
            for runtime in RUNNERS:
                frame = run[side][runtime]
                fields(frame, ("q", "dq"))
                vector(frame["q"], size, -128, 127)
                vector(frame["dq"], size, -65280, 65280)
