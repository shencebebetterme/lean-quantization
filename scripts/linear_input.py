"""Extract the integer core only. No inference session or graph execution."""

from dataclasses import dataclass
from fractions import Fraction
import json
from pathlib import Path

import numpy as np


CODES = {"u8": (0, 255), "s8": (-128, 127)}
I32 = (-2**31, 2**31 - 1)
OPS = {("", "MatMulInteger"), ("", "QLinearMatMul"), ("com.microsoft", "QGemm")}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def bounds(values):
    return [int(values.min()), int(values.max())]


@dataclass
class Layer:
    index: int
    node: str
    output: str
    op: str
    activation: str
    weight: str
    k: int | None
    max_k: int
    n: int | None
    az_range: list[int]
    bz: np.ndarray | None
    bias: np.ndarray
    weights: np.ndarray | None
    details: dict
    output_scales: tuple[str, int, list[Fraction]] | None = None

    @property
    def bz_range(self):
        return list(CODES[self.weight]) if self.bz is None else bounds(self.bz)


def unique_keys(pairs):
    obj = {}
    for key, value in pairs:
        require(key not in obj, f"duplicate field {key!r}")
        obj[key] = value
    return obj


def integer(value, interval, name):
    require(type(value) is int and interval[0] <= value <= interval[1],
            f"{name} must be an integer in {interval}")
    return value


def scalar_or_columns(value, interval, n, name):
    values = value if isinstance(value, list) else [value]
    if isinstance(value, list):
        require(len(values) == n, f"{name} must be a scalar or have N elements")
    return np.array([integer(v, interval, name) for v in values], dtype=np.int64)


def raw_layer(data: bytes, directory: Path):
    spec = json.loads(data, object_pairs_hook=unique_keys)
    keys = {"k", "n", "activation", "weight", "weights", "az", "bz", "bias"}
    require(isinstance(spec, dict) and spec.keys() == keys,
            f"raw layer requires exactly these fields: {sorted(keys)}")
    k, n = (integer(spec[key], (1, I32[1]), key) for key in ("k", "n"))
    a, b = spec["activation"], spec["weight"]
    require(a in CODES and b in CODES, "expected u8 or s8")
    az = spec["az"]
    if az is not None:
        integer(az, CODES[a], "az")
    bz = scalar_or_columns(spec["bz"], CODES[b], n, "bz")
    bias = scalar_or_columns(spec["bias"], I32, n, "bias")
    path = (directory / spec["weights"]).resolve()
    require(path.is_relative_to(directory.resolve()), "weights must be local to the input directory")
    raw = path.read_bytes()
    require(len(raw) == k * n, "expected exactly K*N weight bytes")
    weights = np.frombuffer(raw, dtype=np.uint8 if b == "u8" else np.int8).reshape(k, n)
    return Layer(0, "", "", "raw", a, b, k, k, n,
                 list(CODES[a]) if az is None else [az, az], bz, bias, weights, {})


def check_self_contained(message):
    """Reject external tensors, including those nested inside Constant attributes."""
    import onnx
    if isinstance(message, onnx.TensorProto):
        require(not message.external_data and not onnx.external_data_helper.uses_external_data(message),
                "expected a self-contained ONNX model")
        return
    for desc, value in message.ListFields():
        if desc.type == desc.TYPE_MESSAGE:
            for child in value if desc.is_repeated else (value,):
                check_self_contained(child)


class Graph:
    def __init__(self, data):
        import onnx
        from inspect_onnx import read_constants

        model = onnx.load_model_from_string(data, format="protobuf")
        check_self_contained(model)
        onnx.checker.check_model(model)
        self.versions = unique_keys((o.domain, o.version) for o in model.opset_import)
        require(10 <= self.versions.get("", 0) <= onnx.defs.onnx_opset_version(),
                "expected supported ONNX opset >= 10")
        require(not any((f.domain, f.name) in OPS for f in model.functions),
                "operator shadowed by a local function")
        graph = onnx.shape_inference.infer_shapes(model, check_type=True, strict_mode=True).graph
        self.model = model
        self.nodes = graph.node
        self.constants = read_constants(graph)
        self.types = {v.name: v.type.tensor_type for v in
                      [*graph.input, *graph.value_info, *graph.output] if v.type.HasField("tensor_type")}
        for tensor in graph.initializer:
            self.types.setdefault(tensor.name, onnx.helper.make_tensor_type_proto(
                tensor.data_type, tensor.dims).tensor_type)

    def tensor(self, name):
        t = self.types.get(name)
        require(t is not None and t.HasField("shape"), f"unknown type or rank of {name!r}")
        return t.elem_type, tuple(d.dim_value if d.HasField("dim_value") else None for d in t.shape.dim)

    def constant(self, name):
        import onnx
        t = self.constants.get(name)
        require(t is not None, f"expected a constant tensor for {name!r}")
        a = onnx.numpy_helper.to_array(t)
        require(a.size > 0, f"empty constant {name!r}")
        return a

    def zero_point(self, name, dtype, dimension, role):
        if not name:
            return np.array([0], dtype=np.int64)
        elem, shape = self.tensor(name)
        require(elem == dtype, f"{role} zero point type differs from operand")
        vector = dimension is not None and shape == (dimension,)
        require(shape in ((), (1,)) or vector, f"unsupported {role} zero point shape {shape}")
        if name not in self.constants:
            return None  # arbitrary values of this byte type, including overridable initializers
        return self.constant(name).astype(np.int64).ravel()

    def scale(self, name, zero_point, is_gemm, n=None):
        import onnx
        scale = self.constant(name)
        require(self.tensor(name)[0] == onnx.TensorProto.FLOAT and
                np.all(np.isfinite(scale) & (scale > 0)), "expected positive finite FLOAT scales")
        require(scale.shape in ((), (1,)) or (n is not None and scale.shape == (n,)),
                f"unsupported scale shape for {name!r}")
        if not is_gemm:
            require(scale.shape == self.tensor(zero_point)[1], "scale and zero point shape mismatch")
        return scale.ravel()

    def layer(self, index, max_k, integer_output=False):
        import onnx
        from onnx import TensorProto as T

        node = self.nodes[index]
        gemm = node.op_type == "QGemm"
        integer_dot = node.op_type == "MatMulInteger"
        require(not node.overload and len(node.output) == 1, "unexpected overload or output count")
        attrs = {a.name: onnx.helper.get_attribute_value(a) for a in node.attribute}
        if gemm:
            require(self.versions.get("com.microsoft") == 1, "expected com.microsoft QGemm-1")
            require(attrs.keys() <= {"alpha", "transA", "transB"} and
                    type(attrs.get("alpha", 1.0)) is float and attrs.get("alpha", 1.0) == 1.0 and
                    all(type(attrs.get(key, 0)) is int and attrs.get(key, 0) in (0, 1)
                        for key in ("transA", "transB")), "expected QGemm alpha=1 and Boolean transposes")
            require(6 <= len(node.input) <= 9, "unexpected QGemm input count")
        else:
            require(not attrs, "unexpected attributes")
        args = [*node.input, *([""] * (9 - len(node.input)))]
        if integer_dot:
            a, b, az, bz = args[:4]
        else:
            a, sa, az, b, sb, bz = args[:6]
            require(all(args[:6]), "expected explicit scales and zero points")
        at, ash = self.tensor(a)
        bt, bsh = self.tensor(b)
        codes = {T.INT8: "s8", T.UINT8: "u8"}
        require(at in codes and bt in codes, "expected signed or unsigned byte operands")
        require(len(ash) >= 2 and len(bsh) >= 2, "operands need a matrix axis pair")
        if gemm:
            require(len(ash) == len(bsh) == 2, "QGemm requires rank-two operands")
        if attrs.get("transA"):
            ash = ash[::-1]
        if attrs.get("transB"):
            bsh = bsh[::-1]
        ka, kb, n = ash[-1], bsh[-2], bsh[-1]
        require(ka is None or kb is None or ka == kb, "contradictory K dimensions")
        k = kb if kb is not None else ka
        require(k is not None or max_k is not None, "unknown reduction axis requires --max-k")
        cap = k if k is not None else max_k
        require(cap > 0 and (n is None or n > 0), "K and N must be positive")
        av = self.zero_point(az, at, ash[-2] if len(ash) == 2 and not gemm else None, "A")
        bv = self.zero_point(bz, bt, n if len(bsh) == 2 else None, "B")
        az_range = list(CODES[codes[at]]) if av is None else bounds(av)
        bias = np.array([0], dtype=np.int64)
        weights = None
        if b in self.constants:
            require(len(bsh) == 2, "expected a K×N constant B after transpose")
            weights = self.constant(b)
            if attrs.get("transB"):
                weights = weights.T
            require(weights.shape == (k, n), "constant B shape mismatch")
        info = {"a": a, "b": b, "az": az or None, "bz": bz or None,
                "transA": bool(attrs.get("transA")), "transB": bool(attrs.get("transB"))}
        output_scales = None
        if not integer_dot:
            xs = self.scale(sa, az, gemm, ash[-2] if not gemm and len(ash) == 2 else None)
            ws = self.scale(sb, bz, gemm, n if len(bsh) == 2 else None)
            if gemm and args[6]:
                c = self.constant(args[6])
                require(c.dtype == np.int32 and c.shape in ((), (1,), (1, 1), (n,), (1, n)),
                        "expected a scalar or per-output INT32 bias")
                info["bias"] = args[6]
                bias = c.astype(np.int64).ravel()
            sy, zy = args[7:9] if gemm else args[6:8]
            if sy or zy or not gemm:
                require(sy and zy, "expected both output scale and output zero point")
                ys = self.scale(sy, zy, gemm)
                yt, ysh = self.tensor(zy)
                require(yt in codes and ysh in ((), (1,)), "expected a scalar byte output zero point")
                if integer_output:
                    require(k is not None and n is not None and xs.size == 1,
                            "integer output requires static K and N and scalar A scale")
                    ratio = Fraction(float(xs[0])) / Fraction(float(ys[0]))
                    ratios = [ratio * Fraction(float(value)) for value in ws]
                    output_scales = codes[yt], int(self.constant(zy).item()), ratios
            else:
                require(not integer_output, "QGemm has no quantized output")
                yt = T.FLOAT
            output = self.types.get(node.output[0])
            if output is not None:
                require(output.elem_type == yt, "unexpected output type")
                if gemm and output.HasField("shape"):
                    shape = self.tensor(node.output[0])[1]
                    require(len(shape) == 2 and all(x is None or y is None or x == y
                            for x, y in zip(shape, (ash[0], n))), "unexpected QGemm output shape")
        return Layer(index, node.name, node.output[0], node.op_type, codes[at], codes[bt],
                     k, cap, n, az_range, bv, bias, weights, info, output_scales)

    def select(self, node=None, output=None, all=False, max_k=None, integer_output=False):
        require(type(all) is bool and sum([all, node is not None, output is not None]) == 1,
                "expected exactly one selector")
        require((node is None or (isinstance(node, str) and node)) and
                (output is None or (isinstance(output, str) and output)), "expected nonempty names")
        indices = [i for i, op in enumerate(self.nodes) if (op.domain, op.op_type) in OPS
                   and (node is None or op.name == node) and (output is None or output in op.output)]
        require(indices and (all or len(indices) == 1), "select one matching node/output or use --all")
        for i in indices:
            try:
                yield self.layer(i, max_k, integer_output)
            except ValueError as exc:
                raise ValueError(f"node {i} ({self.nodes[i].name}): {exc}") from exc
