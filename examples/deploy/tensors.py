"""Read a narrow decoder profile without materializing external weights in protobuf."""
from collections import Counter, defaultdict
from math import prod
from pathlib import Path
import re
import sys

import numpy as np
import onnx
from onnx import TensorProto as T, numpy_helper as nh

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"avx2"))
from lower import DOMAIN, PREFIX, validate
from assets import digest as file_hash

EXTENSIONS = {"RotaryEmbedding", "SkipSimplifiedLayerNormalization", "GroupQueryAttention"}


def external(t, parent):
    """Require a plain, local, explicitly sized byte range."""
    fields = {v.key: v.value for v in t.external_data}
    validate(len(fields) == len(t.external_data) and set(fields) == {"location", "offset", "length"},
             "require exactly location, offset and length")
    name = fields["location"]
    validate(re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9._-]*", name), "invalid local data filename")
    path = parent/name
    validate(path.is_file() and not path.is_symlink(), "expected a regular local file")
    validate(all(re.fullmatch("[0-9]{1,20}", fields[k]) for k in ("length", "offset")),
             "expected unsigned decimal length and offset")
    start, n = int(fields["offset"]), int(fields["length"])
    validate(t.data_type in {T.FLOAT, T.FLOAT16, T.INT8, T.UINT8, T.INT64, T.INT32}
             and all(d > 0 for d in t.dims), "unsupported external tensor type or size")

    dtype = np.dtype(onnx.helper.tensor_dtype_to_np_dtype(t.data_type))
    validate(n == prod(t.dims)*dtype.itemsize and start+n <= path.stat().st_size,
             f"invalid byte span for {t.name}")
    validate(not any(field.name.endswith("_data") and field.name != "external_data"
                     for field, _ in t.ListFields()), "conflicting inline data")
    return path, start, n


def inspect(path, *, extensions=False, candidate=False):
    validate(path.is_file() and not path.is_symlink(), "expected a regular ONNX file")
    model = onnx.load(path, load_external_data=False)
    opsets = {x.domain: x.version for x in model.opset_import}
    domains = {""}
    if extensions:
        domains.add("com.microsoft")
    if candidate:
        domains.add(DOMAIN)
    validate(len(opsets) == len(model.opset_import) and set(opsets) <= domains
             and opsets.get("", 0) >= 13, "unsupported opset imports")
    g = model.graph
    validate(not model.functions and not model.training_info and not g.sparse_initializer,
             "unsupported functions, training graph or sparse initializers")
    for n in g.node:
        validate(n.domain in domains, f"unknown domain {n.domain}")
        if n.domain == "com.microsoft":
            validate(n.op_type in EXTENSIONS, f"unknown extension {n.op_type}")
        for a in n.attribute:
            validate(a.type not in (a.GRAPH, a.GRAPHS, a.SPARSE_TENSOR, a.SPARSE_TENSORS),
                     "subgraph or sparse attribute")
            validate(all(t.data_location == T.DEFAULT and not t.external_data
                         for t in [a.t, *a.tensors]), "external data in attribute")
    by_name = {t.name: t for t in g.initializer}
    produced = [v for n in g.node for v in n.output if v]
    validate(len(produced) == len(set(produced)) and
             not set(produced) & (set(by_name) | {x.name for x in g.input}),
             "duplicate output name")
    validate(len(by_name) == len(g.initializer) and
             not set(by_name) & {x.name for x in [*g.input, *g.output]}, "aliased initializer")
    ranges, spans = defaultdict(list), {}

    for name, t in by_name.items():
        if t.data_location == T.EXTERNAL:
            data, pos, size = external(t, path.parent)
            validate(not path.samefile(data) and data.name not in
                     {"model.onnx", "plan.json", "report.json"},
                     "data file collides with graph or report")
            ranges[data].append((pos, pos+size))
            spans[name] = data, pos, size
        else:
            validate(not t.external_data, "conflicting inline tensor")
    for data, intervals in ranges.items():
        intervals.sort()
        validate(all(b <= c for (_, b), (c, _) in zip(intervals, intervals[1:])),
                 f"overlapping external tensors in {data.name}")
    if not extensions:
        onnx.checker.check_model(str(path))
    return model, spans


def values(g, spans):
    result = {}
    used = {v for n in g.node if n.op_type == "MatMulInteger" or n.domain == DOMAIN
            for v in n.input[1::2]}
    for t in g.initializer:
        if t.name not in used:
            continue
        if t.name in spans:
            data, pos, _ = spans[t.name]
            validate(t.data_type in (T.INT8, T.UINT8), "requires 8-bit weight tensors")
            result[t.name] = np.memmap(data, dtype=onnx.helper.tensor_dtype_to_np_dtype(t.data_type),
                                       mode="r", offset=pos, shape=tuple(t.dims))
        else:
            result[t.name] = nh.to_array(t)
    return result


def profile(model, spans):
    """Recognize just the DQL outputs used by static symmetric MatMulInteger sites."""
    g = model.graph
    weights = values(g, spans)
    produced = {x: n for n in g.node for x in n.output if x}
    count = Counter(x for node in g.node for x in node.input)
    names = set(produced) | set(count) | {t.name for t in [*g.initializer, *g.input, *g.value_info]}
    validate(not any(key.startswith(PREFIX) for key in names), "reserved name collision")
    groups = defaultdict(list)

    for i, node in enumerate(g.node):
        if node.op_type != "MatMulInteger":
            continue
        validate(2 <= len(node.input) <= 4, "invalid MatMulInteger input count")
        if node.input[1] not in weights:
            continue
        validate(not node.domain and len(node.input) == 4 and not node.attribute,
                 "requires standard MatMulInteger with explicit zero points")
        a, b, az, bz = node.input
        dql = produced.get(a)
        validate(dql is not None and not dql.domain and dql.op_type == "DynamicQuantizeLinear"
                 and len(dql.output) == 3 and dql.output[0] == a and dql.output[2] == az,
                 "require the activation and zero point of one DynamicQuantizeLinear")
        validate(count[b] == count[bz] == 1 and len(node.output) == 1 and node.output[0],
                 "shared tensor or invalid projection output")
        w = weights[b]
        validate(w.dtype == np.int8 and w.ndim == 2, "require signed 2D weight")
        k, n = w.shape
        validate(0 < k <= 16384 and k%4 == 0 and n > 0 and n%16 == 0, "unsupported tile")
        validate(bz in weights and weights[bz].dtype == np.int8 and
                 weights[bz].shape in {(), (1,), (n,)} and not np.any(weights[bz]),
                 "requires a constant symmetric S8 zero point")
        groups[(a, k)].append(i)
    validate(groups, "no supported projections")
    return weights, dict(groups)
