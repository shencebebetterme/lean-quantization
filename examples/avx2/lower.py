"""Restricted ONNX rewrite for constant symmetric S8 projections, with explicit scope checks."""
from collections import defaultdict
from copy import deepcopy

import numpy as np
import onnx
from onnx import helper, numpy_helper as nh, TensorProto as T

DOMAIN = "org.leanfactory.pair"
CUSTOM = {"raw": "PairRaw", "split": "PairSplit", "sparse": "PairSparse", "dnnl": "PairDnnl"}
PREFIX = "__lean_pair_"


def validate(condition, why):
    if not condition:
        raise ValueError(why)


def projections(model, *, require_rank=True):
    """Collect every static weight MatMulInteger. Runtime × runtime nodes stay as they are."""
    validate(len(model.opset_import) == 1 and model.opset_import[0].domain == ""
             and model.opset_import[0].version >= 10, "requires standard ONNX opset >=10")
    g = model.graph
    validate(not model.functions and not model.training_info and not g.sparse_initializer,
             "no functions, training graphs or sparse initializers supported")
    validate(not any(attr.type in {attr.GRAPH, attr.GRAPHS} for node in g.node
                     for attr in node.attribute), "nested graphs are outside this pass")
    w = {t.name: nh.to_array(t) for t in g.initializer}
    validate(not w.keys() & {t.name for t in g.input}, "overrideable initializer")
    names = set(w) | {x.name for x in [*g.input, *g.output, *g.value_info]}
    names.update(x for n in g.node for x in (*n.input, *n.output, n.name))
    validate(not any(name.startswith(PREFIX) for name in names), "reserved identifier prefix")
    typed = onnx.shape_inference.infer_shapes(model).graph
    types = {t.name: t.type.tensor_type for t in (*typed.input, *typed.value_info)}
    groups = defaultdict(list)

    for index, node in enumerate(g.node):
        if node.op_type != "MatMulInteger" or node.input[1] not in w:
            continue
        validate(len(node.input) == 4, f"need explicit zero points at {index}")
        a, b, az, bz = node.input
        validate(a in types and types[a].elem_type == T.UINT8 and
                 (not require_rank or len(types[a].shape.dim) >= 2),
                 f"cannot establish U8 activation profile at {index}")
        validate(az in types and types[az].elem_type == T.UINT8 and
                 types[az].HasField("shape") and not types[az].shape.dim,
                 f"cannot establish scalar activation zero point at {index}")
        validate(w[b].dtype == np.int8 and w[b].ndim == 2, f"not a 2D constant S8 at {index}")
        k, n = w[b].shape
        validate(0 < k <= 16384 and k % 4 == 0 and n > 0 and n % 16 == 0, "unsupported tile")
        validate(bz in w and w[bz].dtype == np.int8 and w[bz].shape in ((), (1,), (n,))
                 and not np.any(w[bz]), f"expected all-zero S8 B zero point at {index}")
        groups[(a, az, k)].append(index)
    validate(groups, "no supported static projections")
    return w, dict(groups)


def residual(b):
    """One nonzero per unsafe pair, on the odd lane."""
    pairs = b[::2].astype(np.int16) + b[1::2]
    d = np.zeros(b.shape, dtype=np.int16)
    d[1::2] = pairs - np.clip(pairs, -128, 128)
    base = b - d
    for array in (d, base):
        validate(np.all((-128 <= array) & (array <= 127)), "invalid split")
    return base.astype(np.int8), d.astype(np.int8)


def rewrite(model, transform="none", engine="ort", orders=None, *, independent=False, share_orders=False):
    """Return a checked copy. orders maps the first node index of each group to its K indices."""
    validate(engine == "ort" or engine in CUSTOM, f"unknown engine {engine}")
    validate(transform in {"none", "recode", "halves", "residual"}, f"unknown pass {transform}")
    validate(transform != "recode" or engine == "ort", "recode requires native U8×U8")
    w, groups = projections(model)
    jobs = ([(group, [i]) for group, items in groups.items() for i in items]
            if independent else list(groups.items()))
    if transform == "halves":
        validate(model.opset_import[0].version >= 14, "halves requires ONNX opset >=14")
    out = deepcopy(model)
    g = out.graph
    if engine in CUSTOM:
        out.opset_import.append(helper.make_opsetid(DOMAIN, 1))
    before, changes = defaultdict(list), {}
    replaced = set()
    tables = {}

    def constant(suffix, val):
        key = PREFIX + suffix
        g.initializer.append(nh.from_array(np.asarray(val), key))
        return key

    def matmul(node):
        result = deepcopy(node)
        if engine in CUSTOM:
            result.op_type = CUSTOM[engine]
            result.domain = DOMAIN
        return result

    if orders is not None:
        validate(orders.keys() == {v[0] for _, v in jobs}, "missing or extra group")
    if transform == "halves":
        zero = constant("zero", np.uint8(0))
        bound = constant("bound", np.uint8(128))
    for (activation, az, k), indexes in jobs:
        first = indexes[0]
        label = f"group_{first}_"
        x = activation
        if orders is not None:
            order = np.asarray(orders[first])
            validate(order.dtype.kind in "iu" and np.array_equal(np.sort(order), np.arange(k)),
                     "invalid K permutation")
            table = order.astype(np.int64)
            table_key = table.tobytes() if share_orders else first
            if table_key not in tables:
                tables[table_key] = constant(label + "order", table)
            indices = tables[table_key]
            x = PREFIX + label + "x"
            before[first].append(helper.make_node("Gather", [activation, indices], [x], axis=-1))
        if transform == "halves":
            lo, hi = (PREFIX + label + key for key in ("lo", "hi"))
            before[first].append(helper.make_node("Clip", [x, zero, bound], [lo]))
            before[first].append(helper.make_node("Sub", [x, lo], [hi]))

        for i in indexes:
            node = matmul(g.node[i])
            _, b, _, bz = node.input
            weight = w[b] if orders is None else w[b][order]
            node.input[0] = x
            if orders is not None or transform in {"recode", "residual"}:
                replaced.add(b)
            if transform == "recode":
                node.input[1] = constant(f"u8_{i}", (weight.astype(np.int16)+128).astype(np.uint8))
                node.input[3] = constant(f"zp_{i}", np.full(w[bz].shape, 128, dtype=np.uint8))
                replaced.add(bz)
            elif orders is not None and transform != "residual":
                node.input[1] = constant(f"ordered_{i}", weight)
            if transform not in {"halves", "residual"}:
                changes[i] = [node]
                continue
            extra = deepcopy(node)
            name = node.output[0]
            node.output[0] = PREFIX + f"base_{i}"
            extra.output[0] = extra.name = PREFIX + f"delta_{i}"
            if transform == "halves":
                node.input[0], extra.input[0], extra.input[2] = lo, hi, zero
            else:
                base, delta = residual(weight)
                node.input[1] = constant(f"w_base_{i}", base)
                extra.input[1] = constant(f"w_delta_{i}", delta)
            changes[i] = [node, extra,
                          helper.make_node("Add", [node.output[0], extra.output[0]], [name])]

    nodes = []
    for index, original in enumerate(g.node):
        nodes.extend(before[index])
        nodes.extend(changes.get(index, [original]))
    del g.node[:]
    g.node.extend(nodes)
    used = {arg for node in g.node for arg in node.input} | {t.name for t in g.output}
    for i in reversed(range(len(g.initializer))):
        if g.initializer[i].name in replaced - used:
            del g.initializer[i]
    onnx.checker.check_model(out)
    return out
