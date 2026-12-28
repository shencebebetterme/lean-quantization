"""Export pair-safe signed ONNX graphs with optional partial residuals.

This pass is specific to the prepared DistilBERT graph. Every residual
matmul uses standard batched MatMulInteger with a scalar S8 zero point.
"""
from collections import Counter
from hashlib import sha256

import numpy as np
import onnx
from onnx import helper as h, numpy_helper as nh

from sst2 import BATCH, LENGTH, validate
from lower import residual

EXACT = ("compact", "wide", "dense")
POLICIES = ("clip", "large64", "large32", "ff1", *EXACT)
PREFIX = "__sst2_side_"


def hazard(row_pairs):
    validate(row_pairs.shape[-2] % 2 == 0, "expected an even number of rows")
    total = row_pairs[..., ::2, :].astype(np.int16) + row_pairs[..., 1::2, :]
    return np.abs(total) > 128


def retain(delta, policy, name):
    """Select side terms after removing *all* possible saturation from the base."""
    if policy == "clip" or (policy == "ff1" and "/ffn/lin1/" not in name):
        return np.zeros_like(delta)
    if policy in ("large64", "large32"):
        threshold = int(policy.removeprefix("large"))
        return np.where(np.abs(delta.astype("i2")) >= threshold, delta, np.int8(0))
    validate(policy in (*EXACT, "ff1"), "unknown policy")
    return delta


def pack(side, width):
    """Each output tile gathers just those K rows with a retained correction."""
    k, n = side.shape
    c = min(n, width)
    validate(c > 0 and n % c == 0 and not np.any(side[::2]), "bad side profile")
    parts = side.reshape(k, n//c, c).transpose(1, 0, 2)
    indices, unsafe = [], 0
    for part in parts:
        rows = np.flatnonzero(part.any(1)).tolist()
        if len(rows) % 2:
            rows.append(0)
        # Compaction can create new saturating pairs. Separate each such pair
        # into two pairs with a zero partner. Row 0 always has a zero side weight.
        bad = np.flatnonzero(hazard(part[rows]).any(1))
        unsafe += len(bad)
        for i in bad:
            j = 2*i
            rows.extend([rows[j+1], 0])
            rows[j+1] = 0
        indices.append(rows)
    depth = (max(map(len, indices)) + 3) // 4 * 4
    idx = np.array([row + [0]*(depth-len(row)) for row in indices], dtype="<i4")
    data = parts[np.arange(len(indices))[:, None], idx]
    return idx, data, unsafe


def unpack(k, n, idx, data):
    """Independent reconstruction from the actual Gather matrix and batched B."""
    validate(data.ndim == 3 and data.dtype == np.int8 and idx.dtype == np.dtype("<i4"),
             "wrong side types")
    groups, depth, c = data.shape
    validate(groups*c == n and 0 < depth <= 16384 and depth % 4 == 0 and
             idx.shape == (groups, depth) and np.all((0 <= idx) & (idx < k)),
             "invalid side dimensions or index")
    validate(not np.any(hazard(data)), "compaction created unsafe adjacency")
    result = np.zeros((k, n), "i1")
    for j, (rows, values) in enumerate(zip(idx, data, strict=True)):
        live = rows != 0
        validate(not np.any(values[~live]) and np.unique(rows[live]).size == live.sum(),
                 "nonzero padding or duplicated row")
        result[rows[live], j*c:(j+1)*c] = values[live]
    return result


def attach(graph, nodes, node, i, k, indices, data):
    x, _, z, _ = node.input
    original = node.output[0]

    def key(tag):
        return f"{PREFIX}{i}_{tag}"

    def constant(tag, value):
        graph.initializer.append(nh.from_array(np.asarray(value), key(tag)))
        return key(tag)

    def apply(kind, args, tag, **attrs):
        nodes.append(h.make_node(kind, args, [key(tag)], **attrs))
        return key(tag)

    # Flatten M (including any batch dimensions), form T batches of [M,R]×[R,C]
    # and restore the exact shape of the original MatMulInteger output.
    node.output[0] = key("base")
    flat = apply("Reshape", [x, constant("flat", np.array([-1, k], "<i8"))], "flatX")
    gathered = apply("Gather", [flat, constant("idx", indices)], "gather", axis=1)
    transposed = apply("Transpose", [gathered], "transpose", perm=[1, 0, 2])
    corrected = apply("MatMulInteger", [transposed, constant("d", data), z,
                                       constant("zb", np.int8(0))], "side")
    restored = apply("Transpose", [corrected], "restore", perm=[1, 0, 2])
    shape = apply("Shape", [node.output[0]], "shape")
    out = apply("Reshape", [restored, shape], "original")
    nodes.append(h.make_node("Add", [node.output[0], out], [original]))


def export(source, policy):
    validate(policy in POLICIES, "unknown policy")
    m = onnx.load(source)
    g = m.graph
    validate([(s.domain, s.version) for s in m.opset_import] == [("", 11)] and
             not m.functions and not m.training_info and not g.sparse_initializer and
             all(not node.domain and all(a.type not in (a.GRAPH, a.GRAPHS)
                 for a in node.attribute) for node in g.node), "expected flat ONNX opset 11")
    tensors = {t.name: t for t in g.initializer}
    uses = Counter(x for node in g.node for x in node.input)
    validate(not (set(tensors) & {x.name for x in (*g.input, *g.output)}) and
             not any(x.startswith(PREFIX) for x in tensors), "unexpected initializer")
    nodes, layers = [], []
    stats = Counter()
    width = 128 if policy == "wide" else 16
    for i, node in enumerate(g.node):
        nodes.append(node)
        if node.op_type != "MatMulInteger":
            continue
        _, w, _, zero = node.input
        source_bytes = nh.to_array(tensors[w])
        zeros = nh.to_array(tensors[zero])
        k, n = source_bytes.shape
        validate(source_bytes.dtype == zeros.dtype == np.int8 and not np.any(zeros) and
                 zeros.shape == (n,) and uses[w] == 1 and 0 < k <= 3072 and k % 4 == 0,
                 "expected a private signed weight and symmetric per-channel zero points")
        base, delta = residual(source_bytes)
        kept = retain(delta, policy, node.name)
        validate(not np.any(hazard(base)) and np.array_equal(base.astype("i2") + delta, source_bytes),
                 "invalid weight decomposition")
        tensors[w].CopyFrom(nh.from_array(base, w))
        unsafe = extra = gather = 0
        if policy == "dense":
            validate(not np.any(hazard(kept)), "unsafe uncompressed side")
            name = f"{PREFIX}{i}_"
            g.initializer.append(nh.from_array(kept, name + "weights"))
            original = node.output[0]
            node.output[0] = name + "base"
            nodes.extend([
                h.make_node("MatMulInteger", [node.input[0], name + "weights", node.input[2], zero],
                            [name + "side"]),
                h.make_node("Add", [node.output[0], name + "side"], [original]),
            ])
            extra = kept.size
        elif np.any(kept):
            idx, data, unsafe = pack(kept, width)
            validate(np.array_equal(unpack(k, n, idx, data), kept), "side weights changed")
            attach(g, nodes, node, i, k, idx, data)
            extra, gather = data.size, idx.size
        dropped = delta.astype("i4") - kept
        worst = int(np.max(np.abs(dropped).sum(0)))
        # The trained head sees B rows. Every encoder projection sees B * L.
        rows = BATCH * (LENGTH if "/transformer/layer." in node.name else 1)
        stats.update(side_matrices=int(extra > 0), side_weights=extra, gather_indices=gather,
                     repaired_adjacencies=unsafe, side_macs=extra*rows, base_macs=k*n*rows,
                     kept=int(np.count_nonzero(kept)), dropped=int(np.count_nonzero(dropped)),
                     dropped_l1=int(np.abs(dropped).sum()))
        layers.append(dict(index=i, side_weights=extra, repaired_adjacencies=unsafe,
                           max_column_dropped_l1=worst))
    validate(len(layers) == 38 and stats["kept"] + stats["dropped"] == 246852 and
             (stats["dropped"] == 0) == (policy in EXACT), "unexpected site or repair count")
    del g.node[:]
    g.node.extend(nodes)
    onnx.checker.check_model(m, full_check=True)
    body = m.SerializeToString(deterministic=True)
    report = dict(stats, sha256=sha256(body).hexdigest(), bytes=len(body), layers=layers,
                  max_abs_error_bound=255*max(t["max_column_dropped_l1"] for t in layers))
    return body, report
