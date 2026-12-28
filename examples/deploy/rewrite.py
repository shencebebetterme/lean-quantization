"""Deterministic decoder-only graph edits, preserving external tensor ranges."""
from collections import Counter
from copy import deepcopy
import shutil

import numpy as np
import onnx
from onnx import helper, numpy_helper as nh, TensorProto as T

from tensors import DOMAIN, PREFIX, file_hash, validate

KERNEL = {"raw": "PairRaw", "sparse": "PairSparse", "onednn": "PairDnnl"}
ROUTES = ("ort", *KERNEL)


def hashes(path, spans):
    files = [path, *sorted({f for f, _, _ in spans.values()})]
    return {f.name: {"sha256": file_hash(f), "bytes": f.stat().st_size} for f in files}


def summaries(source, groups, weights):
    """Count risky adjacent pairs and high-magnitude coefficients with bounded temporary space."""
    by_width = {}
    for (_, k), indices in groups.items():
        info = by_width.setdefault(k, dict(sites=0, affected=0, bytes=0, groups=0,
                                           high_magnitude=0, unsafe=0, columns=0))
        info["groups"] += 1
        for i in indices:
            b = weights[source.graph.node[i].input[1]]
            defect = 0
            for start in range(0, k, 256):
                part = b[start:start+256].astype("i2")
                defect += int(np.count_nonzero(abs(part[::2] + part[1::2]) > 128))
                info["high_magnitude"] += int(np.count_nonzero(abs(part) > 64))
            info["sites"] += 1
            info["affected"] += int(defect > 0)
            info["columns"] += b.shape[1]
            info["bytes"] += b.size
            info["unsafe"] += defect
    return by_width


def edit(model, spans, groups, weights, directory, *, method, route="ort", orders=None):
    """Each group uses its supplied order, an unsigned recode, or an explicit control."""
    validate(route in ROUTES, "unknown CPU kernel")
    validate(method in {"direct", "order", "recode", "hybrid"}, "unsupported transformation")
    orders = {} if orders is None else orders
    original = {group[0] for group in groups.values()}
    validate(set(orders) <= original, "plan names a non-group node")
    if method in {"direct", "recode"}:
        validate(not orders, "unexpected orders")
    if method == "order":
        validate(set(orders) == original, "missing activation groups")
    if method == "recode":
        validate(route == "ort", "the recode path requires U8xU8")
    for data in sorted({f for f, _, _ in spans.values()}):
        shutil.copyfile(data, directory/data.name)
    target = deepcopy(model)
    g = target.graph
    metadata = {v.name: v for v in g.value_info}
    initializers = {t.name: t for t in g.initializer}
    before, tables = {}, {}
    actions = Counter()
    plugin = False

    def store(name, value):
        old = initializers[name]
        validate(tuple(old.dims) == value.shape and value.itemsize == 1, "changed tensor layout")
        old.data_type = T.UINT8 if value.dtype == np.uint8 else T.INT8
        if name in metadata:
            metadata[name].type.tensor_type.elem_type = old.data_type
        if name in spans:
            data, pos, size = spans[name]
            validate(value.nbytes == size, "wrong extent")
            with (directory/data.name).open("r+b") as dest:
                dest.seek(pos)
                validate(dest.write(memoryview(np.ascontiguousarray(value))) == size,
                         "short write")
        else:
            old.CopyFrom(nh.from_array(value, name))

    for (a, k), indices in groups.items():
        anchor = indices[0]
        order = orders.get(anchor)
        recode = order is None and method in {"recode", "hybrid"}
        activation = a
        if order is not None:
            order = np.asarray(order)
            validate(order.dtype.kind in "iu" and np.array_equal(np.sort(order), np.arange(k)),
                     f"invalid K={k} permutation")
            order = order.astype("<i8")
            if not np.array_equal(order, np.arange(k)):
                payload = order.tobytes()
                if payload not in tables:
                    name = f"{PREFIX}table_{anchor}"
                    g.initializer.append(nh.from_array(order, name))
                    tables[payload] = name
                activation = f"{PREFIX}activation_{anchor}"
                before[anchor] = helper.make_node("Gather", [a, tables[payload]],
                                                  [activation], axis=-1)
        for i in indices:
            node = g.node[i]
            node.input[0] = activation
            b, bz = node.input[1], node.input[3]
            if recode:
                store(b, weights[b].view("u1") ^ np.uint8(128))
                store(bz, np.full(weights[bz].shape, 128, dtype="u1"))
                actions["recoded"] += 1
            else:
                if order is not None:
                    store(b, weights[b][order])
                if route in KERNEL:
                    node.op_type, node.domain = KERNEL[route], DOMAIN
                    plugin = True
                actions["ordered" if order is not None else "direct"] += 1
    if plugin:
        target.opset_import.append(helper.make_opsetid(DOMAIN, 1))
    for index in sorted(before, reverse=True):
        g.node.insert(index, before[index])
    name = directory/"model.onnx"
    name.write_bytes(target.SerializeToString(deterministic=True))
    return dict(tables=len(tables), gathers=len(before), sites=dict(actions), plugin=plugin)


def read_orders(plan, groups):
    """Accept a short groups/indices/order plan or the assignment solver's JSON."""
    result = {}
    for entry in plan["groups"]:
        for i in entry["indices"]:
            validate(type(i) is int and i not in result, "duplicate or invalid site")
            result[i] = entry["order"]
    selected = {}
    remaining = set(result)
    for ids in groups.values():
        if remaining.intersection(ids):
            validate(all(i in result and result[i] == result[ids[0]] for i in ids),
                     "a shared activation must use one common order")
            selected[ids[0]] = result[ids[0]]
            remaining.difference_update(ids)
    validate(not remaining, "unknown projection")
    return selected
