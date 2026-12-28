#!/usr/bin/env python3
"""Check a pair of production ONNX files directly, without a proposed permutation plan."""
import argparse
from collections import Counter, defaultdict
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from onnx import TensorProto as T, numpy_helper as nh, AttributeProto

from check import Decoder, load_ort
from rewrite import hashes
from tensors import PREFIX, file_hash, inspect, validate, values
from assets import ROOT, write_json

BINARY = ROOT/".lake/build/bin/qserve"


def wire(message):
    return message.SerializeToString(deterministic=True)


def metadata(model, changed):
    """All model properties, graph signatures and type metadata except allowed S8→U8 edits."""
    other = deepcopy(model)
    g = other.graph
    g.ClearField("node")
    g.ClearField("initializer")
    for info in g.value_info:
        if info.name in changed:
            typ = info.type.tensor_type
            validate(typ.elem_type == T.UINT8, "unexpected metadata for recoded tensor")
            typ.elem_type = T.INT8
    return wire(other)


def same_ranges(left, right, operands):
    """After binding every operand to its file span, compare all other bytes verbatim."""
    holes = defaultdict(list)
    validate(set(left) == set(right), "changed external tensor names")
    for name, (a, pos, size) in left.items():
        b, off, length = right[name]
        validate((a.name, pos, size) == (b.name, off, length), "changed external layout")
        if name in operands:
            holes[a,b].append((pos, pos+size))
        else:
            holes[a,b]
    for (a, b), spans in holes.items():
        end = a.stat().st_size
        validate(b.stat().st_size == end, "changed external length")
        with a.open("rb") as f, b.open("rb") as g:
            cursor = 0
            for stop, limit in sorted(spans)+[(end,end)]:
                f.seek(cursor)
                g.seek(cursor)
                while cursor < stop:
                    take = min(2**22, stop-cursor)
                    data = f.read(take)
                    validate(len(data) == take and data == g.read(take),
                             "unrelated external bytes changed")
                    cursor += take
                cursor = limit

def bind_names(graph, nodes, selected, spans):
    """Alpha-rename private inline constants with exactly one consumer."""
    init = {t.name: t for t in graph.initializer}
    counts = Counter(x for n in graph.node for x in n.input)
    names = set(init) | set(counts) | {v for n in graph.node for v in n.output}
    metadata_names = {v.name for v in [*graph.value_info, *graph.input, *graph.output]}
    renames = 0
    for node in graph.node:
        if len(node.output) != 1 or node.output[0] not in selected:
            continue
        src = nodes[selected[node.output[0]]]
        validate(len(node.input) == 4, "missing projection inputs")
        for slot in [1, 3]:
            old, new = src.input[slot], node.input[slot]
            if old == new:
                continue
            validate(old not in names and new.startswith(PREFIX) and new in init
                     and counts[new] == 1 and not {old,new} & metadata_names
                     and new not in spans, "unrecognized constant rename")
            init[new].name = old
            node.input[slot] = old
            names.add(old)
            renames += 1
    return renames


def initializers(source, candidate, names):
    old = {t.name: t for t in source.graph.initializer}
    new = {t.name: t for t in candidate.graph.initializer}
    extra = new.keys()-old.keys()
    validate(old.keys() <= new.keys() and all(x.startswith(PREFIX) for x in extra),
             "missing initializer or non-private addition")
    changed = set()
    for key, left in old.items():
        right = new[key]
        if key not in names:
            validate(wire(left) == wire(right), "unrelated initializer changed")
            continue
        validate(left.dims == right.dims and right.data_type in (T.INT8, T.UINT8),
                 "changed operand layout")
        if right.data_type == T.UINT8:
            changed.add(key)
    validate(metadata(source, set()) == metadata(candidate, changed),
             "changed graph signature, type metadata or model attributes")
    return {name: new[name] for name in extra}


def encode(node, i=None):
    return ("O " if i is None else f"P {i} ")+wire(node).hex()+"\n"


def gather(node, extra, spans):
    """Only private, constant-index, last-axis gathers are part of a projection."""
    validate(node.op_type == "Gather" and not node.domain and not node.overload
             and len(node.input) == 2 and len(node.output) == 1 and len(node.attribute) == 1,
             "unexpected private node")
    attr = node.attribute[0]
    a, name = node.input
    validate(attr.name == "axis" and attr.type == AttributeProto.INT and attr.i == -1
             and name in extra and name not in spans and not a.startswith(PREFIX),
             "wrong gather operands or attributes")
    p = nh.to_array(extra[name])
    validate(p.dtype == np.dtype("<i8") and p.ndim == 1, "wrong gather tensor type")
    return a, p


def bind(path, i, w, v, z, t, order):
    """One file set per logical node. No stacking or inter-projection padding."""
    k, n = w.shape
    validate(w.shape == v.shape and z.shape == t.shape and t.dtype == v.dtype,
             "inconsistent projection tensors")
    recode = v.dtype == np.uint8
    if recode:
        validate(order is None, "unsigned projection must retain original activation")
    else:
        order = np.arange(k) if order is None else order
        validate(order.shape == (k,), "wrong gather length")
        (path/f"{i}.order").write_text(" ".join(map(str, order))+"\n", encoding="ascii")
    for suffix, x in zip(("s8", "out", "zero", "target-zero"), (w, v, z, t), strict=True):
        x.tofile(path/f"{i}.{suffix}")
    return f"{i} {k} {n} {int(recode)}\n"

def extract(dec, candidate, spans, dest):
    graph = dec.model.graph
    ids = {i for group in dec.groups.values() for i in group}
    selected = {graph.node[i].output[0]: i for i in ids}
    renames = bind_names(candidate.graph, graph.node, selected, spans)
    names = {x for i in ids for x in graph.node[i].input[1::2]}
    extra = initializers(dec.model, candidate, names)
    same_ranges(dec.spans, spans, names)
    params = values(candidate.graph, spans)
    before = [encode(node, i if i in ids else None) for i, node in enumerate(graph.node)]
    after, catalog, captures, used, tables = [], [], {}, set(), set()

    for node in candidate.graph.node:
        if any(x.startswith(PREFIX) for x in node.output):
            a, p = gather(node, extra, spans)
            captures[node.output[0]] = (a, p)
            tables.add(node.input[1])
            continue
        hits = selected.keys() & set(node.output)
        if not hits:
            validate(not any(x.startswith(PREFIX) for x in node.input),
                     "private operand escapes projection")
            after.append(encode(node))
            continue
        validate(len(node.output) == 1 and node.op_type == "MatMulInteger"
                 and not node.domain and not node.overload and len(node.input) == 4,
                 "unrecognized projection replacement")
        i = selected[node.output[0]]
        src = graph.node[i]
        validate(node.input[1:] == src.input[1:], "changed projection wires")
        copy = deepcopy(node)
        activation = node.input[0]
        order = None
        if activation.startswith(PREFIX):
            validate(activation in captures, "missing or late private gather")
            copy.input[0], order = captures[activation]
            used.add(activation)
        after.append(encode(copy, i))
        b, bz = src.input[1::2]
        catalog.append(bind(dest, i, dec.weights[b], params[b], dec.weights[bz], params[bz], order))

    validate(used == captures.keys() and tables == extra.keys(), "unused private nodes or tables")
    for name, rows in [("source.trace", before), ("target.trace", after), ("catalog", catalog)]:
        (dest/name).write_text("".join(rows), encoding="ascii")
    return dict(gathers=len(used), tables=len(tables), renamed_operands=renames,
                source_nodes=len(graph.node), deployed_nodes=len(candidate.graph.node))

def check(source, target, *, extensions=False, tmp=None):
    dec = Decoder(source, extensions=extensions, require_all=True)
    model, spans = inspect(target, extensions=extensions)
    files = hashes(target, spans)
    with tempfile.TemporaryDirectory(dir=tmp) as directory:
        dest = Path(directory)
        graph = extract(dec, model, spans, dest)
        process = subprocess.run([BINARY, dest], text=True, capture_output=True)
        validate(process.returncode == 0,
                 f"qserve rejected decoder: {process.stdout} {process.stderr}")
        proof = json.loads(process.stdout)
        validate(proof["accepted"] and proof["nodes"] == graph["source_nodes"] and
                 proof["signed"] + proof["unsigned"] == dec.metadata["checked"],
                 "checker coverage mismatch")
        # Include file names and lengths in a deterministic digest of every proof input.
        manifest = [(f.name, f.stat().st_size, file_hash(f)) for f in sorted(dest.iterdir())]
        payload = json.dumps(manifest, separators=(",", ":")).encode("ascii")
        record = dict(plan_sha256=sha256(payload).hexdigest(),
                      trace_sha256=file_hash(dest/"source.trace"),
                      catalog_sha256=file_hash(dest/"catalog"))
    if extensions:
        load_ort(target)
    validate(hashes(target, spans) == files and hashes(source, dec.spans) == dec.source,
             "model changed while checking")
    return dict(**dec.metadata, candidate=files, proof=proof, graph=graph, **record)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("--ort-extensions", action="store_true")
    parser.add_argument("--tmp", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.output:
        validate(not args.output.exists() and not args.output.is_symlink(),
                 "choose a new report file")
    result = check(args.source, args.target, extensions=args.ort_extensions, tmp=args.tmp)
    if args.output:
        write_json(args.output, result)
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
