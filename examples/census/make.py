#!/usr/bin/env python3
"""Isolate complete physical MatMulInteger operators and prepare one diagnostic batch."""
import argparse
from collections import Counter
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
import onnx
from onnx import TensorProto as T, helper as h

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"deploy"))
from tensors import DOMAIN, inspect, values, validate, file_hash
from assets import write_json
from rewrite import hashes

WIDTH = 508
NAME = "__census_"


def tensor(name, kind, shape):
    return h.make_tensor_value_info(name, kind, shape)


def fixture():
    """The first column hides 255 clips. The second has only 254."""
    x = np.zeros((512, 16), dtype="i1")
    x[0:254:2, 0], x[1:254:2, 0] = 64, 65
    x[254:510:2, 0], x[255:510:2, 0] = -64, -65
    x[:508, 1] = x[:508, 0]
    x[:2, 2:6] = [[127, -128, -7, 64], [127, -128, -127, 64]]
    z = np.array(0, dtype="i1")
    op = h.make_node("MatMulInteger", ["a", "w", "az", "wz"], ["y"])
    return [(0, op, x, z)], {}


def load(path, extensions):
    """Keep node protos and tensor contents. Feed K in the *physical* order at that site."""
    m, spans = inspect(path, extensions=extensions)
    params = values(m.graph, spans)
    result = []
    for i, node in enumerate(m.graph.node):
        if node.op_type != "MatMulInteger":
            continue
        validate(not node.domain and not node.attribute and not node.overload
                 and len(node.input) == 4 and len(node.output) == 1, "unsupported matmul")
        _, b, _, z = node.input
        validate(b in params and z in params, "requires static weights and zero points")
        result.append((i, node, params[b], params[z]))
    validate(result, "no standard integer projections")
    return result, hashes(path, spans)


def inputs(k):
    rows = 2 + (k+WIDTH-1)//WIDTH
    x = np.full((rows, k), -255., dtype="<f4")
    x[1] = 0
    for i, pos in enumerate(range(0, k, WIDTH)):
        x[i+2, pos:pos+WIDTH] = 0
    return x


def raw_digest(a):
    return sha256(memoryview(np.ascontiguousarray(a)).cast("B")).hexdigest()

def expected(i, w, z):
    """Independent exact and saturating oracles in Int64. Compute at most 508 rows at a time."""
    k, n = w.shape
    validate(k > 0 and k <= 16384 and k%4 == 0 and n > 0 and n%16 == 0, "invalid K,N")
    signed = w.dtype == np.int8
    validate((signed or w.dtype == np.uint8) and z.dtype == w.dtype
             and z.shape in {(), (1,), (n,)} and np.all(z == (0 if signed else 128)),
             "requires symmetric signed or shifted U8")
    ideal = np.zeros((len(inputs(k)), n), dtype="<i8")
    delta = np.zeros_like(ideal)
    counts = np.zeros_like(ideal)
    incidents = []
    for r, start in enumerate(range(0, k, WIDTH), 2):
        b = w[start:start+WIDTH].astype("<i2") - (0 if signed else 128)
        ideal[r] = b.sum(0, dtype="<i8") * 255
        if signed:
            sums = b[0::2] + b[1::2]
            a, c = np.where(abs(sums)>128)
            for t,j in zip(a.tolist(),c.tolist(),strict=True):
                x,y = int(b[t*2,j]), int(b[t*2+1,j])
                v = 255*(x+y)
                d = max(-32768, min(v, 32767))-v
                delta[r,j] += d
                counts[r,j] += 1
                incidents.append([i, j, start+t*2, x, y, d])
    ideal[0] = -ideal[2:].sum(0)
    ideal[2:] += ideal[0]
    delta[1] = delta[2:].sum(0)
    counts[1] = counts[2:].sum(0)
    sat = ideal+delta
    validate(max(abs(sat).max(), abs(ideal).max()) < 2**31, "out of i32 bounds")
    validate(np.array_equal((-2*sat)%255, counts%255), "residue identity failed")
    validate(np.array_equal(ideal[2:].sum(0), (len(ideal)-3)*ideal[0]), "partition mismatch")
    return ideal.astype("<i4"), sat.astype("<i4"), incidents


def external(name, a, blob):
    kind = T.INT8 if a.dtype == np.int8 else T.UINT8
    t = T(name=name, dims=a.shape, data_type=kind, data_location=T.EXTERNAL)
    for key, value in (("location", "weights.bin"), ("offset", blob.tell()), ("length", a.size)):
        t.external_data.add(key=key, value=str(value))
    a.tofile(blob)
    return t

def prepare(data, source, dest):
    dest.mkdir(parents=True, exist_ok=False)
    nodes, feeds, outputs, checks = [], {}, [], []
    static, quantizers, cases, incidents = {}, {}, [], []
    with (dest/"weights.bin").open("wb") as blob, (dest/"wide.i32").open("wb") as wide, \
            (dest/"paired.i32").open("wb") as paired:
        for i, op, w, z in data:
            ref, sat, events = expected(i, w, z)
            ref.tofile(wide)
            sat.tofile(paired)
            incidents.extend(events)
            a, b, az, bz = op.input
            k,n = w.shape
            for name, x in ((b, w), (bz, z)):
                validate(name not in static, "shared initializer")
                static[name] = external(name, x, blob)
            feed = NAME+str(k)
            if feed not in feeds:
                feeds[feed] = inputs(k)
            if a not in quantizers:
                scale = NAME+"scale_"+str(i)
                nodes.append(h.make_node("DynamicQuantizeLinear", [feed], [a,scale,az]))
                checks.extend([tensor(a, T.UINT8, feeds[feed].shape),
                               tensor(scale, T.FLOAT, []), tensor(az, T.UINT8, [])])
                quantizers[a] = (k,az)
            validate(quantizers[a] == (k,az), "inconsistent projection geometry")
            nodes.append(op)
            outputs.append(tensor(op.output[0], T.INT32, ref.shape))
            cases.append(dict(node=i, k=k, n=n, rows=len(ref), signed=w.dtype == np.int8,
                              weights=raw_digest(w), zero=raw_digest(z), events=len(events),
                              op=sha256(op.SerializeToString(deterministic=True)).hexdigest()))
    ins = [tensor(key, T.FLOAT, x.shape) for key,x in feeds.items()]
    np.savez(dest/"inputs.npz", **feeds)
    graph = h.make_graph(nodes, "projection_diagnostic", ins, outputs+checks, list(static.values()))
    model = h.make_model(graph, opset_imports=[h.make_opsetid("",14)], ir_version=9)
    (dest/"model.onnx").write_bytes(model.SerializeToString(deterministic=True))
    onnx.checker.check_model(str(dest/"model.onnx"))

    if all(s["signed"] for s in cases):
        for engine in ["Raw","Dnnl"]:
            variant = deepcopy(model)
            variant.opset_import.append(h.make_opsetid(DOMAIN,1))
            for node in variant.graph.node:
                if node.op_type == "MatMulInteger":
                    node.domain, node.op_type = DOMAIN, "Pair"+engine
            (dest/(engine.lower()+".onnx")).write_bytes(variant.SerializeToString(deterministic=True))
    write_json(dest/"incidents.json", incidents)
    record = dict(sources=source, cases=cases, quantizers=list(quantizers.values()),
                  files={f.name: file_hash(f) for f in dest.iterdir()})
    write_json(dest/"manifest.json", record)
    print(len(data), "sites,", sum(r["k"]*r["n"] for r in cases), "weight bytes,",
          len(incidents), "unsafe pairs, most per column",
          max(Counter((r[0],r[1]) for r in incidents).values(), default=0))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, help="local ONNX export, omit for cancellation fixture")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ort-extensions", action="store_true")
    args = parser.parse_args()
    prepare(*(load(args.model, args.ort_extensions) if args.model else fixture()), args.output)


if __name__ == "__main__":
    main()
