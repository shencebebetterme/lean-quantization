#!/usr/bin/env python3
"""Compile real BF16→INT8 weight conversion for each of the 168 Qwen projections."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re

import numpy as np
import onnx

from graphs import Engine, PROVIDERS, ROUTES, digest, graph, oracle, require, write

HERE = Path(__file__).resolve().parent
BF = {"group": "bf16", "bytes": 988097824,
      "sha256": "fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe",
      "url": "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/resolve/"
             "7ae557604adf67be50417f59c2c2f167def9a775/model.safetensors"}
EXPORT = json.loads((HERE.parent / "qwen/qwen.json").read_text())["source"]["qwen05/onnx/model_int8.onnx"]
LAYER = re.compile(r"/model/layers\.(\d+)/(self_attn/[qkvo]|mlp/(?:up|down|gate))_proj/MatMul_quant")
TOTAL = 357826560


def pinned(path, record):
    require(path.is_file() and path.stat().st_size == record["bytes"], f"length mismatch {path}")
    with path.open("rb") as f:
        require(hashlib.file_digest(f, "sha256").hexdigest() == record["sha256"], f"digest mismatch {path}")


def header(source):
    with source.open("rb") as f:
        size = int.from_bytes(f.read(8), "little")
        return json.loads(f.read(size)), size+8

def matrices(model, source):
    meta, base = header(source)
    initial = {t.name: t for t in model.graph.initializer}
    nodes = [n for n in model.graph.node if n.op_type == "MatMulInteger"]
    require(len(nodes) == len({n.input[1] for n in nodes}) == 168, "wrong number of matrices")
    for node in sorted(nodes, key=lambda n: n.name):
        require(LAYER.fullmatch(node.name) and not node.domain and len(node.input) == 4, "projection")
        name = node.name[1:].removesuffix("/MatMul_quant").replace("/", ".") + ".weight"
        desc = meta[name]
        lo, hi = desc["data_offsets"]
        k, n = initial[node.input[1]].dims
        require(desc["shape"] == [n, k] and desc["dtype"] == "BF16" and hi - lo == 2*n*k, name)
        bf = np.memmap(source, "<u2", "r", offset=base+lo, shape=(n, k))
        wt = initial[node.input[1]]
        stem = wt.name.removesuffix("_quantized")
        zero = onnx.numpy_helper.to_array(initial[node.input[3]])
        scale = onnx.numpy_helper.to_array(initial[stem + "_scale"])
        require(wt.data_type == onnx.TensorProto.INT8 and scale.dtype == np.float32 and
                scale.shape == () and zero.dtype == np.int8 and zero.shape == () and zero.item() == 0, name)
        matrix = np.frombuffer(wt.raw_data, "i1").reshape(k, n)
        yield name, wt.name, bf, base+lo, scale[()], matrix


def scalar(x):
    return int(np.float32(x).view("<u4"))


def inspect(name, bf, base, scale, stored, actual):
    require(actual.shape == stored.shape and actual.dtype == np.int8, "output dtype or shape")
    changes = []
    for k, n in np.argwhere(stored != actual):
        k, n = int(k), int(n)
        changes.append(dict(name=name, input=k, output=n, bf16=int(bf[n, k]), scale=scalar(scale),
                            source_offset=base+2*(n*stored.shape[0]+k), original=int(stored[k, n]),
                            alternate=int(actual[k, n])))
    return changes

def run(args):
    pinned(args.source, BF)
    pinned(args.onnx, EXPORT)
    engine = Engine(args.provider)
    dynamic = {route: engine.compile(graph(route, rank=2)) for route in ROUTES}
    arms = [r+"/"+s for r in ROUTES for s in ("constant", "dynamic")] + ["direct", "multiply"]
    edits = {key: [] for key in arms}
    fingerprints = {key: hashlib.sha256() for key in arms}
    rows, plans = [], {}
    elements = 0
    model = onnx.load(args.onnx)
    for i, (name, weight, bf, base, s, original) in enumerate(matrices(model, args.source)):
        x = (np.array(bf.T, dtype="<u4", order="C") << 16).view("<f4")
        peak = np.abs(x).max()
        require(np.float32(float(peak) / 127) == s and np.isfinite(peak), "unexpected scale")
        a, b, direct, multiply = oracle(x, s)
        require(np.array_equal(direct, original), f"source export not reproduced at {name}")
        elements += original.size
        outputs = dict(direct=direct, multiply=multiply)
        for r in ROUTES:
            outputs[r+"/constant"] = engine.compile(graph(r, s, 2))({"x": x})
            plans.setdefault(r, Counter())[engine.last] += 1
            outputs[r+"/dynamic"] = dynamic[r]({"x": x, "s": np.array(s, dtype="<f4")})
        for key, y in outputs.items():
            edits[key].extend(inspect(name, bf, base, s, original, y))
            fingerprints[key].update(y)
        rows.append(dict(name=name, weight=weight, shape=list(original.shape), source_offset=base,
                         peak=scalar(peak), scale=scalar(s), stored=digest(original),
                         half_peaks=int((np.abs(x)*2 == peak).sum()), fp32_changes=int((a != b).sum())))
        if (i+1) % 12 == 0:
            print(i+1, "of 168", elements, {k: len(v) for k, v in edits.items()}, flush=True)

    require(elements == TOTAL and not edits["direct"], "incomplete model")
    groups, outputs = {}, {}
    for key, changes in edits.items():
        h = fingerprints[key].hexdigest()
        require(groups.setdefault(h, changes) == changes, "mismatched captures")
        outputs[key] = {"sha256": h, "edits": len(changes)}
    return dict(provider=args.provider, **engine.finish(), source=BF, exported=EXPORT,
                onnx=onnx.__version__, numpy=np.__version__, elements=elements, tensors=rows,
                constant_plans=plans, outputs=outputs, changes=groups)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("provider", choices=PROVIDERS)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--onnx", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    write(args.output, run(args))
