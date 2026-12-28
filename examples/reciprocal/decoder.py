#!/usr/bin/env python3
"""Rebuild the exact measured weight streams and run all variants in the same decoder."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import onnx

from graphs import require, digest, write
from weights import HERE, BF, EXPORT, TOTAL, pinned

sys.path.insert(0, str(HERE.parent / "qwen"))
import decode

TARGETS = {"baseline": "direct", "reciprocal": "Divide/constant",
           "constant": "QuantizeLinear/constant", "dynamic": "QuantizeLinear/dynamic"}


def project(report, graph, key, dest):
    """Use sparse differences for transport. Verify *all* actual compiled bytes before writing."""
    require(report["exported"] == EXPORT and report["source"] == BF and report["provider"] == "ov",
            "check OpenVINO capture and export pins")
    pinned(graph, EXPORT)
    m = onnx.load(graph)
    init = {t.name: t for t in m.graph.initializer}
    require(digest(m.SerializeToString()) == EXPORT["sha256"], "source serialization differs")
    h = report["outputs"][TARGETS[key]]["sha256"]
    edits = report["changes"][h]
    grouped = defaultdict(list)
    for e in edits:
        grouped[e["name"]].append(e)
    actual, reference = hashlib.sha256(), hashlib.sha256()
    count = 0
    for item in report["tensors"]:
        t = init[item["weight"]]
        require(list(t.dims) == item["shape"] and t.data_type == onnx.TensorProto.INT8 and
                digest(t.raw_data) == item["stored"], "wrong original tensor")
        reference.update(t.raw_data)
        weight = np.frombuffer(t.raw_data, "i1").reshape(t.dims).copy()
        for edit in grouped.pop(item["name"], []):
            coord = edit["input"], edit["output"]
            require(weight[coord] == edit["original"] and abs(int(weight[coord])-edit["alternate"]) == 1
                    and {abs(edit["original"]), abs(edit["alternate"])} == {63, 64}
                    and edit["scale"] == item["scale"]
                    and ((edit["bf16"] & 32767) + 128) << 16 == item["peak"], "invalid half-peak change")
            weight[coord] = edit["alternate"]
        t.raw_data = weight.tobytes()
        actual.update(t.raw_data)
        count += weight.size
    require(not grouped and count == TOTAL and reference.hexdigest() == report["outputs"]["direct"]["sha256"]
            and actual.hexdigest() == h, "weight stream mismatch")

    blob = m.SerializeToString()
    require(len(blob) == EXPORT["bytes"], "serialized length changed")
    changes = np.flatnonzero(np.memmap(graph, "u1", "r") != np.frombuffer(blob, "u1"))
    require(len(changes) == len(edits), "unaccounted model difference")
    meta = dict(key=key, method=TARGETS[key], weight_sha256=h, changes=len(edits),
                model_sha256=digest(blob), changed_file_offsets=changes.tolist())
    with (dest / f"{key}.onnx").open("xb") as f:
        f.write(blob)
    write(dest / f"{key}.model.json", meta)
    print(key, meta["changes"], "changed bytes", meta["model_sha256"], flush=True)


def run(args):
    folder = args.output
    cache = args.cache
    folder.mkdir(exist_ok=True, parents=True)
    key = args.key
    if args.action == "build":
        return project(json.loads(args.capture.read_text()), cache/decode.MODEL, key, folder)
    source = json.loads((HERE.parent / "qwen/qwen.json").read_text())["source"]
    graph = folder / f"{key}.onnx"
    meta = json.loads((folder / f"{key}.model.json").read_text())
    pinned(graph, {"sha256": meta["model_sha256"], "bytes": EXPORT["bytes"]})
    for name in ("qwen05/tokenizer.json", decode.TEST):
        pinned(cache / name, source[name])
    return decode.run_generation(cache, folder, key, args.threads, args.limit or 128, check_all=True, graph=graph)

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("build", "generate"))
    p.add_argument("key", choices=TARGETS)
    p.add_argument("--capture", type=Path, help="weights.py ov report")
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--limit", type=int, help="number of prompts, at most 128")
    p.add_argument("--threads", type=int, default=4)
    args = p.parse_args()
    if args.action == "build" and not args.capture:
        p.error("build requires --capture")
    if args.threads < 1 or (args.limit is not None and not 1 <= args.limit <= 128):
        p.error("require 1 to 128 prompts and positive thread count")
    run(args)
