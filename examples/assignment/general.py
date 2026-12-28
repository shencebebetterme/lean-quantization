#!/usr/bin/env python3
"""Verify shared or independent MiniLM matchings and export checked row orders."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import onnx

from check import BINARY, HERE, MODEL_SHA256


def matrices(model):
    tensors = {t.name: t for t in model.graph.initializer}
    groups = {}
    for i, node in enumerate(model.graph.node):
        if node.op_type == "MatMulInteger" and node.input[1] in tensors:
            a, b, az, bz = node.input
            w = onnx.numpy_helper.to_array(tensors[b])
            if w.dtype != np.int8 or w.ndim != 2 or np.any(onnx.numpy_helper.to_array(tensors[bz])):
                raise ValueError(f"expected symmetric two-dimensional int8 weights at {i}")
            groups.setdefault((a, az, w.shape[0]), []).append((i, w))
    if len(groups) != 24 or sum(map(len, groups.values())) != 36:
        raise ValueError("expected 36 static MatMulInteger nodes in 24 activation groups")
    for group in groups.values():
        indices, blocks = zip(*group)
        yield list(indices), blocks


def jobs(model, independent):
    for indices, blocks in matrices(model):
        if independent and len(indices) > 1:
            for i, block in zip(indices, blocks):
                yield [i], (block,), Path("independent") / f"{i}.txt"
        else:
            yield indices, blocks, Path(f"{indices[0]}.txt")


def propose(w):
    from solve import costs, solve

    pairs, scale, y, cuts = solve(costs(w))
    order = [i for e in sorted(tuple(sorted(edge)) for edge in pairs) for i in e]
    text = [f"{w.shape[0]} {w.shape[1]} {scale}", " ".join(map(str, order)), " ".join(map(str, y))]
    text.extend(f"{z} " + "".join("1" if b else "0" for b in mask) for z, mask in cuts)
    return "\n".join(text) + "\n"


def count(w):
    return int(np.count_nonzero(np.abs(w[::2].astype(np.int16) + w[1::2]) > 128))


def verify_group(indices, blocks, cert, generate):
    w = np.concatenate(blocks, axis=1)
    start = 0
    for block in blocks:
        end = start + block.shape[1]
        if not np.array_equal(w[:, start:end], block):
            raise AssertionError("column concatenation changed the weights")
        start = end
    candidate = propose(w).encode("ascii") if generate else cert.read_bytes()
    with tempfile.TemporaryDirectory() as tmp:
        data = Path(tmp) / "weights.bin"
        raw = w.tobytes(order="C")
        data.write_bytes(raw)
        proof = Path(tmp) / "certificate.txt"
        proof.write_bytes(candidate)
        run = subprocess.run([BINARY, "--general", data, proof], text=True, capture_output=True,
                             timeout=90)
    if run.returncode or run.stderr:
        raise ValueError(f"certificate {cert} failed: {run.stderr}")
    result = json.loads(run.stdout)
    order = result["order"]
    if (result.get("optimal") is not True or sorted(order) != list(range(len(w))) or
            (result["k"], result["n"]) != w.shape or result["identity_cost"] != sum(map(count, blocks)) or
            result["cost"] != sum(count(block[order]) for block in blocks) or
            result["scaled_dual"] != result["scale"] * result["cost"]):
        raise AssertionError(f"verifier and NumPy disagree for group {indices}")
    if generate:
        cert.parent.mkdir(parents=True, exist_ok=True)
        cert.write_bytes(candidate)
    return dict(indices=indices, weights_sha256=hashlib.sha256(raw).hexdigest(),
                certificate_sha256=hashlib.sha256(candidate).hexdigest(), **result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("plan", type=Path, help="JSON output for the ONNX row-reordering pass")
    parser.add_argument("--independent", action="store_true",
                        help="allow separate Q, K and V orders for the 36-projection comparison")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--certificates", type=Path, default=HERE / "minilm",
                        help="directory of existing certificates (default: checked-in MiniLM set)")
    source.add_argument("--generate", type=Path, help="generate fresh certificates in this directory")
    args = parser.parse_args()
    raw = args.model.read_bytes()
    if args.plan.resolve() == args.model.resolve():
        raise ValueError("choose a separate output path for the plan")
    if hashlib.sha256(raw).hexdigest() != MODEL_SHA256:
        raise ValueError("expected the pinned MiniLM int8 ONNX file")
    directory = args.generate or args.certificates
    groups = []
    for indices, blocks, filename in jobs(onnx.load_from_string(raw), args.independent):
        result = verify_group(indices, blocks, directory / filename, args.generate is not None)
        groups.append(result)
        print(f"{indices}: {result['identity_cost']} -> {result['cost']}, "
              f"cuts {result['odd_cuts']}", flush=True)
    before = sum(g["identity_cost"] for g in groups)
    after = sum(g["cost"] for g in groups)
    report = dict(model_sha256=MODEL_SHA256, groups=groups, identity_cost=before, cost=after)
    args.plan.parent.mkdir(parents=True, exist_ok=True)
    args.plan.write_text(json.dumps(report, separators=(",", ":")) + "\n", encoding="utf-8")
    print(f"{len(groups)} groups, {before} -> {after}, checked orders in {args.plan}")


if __name__ == "__main__":
    main()
