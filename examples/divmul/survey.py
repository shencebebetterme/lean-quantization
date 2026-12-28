#!/usr/bin/env python3
"""Check exact outputs and the serialized graph over a CPU optimizer matrix."""
import argparse
import hashlib
import json
import sys
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx.reference import ReferenceEvaluator

import repro

OPSETS = (7, 13, 14, 20)
CASES = ("integer", "winner", "rank", "safe", "round")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def tdiv(x, d):
    """No float conversion. Only called on signed-byte values and nonzero d."""
    return np.sign(x) * np.sign(d) * (np.abs(x) // np.abs(d))


def raw(arr):
    return arr.astype(arr.dtype.newbyteorder("<"), copy=False).tobytes()


def equal(values, want):
    return len(values) == len(want) and all(
        a.dtype == b.dtype and a.shape == b.shape and raw(a) == raw(b)
        for a, b in zip(values, want, strict=True))


def integers(dtype):
    # One vectorized CPU call covers the full cartesian product.
    x, d = np.indices((256, 256), dtype=dtype) - 128
    x, d = x[d != 0], d[d != 0]
    left = tdiv(np.ones_like(x), d) * x
    right = tdiv(x, d)
    change = (1 < np.abs(d)) & (np.abs(d) <= np.abs(x))
    require(np.array_equal(change, left != right) and change.size == 65280 and change.sum() == 32257,
            "integer oracle disagrees with DivMul.int8_sweep")
    return {"x": x, "d": d}, [left], [right]


def winner(dtype):
    f = lambda a: np.asarray(a, dtype=dtype)
    feeds = {"x": f([1, 5]), "d": f([1, 2])}
    return feeds, [f([1, 0]), np.array(0, np.int64)], [f([1, 2]), np.array(1, np.int64)]


def floating(rank, xrank, drank):
    # Include genuinely scalar inputs. All divisions here are exact powers of two.
    x = np.full((2,) * xrank, 4, np.float32)
    d = np.full((2,) * drank, 2, np.float32)
    before = np.ones((1,) * rank, np.float32) / d * x
    after = x / d
    require((before.shape == after.shape) == (rank <= max(xrank, drank)),
            "shape oracle disagrees with Broadcast.preserves_iff")
    return {"x": x, "d": d}, [before], [after]


def cases(opset, rev):
    cfg = dict(opset=opset, reverse=rev)
    for dtype in np.int32, np.int64:
        yield "integer", repro.model(dtype, **cfg), integers(dtype)
        yield "winner", repro.model(dtype, decision=True, **cfg), winner(dtype)
    for r in range(4):
        for xr, dr in ((0, 0), (1, 1), (2, 1), (1, 2), (1, 3), (3, 1)):
            kind = "rank" if r > max(xr, dr) else "safe"
            yield kind, repro.model(np.float32, rank=r, xrank=xr, drank=dr, **cfg), floating(r, xr, dr)
    # A positive control for the *remaining* floating-point optimization.
    x, d = np.array([5], np.float32), np.array([3], np.float32)
    yield "round", repro.model(np.float32, **cfg), ({"x": x, "d": d}, [np.array([0x3fd55556], "<u4").view("<f4")],
                                                   [np.array([0x3fd55555], "<u4").view("<f4")])


def inspect(nodes, rev, kind):
    extra = [("ArgMax", ["y"], ["winner"])] if kind == "winner" else []
    expanded = [("Div", ["one", "d"], ["q"]), ("Mul", ["x", "q"] if rev else ["q", "x"], ["y"])]
    reduced = [("Div", ["x", "d"], ["y"])]
    require(nodes in [expanded + extra, reduced + extra], f"unexpected graph {nodes}")
    return nodes == reduced + extra


def check(folder):
    counters = {p: {k: Counter(graphs=0, fused=0, changed=0) for k in CASES} for p in repro.POLICIES}
    trace = hashlib.sha256()
    examples = {}
    for opset in OPSETS:
        for rev in (False, True):
            for kind, m, (feeds, before, after) in cases(opset, rev):
                ref = ReferenceEvaluator(m).run(None, feeds)
                require(equal(ref, before), f"reference mismatch for {opset}/{rev}/{kind}. Use the pinned ONNX.")
                trace.update(m.SerializeToString())
                for policy, counts in counters.items():
                    values, nodes = repro.execute(m, feeds, policy, folder / "optimized.onnx")
                    fused = inspect(nodes, rev, kind)
                    want = after if fused else before
                    require(equal(values, want), f"outputs do not match saved graph for {policy}/{opset}/{rev}/{kind}")
                    if policy in {"off", "skip"}:
                        require(not fused, f"{policy} still fuses")
                    changed = not equal(values, before)
                    counts[kind].update(graphs=1, fused=int(fused), changed=int(changed))
                    if kind == "integer":
                        diff = values[0] != before[0]
                        counts[kind].update(pairs=int(diff.size), errors=int(diff.sum()))
                        if opset == 14 and not rev and feeds["x"].dtype == np.int32:
                            examples[policy] = {
                                "int32_errors": int(diff.sum()),
                                "output_sha256": hashlib.sha256(raw(values[0])).hexdigest(),
                                "mask_sha256": hashlib.sha256(raw(diff)).hexdigest(),
                            }
                    trace.update(json.dumps([policy, nodes, [v.shape for v in values]]).encode())
                    for v in values:
                        trace.update(raw(v))
    return {"by_policy": counters, "int32_opset14": examples, "trace_sha256": trace.hexdigest()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path)
    p.add_argument("--expect", choices=["affected", "guarded"])
    args = p.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        result = check(Path(tmp))
    if args.expect:
        for policy in ("basic", "all"):
            for k, counts in result["by_policy"][policy].items():
                allow = k in {"safe", "round"} or args.expect == "affected"
                require(counts["fused"] == (counts["graphs"] if allow else 0), f"{policy}/{k} unexpected rewrite")
    data = {"onnxruntime": ort.__version__, "onnx": onnx.__version__, "numpy": np.__version__,
            "python": sys.version.split()[0], "opsets": OPSETS, **result}
    text = json.dumps(data, sort_keys=True, indent=2, allow_nan=False)
    if args.output:
        with args.output.open("x") as f:
            print(text, file=f)
        print(ort.__version__, result["trace_sha256"], result["int32_opset14"]["all"]["int32_errors"])
    else:
        print(text)


if __name__ == "__main__":
    main()
