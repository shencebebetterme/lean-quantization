#!/usr/bin/env python3
"""Synthetic regression tests, including all 65,536 U8 pairs and extreme S8 columns."""
import argparse
from copy import deepcopy
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import onnx
from onnx import helper as h, numpy_helper as nh, TensorProto as T
import onnxruntime as ort

from assets import HERE, build, fetch
from guard import scan
from lower import residual, rewrite, validate


def fixture(b, rank=3):
    k, n = b.shape
    axes = [f"d{i}" for i in range(rank-1)]
    inputs = [h.make_tensor_value_info("x", T.UINT8, axes+[k]),
              h.make_tensor_value_info("z", T.UINT8, [])]
    outputs = [h.make_tensor_value_info("y", T.INT32, axes+[n])]
    constants = [nh.from_array(b, "w"), nh.from_array(np.zeros(n, dtype="i1"), "wz")]
    mm = h.make_node("MatMulInteger", ["x", "w", "z", "wz"], ["y"], name="integer")
    return h.make_model(h.make_graph([mm], "fixture", inputs, outputs, constants),
                        opset_imports=[h.make_opsetid("", 14)], ir_version=9)


def evaluate(m, a, z, plugin):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 3
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    if plugin:
        opts.register_custom_ops_library(str(plugin))
    session = ort.InferenceSession(m.SerializeToString(), opts, providers=["CPUExecutionProvider"])
    return session.run(None, {"x": a, "z": np.array(z, dtype="u1")})[0]


def reference(a, b, z):
    shape = (*a.shape[:-1], b.shape[1])
    flat = a.reshape(-1, len(b)).astype("i4")
    exact = (flat-z) @ b.astype("i4")
    pairs = flat[:, ::2, None]*b[::2] + flat[:, 1::2, None]*b[1::2]
    delta = np.sum(pairs.clip(-32768, 32767)-pairs, axis=1)
    return exact.reshape(shape), (exact+delta).reshape(shape)


def check_case(a, b, z, plugin):
    model = fixture(b, a.ndim)
    exact, raw = reference(a, b, z)
    for transform in ("recode", "residual", "halves"):
        graph = rewrite(model, transform)
        np.testing.assert_array_equal(evaluate(graph, a, z, None), exact)
    if plugin:
        for engine in ("raw", "split", "sparse"):
            result = evaluate(rewrite(model, engine=engine), a, z, plugin)
            np.testing.assert_array_equal(result, raw if engine == "raw" else exact)
        for method in ("halves", "residual"):
            np.testing.assert_array_equal(evaluate(rewrite(model, method, "raw"), a, z, plugin), exact)
        permutation = np.roll(np.arange(len(b)), 1)
        retargeted = rewrite(model, "none", "sparse", {0: permutation})
        np.testing.assert_array_equal(evaluate(retargeted, a, z, plugin), exact)


def invalid_inputs():
    model = fixture(np.ones((4, 16), dtype="i1"))
    tests = []
    candidate = deepcopy(model)
    candidate.graph.initializer[1].CopyFrom(nh.from_array(np.ones(16, dtype="i1"), "wz"))
    tests.append(candidate)
    candidate = deepcopy(model)
    candidate.graph.input.append(h.make_tensor_value_info("w", T.INT8, [4, 16]))
    tests.append(candidate)
    candidate = deepcopy(model)
    candidate.graph.node[0].input.pop()
    tests.append(candidate)
    for m in [*tests, fixture(np.ones((8, 15), "i1")), fixture(np.ones((6, 16), "i1"))]:
        try:
            rewrite(m, "recode")
        except ValueError:
            continue
        raise AssertionError("accepted an unsupported source")
    for order in ([0, 1, 2, 2], [0, 1, 2, 4], [-1, 1, 2, 3], [0.0, 1.0, 2.0, 3.0]):
        try:
            rewrite(model, orders={0: order})
        except ValueError:
            continue
        raise AssertionError("accepted a bad permutation")


def cli(out, b):
    model = out / "model.onnx"
    candidate = out / "recode.onnx"
    onnx.save(fixture(b), model)
    flags = ["--pass", "recode", "--candidate", candidate]

    def call(expected, verb, *args):
        cmd = [sys.executable, HERE/"guard.py", verb, model, *args]
        status = subprocess.run(cmd, text=True, capture_output=True)
        validate(status.returncode == expected, f"{verb} returned {status.returncode}: {status.stderr}")

    call(0, "inspect")
    call(1, "check")
    call(0, "repair", *flags)
    call(2, "repair", *flags)  # refuse overwrites
    call(0, "verify", *flags)
    changed = onnx.load(candidate)
    w = changed.graph.initializer[-2]
    values = nh.to_array(w).copy()
    values[0, 0] ^= np.uint8(1)
    w.CopyFrom(nh.from_array(values, w.name))
    onnx.save(changed, candidate)
    call(2, "verify", *flags)
    onnx.save(fixture(residual(b)[0]), model)
    call(0, "check")


def run(tmp, plugin):
    values = np.arange(-128, 128).astype(np.int8)
    pairs = np.array(np.meshgrid(values, values)).reshape(2, -1)
    base, delta = residual(pairs)
    sums = pairs.sum(axis=0)
    np.testing.assert_array_equal(base.astype(np.int16) + delta, pairs)
    np.testing.assert_array_equal(np.abs(sums) > 128, delta[1] != 0)
    validate(np.max(np.abs(base.sum(axis=0))) == 128 and np.all(delta[0] == 0),
             "expected one safe main pair and a single-lane side dot")

    b = np.zeros((4, 16), dtype=np.int8)
    b[:, :8] = np.array([[-128, -128, -128, -1, 127, 127, 127, 127],
                         [-128, -1, 0, -127, -128, 1, 2, 127],
                         [0]*8, [0]*8], dtype="i1")
    b[:, 8:] = b[::-1, :8]
    validate(scan(fixture(b))["unsafe"] == 8, "wrong static count")

    operands = np.arange(65536)
    a = np.stack([operands >> 8, operands % 256, operands % 256, operands >> 8], axis=1)
    check_case(a.astype("u1"), b, 136, plugin)
    rng = np.random.default_rng(35)
    for leading, k, n, z in (((5,), 4, 32, 0), ((1, 7), 36, 48, 255),
                              ((1, 1, 1), 16384, 16, 127), ((2, 0), 8, 16, 128)):
        check_case(rng.integers(0, 256, size=(*leading, k), dtype="u1"),
                   rng.integers(-128, 128, size=(k, n), dtype="i1"), z, plugin)
    invalid_inputs()
    cli(tmp, b)
    print("Passed 65,536 weight pairs, 65,536 activation pairs, K=16384, empty rows,"
          " row tails, invalid inputs and a one-byte mutation.", "AVX2" if plugin else "Standard ONNX")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--simd", action="store_true")
    parser.add_argument("--cache", type=Path, default=HERE.parents[1]/".work/avx2/cache")
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as directory:
        plugin = None
        if args.simd:
            fetch(args.cache, {"build"}, offline=args.offline)
            plugin = build(args.cache, Path(directory))
        run(Path(directory), plugin)
