#!/usr/bin/env python3
"""Generate a complete Div/Mul counterexample and inspect each optimized ONNX graph."""
import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper as h
from onnx.reference import ReferenceEvaluator

POLICIES = {"off": "DISABLE_ALL", "basic": "ENABLE_BASIC", "all": "ENABLE_ALL", "skip": "ENABLE_ALL"}


def model(dtype, *, opset=14, rank=0, reverse=False, decision=False, xrank=1, drank=1):
    dt = h.np_dtype_to_tensor_dtype(np.dtype(dtype))
    node = h.make_node
    vi = h.make_tensor_value_info
    result_rank = max(xrank, drank, rank)
    one = onnx.numpy_helper.from_array(np.ones((1,) * rank, dtype=dtype), "one")
    nodes = [node("Div", ["one", "d"], ["q"]),
             node("Mul", ["x", "q"] if reverse else ["q", "x"], ["y"])]
    outputs = [vi("y", dt, [None] * result_rank)]
    if decision:
        nodes.append(node("ArgMax", ["y"], ["winner"], axis=0, keepdims=0))
        outputs.append(vi("winner", onnx.TensorProto.INT64, []))
    inputs = [vi("x", dt, [None] * xrank), vi("d", dt, [None] * drank)]
    graph = h.make_graph(nodes, "divmul", inputs, outputs, [one])
    m = h.make_model(graph, opset_imports=[h.make_opsetid("", opset)], ir_version=9)
    onnx.checker.check_model(m, full_check=True)
    return m


def execute(m, feeds, policy, dest):
    """Use the unmodified CPU provider. Export the exact graph that produced the outputs."""
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    options.log_severity_level = 3
    options.optimized_model_filepath = str(dest)
    options.graph_optimization_level = getattr(ort.GraphOptimizationLevel, "ORT_" + POLICIES[policy])
    disabled = {"DivMulFusion"} if policy == "skip" else set()
    s = ort.InferenceSession(m.SerializeToString(), options, providers=["CPUExecutionProvider"],
                             disabled_optimizers=disabled)
    outputs = s.run(None, feeds)
    nodes = [(n.op_type, list(n.input), list(n.output)) for n in onnx.load(dest).graph.node]
    return outputs, nodes


def describe(values):
    y = values[0]
    row = {"y": y.tolist(), "shape": list(y.shape)}
    if len(values) == 2:
        row["winner"] = values[1].item()
    return row


def demo(dest):
    print(f"ONNX {onnx.__version__} / ORT {ort.__version__} / CPUExecutionProvider")
    for name, dtype, rank, x, d in [("integer", np.int32, 0, [1, 5], [1, 2]),
                                    ("broadcast", np.float32, 3, [4, 8], [2, 4])]:
        m = model(dtype, rank=rank, decision=name == "integer")
        feeds = {"x": np.array(x, dtype), "d": np.array(d, dtype)}
        onnx.save(m, dest / f"{name}.onnx")
        np.savez(dest / f"{name}.npz", **feeds)
        print(name, "reference", json.dumps(describe(ReferenceEvaluator(m).run(None, feeds))))
        for policy in POLICIES:
            values, nodes = execute(m, feeds, policy, dest / f"{name}-{policy}.onnx")
            print(name, policy, " ".join(op for op, _, _ in nodes), json.dumps(describe(values)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--keep", type=Path, help="New directory for both models, input arrays and optimized graphs")
    args = parser.parse_args()
    if args.keep:
        args.keep.mkdir(parents=True)
        demo(args.keep)
    else:
        with tempfile.TemporaryDirectory() as tmp:
            demo(Path(tmp))
