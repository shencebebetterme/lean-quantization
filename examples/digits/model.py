"""Run ONNX and both TOSA classifier heads. Check raw outputs and first-index ArgMax."""
from pathlib import Path
import sys

import numpy as np
import onnx
from onnx import TensorProto as T, helper as h, numpy_helper
import onnxruntime as ort
from onnx.reference import ReferenceEvaluator
from tosa_tools import tosa_reference_model as ref

from dataset import require

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from lower_onnx import emit
from tosa_graph import checked_mlir, tosa_graph


def classifier(n, weight, bias, scale):
    classes, features = weight.shape
    params = {"w": weight.T.astype(np.float32), "b": bias.astype(np.float32),
              "s": np.array(scale, np.float32), "s2": np.array(2 * scale, np.float32),
              "zp": np.array(0, np.int8)}
    nodes = [
        h.make_node("MatMul", ["x", "w"], ["dot"]),
        h.make_node("Add", ["dot", "b"], ["scores"]),
        h.make_node("QuantizeLinear", ["scores", "s", "zp"], ["codes"]),
        h.make_node("DequantizeLinear", ["codes", "s", "zp"], ["real"]),
        h.make_node("QuantizeLinear", ["real", "s2", "zp"], ["y"]),
        h.make_node("ArgMax", ["y"], ["winner"], axis=1, keepdims=0, select_last_index=0),
    ]
    outputs = [h.make_tensor_value_info(name, dtype, [n, classes])
               for name, dtype in [("scores", T.FLOAT), ("codes", T.INT8), ("y", T.INT8)]]
    outputs.append(h.make_tensor_value_info("winner", T.INT64, [n]))
    graph = h.make_graph(nodes, "optdigits", [h.make_tensor_value_info("x", T.FLOAT, [n, features])],
                         outputs, [numpy_helper.from_array(v, k) for k, v in params.items()])
    model = h.make_model(graph, opset_imports=[h.make_opsetid("", 23)], ir_version=11)
    onnx.checker.check_model(model, full_check=True)
    return model


def onnx_outputs(folder, x, weight, bias, scale):
    scores = x.astype(np.int64) @ weight.T + bias
    codes = np.clip(np.rint(scores / scale), -128, 127).astype(np.int8)
    y = np.rint(codes / 2).astype(np.int8)
    expected = [scores.astype(np.float32), codes, y, y.argmax(1).astype(np.int64)]

    def check(actual):
        for want, got in zip(expected, actual, strict=True):
            np.testing.assert_array_equal(got, want, strict=True)

    model = classifier(len(x), weight, bias, scale)
    source = folder / "classifier.onnx"
    source.write_bytes(model.SerializeToString())
    feeds = {"x": x.astype(np.float32)}
    check(ReferenceEvaluator(model).run(None, feeds))
    for level in (ort.GraphOptimizationLevel.ORT_DISABLE_ALL, ort.GraphOptimizationLevel.ORT_ENABLE_ALL):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = opts.inter_op_num_threads = 1
        opts.graph_optimization_level = level
        session = ort.InferenceSession(str(source), opts, providers=["CPUExecutionProvider"])
        outputs = session.run(None, feeds)
        check(outputs)
    # Use the optimized session's int8 output as the actual target input.
    return outputs


def tosa_outputs(folder, codes):
    out = folder / "lowered"
    manifest = emit(folder / "classifier.onnx", out)
    edge, = manifest["edges"]
    channel, = edge["channels"]
    require(edge["input"] == "codes" and edge["output"] == "y" and
            edge["lowering"] == "input_mask_repair" and not edge["per_channel"] and
            edge["input_shape"] == list(codes.shape) and
            [channel[k] for k in ("multiplier", "shift", "input_zero_point", "output_zero_point")]
            == [1 << 30, 31, 0, 0], "expected one static DQ → Q edge at ratio 1/2")

    def run(path, repair, argmax):
        if not path.exists():
            binary = tosa_graph(list(codes.shape), edge["channels"], False,
                                repair=repair, argmax=argmax)
            path.write_bytes(binary)
            checked_mlir(path, path.with_suffix(".mlir"))
        result, status = ref.run(path.read_bytes(), [np.ascontiguousarray(codes)])
        require(status == ref.GraphStatus.TOSA_VALID and len(result) == 1, f"bad TOSA graph {path}")
        return result[0]

    outcomes = []
    for name, repair in (("direct", False), ("corrected", True)):
        path = out / edge["target_name"] if repair else folder / "direct.tosa"
        result = run(path, repair, False)
        winner = run(folder / f"{name}_argmax.tosa", repair, True)
        expected = (np.rint(codes / 2) if repair else (codes.astype(np.int32) + 1) // 2)
        np.testing.assert_array_equal(result, expected.astype(np.int8), strict=True)
        np.testing.assert_array_equal(winner, result.argmax(1).astype(np.int32), strict=True)
        outcomes.append((result, winner.astype(np.int64)))
    return outcomes
