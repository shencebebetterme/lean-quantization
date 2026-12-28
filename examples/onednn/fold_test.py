"""A small complete SwiGLU graph for CI. No checkpoint, network or oneDNN needed."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import onnx
from onnx import helper as h, numpy_helper as nh, TensorProto as T
import onnxruntime as ort

from fold import fold, plan, restore_standard_ops, verify
from fold_proof import snapshot
from lower import projections, rewrite


def fixture():
    rng = np.random.default_rng(2026)
    nodes, values = [], []

    def op(what, args, outputs, **kw):
        nodes.append(h.make_node(what, args, outputs, **kw))

    def constant(name, x):
        values.append(nh.from_array(np.asarray(x), name))

    def project(name, x, k, n, scale):
        weight = name + "_weight"
        constant(weight, rng.integers(-61, 62, (k, n), dtype=np.int8))
        op("MatMulInteger", [x, weight, x+"z", "z"], [name], name=f"/mlp/{name}_proj/MatMul_quant")
        if scale:
            constant(name + "_scale", np.float32(scale))
            op("Cast", [name], [name+"f"], to=T.FLOAT)
            op("Mul", [x+"s", name + "_scale"], [name+"s"])
            op("Mul", [name+"f", name+"s"], [name+"v"])

    constant("z", np.int8(0))
    op("DynamicQuantizeLinear", ["input"], ["x", "xs", "xz"])
    project("gate", "x", 16, 32, 0.007)
    project("up", "x", 16, 32, 0.005)
    op("Sigmoid", ["gatev"], ["sigmoid"])
    op("Mul", ["gatev", "sigmoid"], ["silu"])
    op("Mul", ["silu", "upv"], ["product"])
    op("DynamicQuantizeLinear", ["product"], ["q", "qs", "qz"])
    project("down", "q", 32, 16, 0.011)
    graph = h.make_graph(nodes, "gated", [h.make_tensor_value_info("input", T.FLOAT, [1, "m", 16])],
                         [h.make_tensor_value_info("downv", T.FLOAT, [1, "m", 16])], values)
    source = h.make_model(graph, opset_imports=[h.make_opsetid("", 14)], ir_version=9)
    _, groups = projections(source)
    orders = {idx[0]: np.roll(np.arange(k), 3) for (_, _, k), idx in groups.items()}
    return source, rewrite(source, engine="dnnl", orders=orders, share_orders=True)


def run(model, tests):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    runtime = ort.InferenceSession(model.SerializeToString(), opts, providers=["CPUExecutionProvider"])
    return [runtime.run(None, {"input": x})[0].tobytes() for x in tests]


class FoldTests(unittest.TestCase):
    def test_whole_block(self):
        source, explicit = fixture()
        before = explicit.SerializeToString()
        folded = fold(explicit)
        self.assertEqual(before, explicit.SerializeToString())
        report = verify(explicit, folded)
        self.assertEqual(report["moved"], 32)
        self.assertEqual(report["layout_gathers"], [2, 1])
        restore_standard_ops(explicit)
        restore_standard_ops(folded)
        self.assertEqual(fold(explicit), folded)
        self.assertEqual(verify(explicit, folded), report)
        rng = np.random.default_rng(727)
        tests = [rng.standard_normal((1, m, 16), dtype=np.float32) for m in (1, 3, 26)]
        tests += [np.zeros((1, 1, 16), np.float32), np.full((1, 2, 16), -1, np.float32)]
        oracle = run(source, tests)
        self.assertEqual(oracle, run(explicit, tests))
        self.assertEqual(oracle, run(folded, tests))

    def test_ort_extension_validation(self):
        _, model = fixture()
        restore_standard_ops(model)
        g = model.graph
        g.initializer.append(nh.from_array(np.ones(16, dtype=np.float32), "norm_weights"))
        g.node.append(h.make_node("SimplifiedLayerNormalization", ["downv", "norm_weights"],
                                  ["normalized"], axis=-1, epsilon=1.e-6))
        g.output[0].name = "normalized"
        with self.assertRaises(onnx.checker.ValidationError):
            fold(model)
        x = np.arange(48, dtype=np.float32).reshape(1, 3, 16)
        outputs = []
        folded = fold(model, check_model=lambda xform: outputs.extend(run(xform, [x])))
        self.assertEqual(outputs, run(model, [x]))
        verify(model, folded)

    def test_extension_and_plugin_registration(self):
        _, base = fixture()
        base.opset_import.insert(1, h.make_opsetid("com.microsoft", 1))
        actual = fold(base)
        with self.assertRaisesRegex(ValueError, "plugin opset"):
            restore_standard_ops(actual)
        restore_standard_ops(actual, imports=2)
        mixed = fold(base)
        node = next(n for n in mixed.graph.node if n.op_type == "PairDnnl")
        node.op_type = "MatMulInteger"
        node.ClearField("domain")
        with self.assertRaisesRegex(ValueError, "mixed matrix"):
            restore_standard_ops(mixed, imports=2)
        restore_standard_ops(base, imports=2)
        self.assertEqual(actual, fold(base))

    def test_deployed_snapshot(self):
        _, base = fixture()
        model = fold(base)
        with TemporaryDirectory() as tmp:
            candidate, saved = (Path(tmp) / f"{name}.onnx" for name in ("candidate", "snapshot"))
            onnx.save(model, candidate)
            actual = snapshot(candidate, saved)
            self.assertEqual(verify(base, actual), verify(base, model))
            self.assertEqual(candidate.read_bytes(), saved.read_bytes())
            onnx.save(model, candidate, save_as_external_data=True, all_tensors_to_one_file=True,
                      location="weights.raw", size_threshold=0)
            (Path(tmp) / "weights.raw").unlink()
            with self.assertRaisesRegex(ValueError, "self-contained"):
                snapshot(candidate, saved)

    def test_runtime_recovers_fused_down_projection(self):
        _, explicit = fixture()
        folded = fold(explicit)
        x = np.random.default_rng(421).standard_normal((1, 26, 16), dtype=np.float32)
        outputs = []
        with TemporaryDirectory() as tmp:
            for model, op in ((explicit, "MatMulIntegerToFloat"), (folded, "DynamicQuantizeMatMul")):
                restore_standard_ops(model)
                opts = ort.SessionOptions()
                opts.intra_op_num_threads = opts.inter_op_num_threads = 1
                opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                opts.optimized_model_filepath = str(Path(tmp) / (op + ".onnx"))
                opts.log_severity_level = 3
                rt = ort.InferenceSession(model.SerializeToString(), opts, providers=["CPUExecutionProvider"])
                outputs.append(rt.run(None, {"input": x})[0].tobytes())
                graph = onnx.load(opts.optimized_model_filepath).graph
                down, = (n for n in graph.node if n.name.endswith("/down_proj/MatMul_quant"))
                self.assertEqual((down.domain, down.op_type), ("com.microsoft", op))
        self.assertEqual(*outputs)

    def test_reject_taps_and_shared_weights(self):
        for name in ("gate", "upv", "product", "q"):
            with self.subTest(name=name):
                _, model = fixture()
                model.graph.node.append(h.make_node("Identity", [name], ["unknown_use"]))
                with self.assertRaisesRegex(ValueError, "side exit"):
                    fold(model)
        _, model = fixture()
        gate, up, _ = (n for n in model.graph.node if n.op_type == "PairDnnl")
        up.input[1] = gate.input[1]
        with self.assertRaisesRegex(ValueError, "shared weight"):
            fold(model)

    def test_reject_bad_parameters(self):
        for key, value in (("gate_scale", np.ones(32, np.float32)), ("up_scale", np.float32(np.inf)),
                           ("z", np.int8(1)), ("order", np.zeros(32, np.int64))):
            _, model = fixture()
            if key == "order":
                key = plan(model.graph)[0].table
            tensor, = (t for t in model.graph.initializer if t.name == key)
            tensor.CopyFrom(nh.from_array(np.asarray(value), key))
            with self.subTest(key=key), self.assertRaises(ValueError):
                fold(model)

    def test_reject_tampered_serialization(self):
        _, model = fixture()
        for kind in ("node", "producer", "down", "interface"):
            target = fold(model)
            if kind == "node":
                next(n for n in target.graph.node if n.op_type == "Sigmoid").op_type = "Relu"
            elif kind == "interface":
                target.graph.output[0].name = "gate"
            else:
                nodes = [n for n in target.graph.node if n.op_type == "PairDnnl"]
                name = nodes[0 if kind == "producer" else -1].input[1]
                tensor = next(t for t in target.graph.initializer if t.name == name)
                tensor.raw_data = tensor.raw_data[:-1] + bytes([tensor.raw_data[-1] ^ 1])
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                verify(model, target)


if __name__ == "__main__":
    unittest.main()
