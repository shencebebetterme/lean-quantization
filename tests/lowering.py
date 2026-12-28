"""Validation for TOSA artifact selection, shape preservation and proof replay."""

import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path

import numpy as np
from onnx import TensorProto, helper
from onnx.reference import ReferenceEvaluator
from tosa_tools import tosa_reference_model as reference_model

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from inspect_onnx import inspect_model, lean_certificate, mask_plan  # noqa: E402
from lower_onnx import emit  # noqa: E402
from make_example import make_model  # noqa: E402


class Lowering(unittest.TestCase):
    def test_checked_in_example(self):
        with tempfile.TemporaryDirectory() as tmp:
            model, bundle = Path(tmp) / "half.onnx", Path(tmp) / "target"
            model.write_bytes(make_model().SerializeToString())
            emit(model, bundle, try_fit=True)
            for generated, sample in [("edge_0.mlir", "half.mlir"), ("Proof.lean", "Half.lean")]:
                actual = (bundle / generated).read_text(encoding="utf-8").strip()
                expected = (ROOT / "examples/tosa" / sample).read_text(encoding="utf-8").strip()
                self.assertEqual(actual, expected)

    def test_one_operation_after_retuning(self):
        model = make_model([3, 256, 1], [256, 256, 256])
        x = np.repeat(np.arange(-128, 128, dtype=np.int8)[:, None], 3, axis=1)
        expected = ReferenceEvaluator(model).run(None, {"x": x})[0]
        with tempfile.TemporaryDirectory() as tmp:
            source, output = Path(tmp) / "retune.onnx", Path(tmp) / "out"
            source.write_bytes(model.SerializeToString())
            report = emit(source, output, try_fit=True)
            edge = report["edges"][0]
            self.assertEqual(edge["lowering"], "retuned_rescale")
            self.assertEqual(edge["channels"][0]["retuned"], {"multiplier": 1610612737, "shift": 37})
            self.assertEqual(edge["channels"][0]["mismatch_inputs"], [-128])
            self.assertNotIn("retuned", edge["channels"][1])
            self.assertNotIn("tosa.bitwise_and", (output / "edge_0.mlir").read_text(encoding="utf-8"))
            self.assertIn("Fit.Solution", (output / "Proof.lean").read_text(encoding="utf-8"))
            result, status = reference_model.run((output / "edge_0.tosa").read_bytes(), [x])
            self.assertEqual(status, reference_model.GraphStatus.TOSA_VALID)
            np.testing.assert_array_equal(result[0], expected, strict=True)

    def test_shape_and_fanout(self):
        # Two Q consumers of a shared DQ, one repaired, one exact identity.
        shape = [1, 16, 16, 6]
        model = make_model([1, 2, 3, 0.5, 1.5, 0.0078125], [2] * 6, 13, -4)
        graph = model.graph
        for tensor in [graph.input[0], graph.output[0]]:
            tensor.CopyFrom(helper.make_tensor_value_info(tensor.name, TensorProto.INT8, shape))
        graph.node.extend([helper.make_node("QuantizeLinear", ["f", "input_scale", "iz"],
                                            ["identity"], axis=-1)])
        graph.output.extend([helper.make_tensor_value_info("identity", TensorProto.INT8, shape)])
        x = np.repeat(np.arange(-128, 128, dtype=np.int8), 6).reshape(shape)
        expected = ReferenceEvaluator(model).run(None, {"x": x})
        with tempfile.TemporaryDirectory() as tmp:
            model_path = Path(tmp) / "source.onnx"
            model_path.write_bytes(model.SerializeToString())
            output = Path(tmp) / "bundle"
            result = emit(model_path, output)
            manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(result, manifest)
            self.assertEqual(result["source_sha256"], hashlib.sha256(model_path.read_bytes()).hexdigest())
            self.assertEqual([e["lowering"] for e in result["edges"]], ["input_mask_repair", "direct_rescale"])
            for edge, target in zip(result["edges"], expected, strict=True):
                path = output / edge["target_name"]
                data = path.read_bytes()
                self.assertEqual(hashlib.sha256(data).hexdigest(), edge["target_sha256"])
                text = path.with_suffix(".mlir").read_text(encoding="utf-8")
                self.assertIn("tensor<1x16x16x6xi8>", text)
                self.assertIn("profiles = [pro_int]", text)
                self.assertEqual("tosa.bitwise_and" in text, edge["lowering"] == "input_mask_repair")
                values, status = reference_model.run(data, [x])
                self.assertEqual(status, reference_model.GraphStatus.TOSA_VALID)
                np.testing.assert_array_equal(values[0], target, strict=True)
            with self.assertRaises(FileExistsError):
                emit(model_path, output)

    def test_no_partial_artifacts(self):
        dynamic = make_model()
        for tensor in [dynamic.graph.input[0], dynamic.graph.output[0]]:
            tensor.type.tensor_type.shape.dim[0].dim_param = "batch"
        with tempfile.TemporaryDirectory() as tmp:
            path, output = Path(tmp) / "model.onnx", Path(tmp) / "bundle"
            for model in [dynamic, make_model(1, 3)]:
                path.write_bytes(model.SerializeToString())
                with self.assertRaises(ValueError):
                    emit(path, output)
                self.assertFalse(output.exists())

    def test_mutated_mask_cannot_replay(self):
        report = inspect_model(make_model())
        report["edges"][0]["channels"][0]["repair"]["residue"] = 2
        with tempfile.TemporaryDirectory() as tmp:
            script = Path(tmp) / "Mutated.lean"
            script.write_text(lean_certificate(report), encoding="utf-8")
            run = subprocess.run(["lake", "env", "lean", script], cwd=ROOT, text=True, capture_output=True)
            self.assertNotEqual(run.returncode, 0)
            self.assertIn("MaskPlan", run.stdout + run.stderr)

    def test_compact_detector(self):
        for s in range(0, 12):
            for m in (1, 3, 5, 7):
                for iz in (-128, -1, 0, 127):
                    plan = mask_plan((m, s, iz, 0))
                    self.assertLessEqual(plan["width"], 9)
                    for x in range(-128, 128):
                        n = (x - iz) * m
                        oracle = round(Fraction(n, 1 << s)) != (2 * n + (1 << s)) // (2 << s)
                        self.assertEqual((x & plan["mask"]) == plan["residue"], oracle)


if __name__ == "__main__":
    unittest.main()
