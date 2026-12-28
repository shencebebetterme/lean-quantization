"""End-to-end ONNX profile extraction, rejection paths and Lean certificate replay."""

import json
import subprocess
import sys
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path

import numpy as np
from onnx import TensorProto, helper

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from inspect_onnx import inspect_model, is_exact_normal, parameters  # noqa: E402
from make_example import make_model  # noqa: E402


class Profiles(unittest.TestCase):
    def test_binary32(self):
        self.assertTrue(is_exact_normal(Fraction(0)))
        self.assertTrue(is_exact_normal(Fraction(1, 1 << 126)))
        self.assertTrue(is_exact_normal(Fraction((2**24 - 1) * (1 << 104))))
        self.assertFalse(is_exact_normal(Fraction(-1, 1 << 127)))
        self.assertFalse(is_exact_normal(Fraction(1 << 128)))
        self.assertFalse(is_exact_normal(Fraction(1, 3)))
        self.assertFalse(is_exact_normal(Fraction((1 << 24) + 1)))
        self.assertEqual(parameters(3.0, 6.0, -128, 0), (1 << 30, 31, -128, 0))

    def test_reject_unrepresentable(self):
        # Non-dyadic, inexact multiply, subnormal, overflow, outside shift range and invalid.
        scales = [(1.0, 3.0), (float(np.float32(0.1)), 1.0), (2.0**-127, 1.0),
                  (2.0**127, 2.0**127), (2.0**-63, 1.0), (1.0, 0.0),
                  (float("nan"), 1.0), (-1.0, 1.0), (float("inf"), 1.0)]
        for a, b in scales:
            with self.subTest(a=a, b=b), self.assertRaises(ValueError):
                parameters(a, b, 0, 0)

    def test_reject_graph_parameters(self):
        models = [
            make_model(1, 3), make_model(2**24, 1),
            make_model([1, 2], [2, 2], [1, 0], [0, 0]),
            make_model([1, 2], [2, 2], [0, 0], [0, 1]),
        ]
        dynamic = make_model()
        dynamic.graph.input.extend([helper.make_tensor_value_info("iz", TensorProto.INT8, [])])
        models.append(dynamic)
        precision = make_model()
        precision.graph.node[-1].attribute.extend([helper.make_attribute("precision", TensorProto.FLOAT16)])
        models.append(precision)
        axis = make_model([1] * 256, [2] * 256, axis=0)
        models.append(axis)
        for model in models:
            report = inspect_model(model)
            self.assertEqual(report["status"], "unsupported")
            self.assertIn("unsupported", report["edges"][0])

    def test_reject_opset_and_missing_edges(self):
        model = make_model()
        model.opset_import[0].version = 22
        with self.assertRaisesRegex(ValueError, "opset 23"):
            inspect_model(model)
        model = make_model()
        model.graph.node.pop()
        model.graph.node.extend([helper.make_node("Identity", ["x"], ["y"])])
        with self.assertRaisesRegex(ValueError, "no direct"):
            inspect_model(model)

    def test_constant_node(self):
        model = make_model()
        value = model.graph.initializer.pop()
        model.graph.node.insert(0, helper.make_node("Constant", [], [value.name], value=value))
        self.assertEqual(inspect_model(model)["edges"][0]["channels"][0]["mismatches"], 64)

    def test_cli_and_proof(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            for kind, expected in [("half", 1), ("identity", 0), ("channels", 1), ("third", 2)]:
                model = Path(tmpdir) / f"{kind}.onnx"
                cert = model.with_suffix(".lean")
                subprocess.run([sys.executable, ROOT / "scripts/make_example.py", model, "--kind", kind],
                               check=True, stdout=subprocess.DEVNULL)
                run = subprocess.run(
                    [sys.executable, ROOT / "scripts/inspect_onnx.py", model, "--emit-lean", cert],
                    capture_output=True, text=True,
                )
                self.assertEqual(run.returncode, expected, run.stderr + run.stdout)
                report = json.loads(run.stdout)
                self.assertEqual(report["status"], ["equivalent", "mismatch", "unsupported"][expected])
                self.assertEqual(cert.exists(), expected != 2)
                if cert.exists():
                    subprocess.run(["lake", "env", "lean", "-DwarningAsError=true", cert],
                                   check=True, cwd=ROOT)
                if kind == "channels":
                    channels = report["edges"][0]["channels"]
                    self.assertEqual(len(channels), 6)
                    self.assertEqual(sum(c["mismatches"] for c in channels), 171)


if __name__ == "__main__":
    unittest.main()
