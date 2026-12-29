"""Exercise the isolated runtime gate, fitted FlatBuffers and both Lean verdicts."""

import csv
import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path
from unittest.mock import patch

import numpy as np
import onnx
from onnx import TensorProto, helper

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from inspect_onnx import inspect_model
from make_example import make_model
from measure_onnx import differences, isolate, measure
from sweep_tosa import probes
from tosa_graph import tosa_graph


class Measured(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.source = Path(tmp.name) / "input.onnx"
        self.out = Path(tmp.name) / "audit"

    def run_case(self, model, expected, *extra):
        self.source.write_bytes(model.SerializeToString())
        run = subprocess.run([sys.executable, ROOT / "scripts/measure_onnx.py",
                              self.source, self.out, *extra],
                             text=True, capture_output=True, timeout=120)
        self.assertEqual(run.returncode, expected, run.stderr + run.stdout)
        report = json.loads(run.stdout)
        self.assertEqual(json.loads((self.out / "report.json").read_text()), report)
        for key, file in [("source", self.source), ("probe", self.out / "probe.onnx")]:
            self.assertEqual(report[key + "_sha256"], hashlib.sha256(file.read_bytes()).hexdigest())
        with (self.out / "rows.csv").open() as fp:
            rows = [{k: int(v) for k, v in row.items()} for row in csv.DictReader(fp)]
        self.assertEqual([r["x"] for r in rows], list(range(-128, 128)))
        if expected == 0:
            self.assertEqual(report["status"], "measured_fit")
            self.assertTrue(report["kernel_replay"])
            self.assertIsNone(report["runtime_disagreement"])
            self.assertEqual(report["runtime_warnings"], [])
            target = (self.out / "target.tosa").read_bytes()
            self.assertEqual(report["target_sha256"], hashlib.sha256(target).hexdigest())
            self.assertIn("SINGLE_ROUND", (self.out / "target.mlir").read_text())
            for r in rows:
                self.assertEqual(len({r[k] for k in ("reference", "ORT_DISABLE_ALL",
                                                     "ORT_ENABLE_ALL", "tosa")}), 1)
        else:
            self.assertFalse((self.out / "target.tosa").exists())
        return report, rows

    def replay_capture(self, status, fixture=None):
        capture = self.out / "capture.json"
        args = [sys.executable, "-S", ROOT / "scripts/replay_measured.py", capture,
                "--source", self.source, "--probe", self.out / "probe.onnx"]
        if status == 0:
            args += ["--target", self.out / "target.tosa"]
        run = subprocess.run(args, text=True, capture_output=True, timeout=150)
        self.assertEqual(run.returncode, status, run.stderr)
        report = json.loads(run.stdout)
        self.assertTrue(report["kernel_replay"])
        if fixture is not None:
            saved = ROOT / "examples/measured" / fixture
            self.assertEqual(saved.with_suffix(".json").read_bytes(), capture.read_bytes())
            self.assertEqual(saved.with_suffix(".onnx").read_bytes(), self.source.read_bytes())
            if status == 0:
                self.assertEqual(saved.with_suffix(".tosa").read_bytes(),
                                 (self.out / "target.tosa").read_bytes())
        return report

    def reject_edited_proof(self, old, new):
        text = (self.out / "Proof.lean").read_text()
        self.assertIn(old, text)
        proc = subprocess.run(["lake", "env", "lean", "-DwarningAsError=true", "--stdin"],
                              cwd=ROOT, input=text.replace(old, new, 1), text=True,
                              capture_output=True, timeout=60)
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("decide", proc.stdout)

    def test_non_dyadic_third(self):
        model = make_model(0.125, 0.375)
        self.assertEqual(inspect_model(model)["status"], "unsupported")
        report, rows = self.run_case(model, 0)
        self.assertEqual(report["stored_scale_ratio"], "1/3")
        self.assertEqual(report["candidate"], {"multiplier": 1426063361, "shift": 32})
        self.assertEqual(report["reference_vs_exact_ratio_inputs"], [])
        self.assertEqual([r["tosa"] for r in rows], [round(Fraction(x, 3)) for x in range(-128, 128)])
        with self.assertRaises(FileExistsError):
            measure(self.source, self.out)

    def test_inexact_product_changes_two_codes(self):
        model = make_model(0.1, 16)
        self.assertIn("inexact", inspect_model(model)["edges"][0]["unsupported"])
        report, rows = self.run_case(model, 0)
        self.assertEqual(self.replay_capture(0, "fit")["candidate"], report["candidate"])
        self.assertEqual(report["edge"]["input_scale_bits"], "0x3dcccccd")
        self.assertEqual(report["stored_scale_ratio"], "13421773/2147483648")
        self.assertEqual(report["reference_vs_exact_ratio_inputs"], [-80, 80])
        for x in [-80, 80]:
            self.assertEqual(rows[x + 128]["exact_ratio"], x // 80)
            self.assertEqual(rows[x + 128]["tosa"], 0)
        # Replay must detect both a missing discrepancy and a changed table entry.
        self.reject_edited_proof("[-80, 80] := by decide", "[-80] := by decide")
        self.reject_edited_proof("#v[\n  -1,", "#v[\n  -2,")

    def test_conflict_certificate(self):
        report, _ = self.run_case(make_model(0.1, 1), 1)
        self.assertEqual(report["status"], "no_single_rescale")
        self.assertEqual(self.replay_capture(1, "conflict")["conflict_rows"], report["conflict_rows"])
        self.assertTrue(report["kernel_replay"])
        self.assertEqual(len(report["reference_vs_exact_ratio_inputs"]), 14)
        self.assertEqual(report["conflict_rows"], [{"x": -15, "y": -2}, {"x": 5, "y": 0}])
        self.reject_edited_proof("(xs := [-15, 5])", "(xs := [5])")

    def test_runtime_disagreement(self):
        # ReferenceEvaluator 1.20.1 casts rounded values to int32 before clipping.
        # On the pinned Linux x86-64 stack this overflows at x=64.
        report, rows = self.run_case(make_model(2**25, 1), 1)
        self.assertEqual(report["status"], "runtime_disagreement")
        self.assertEqual(report["runtime_disagreement"]["inputs"], list(range(64, 128)))
        first = report["runtime_disagreement"]["first"]
        self.assertEqual((first["x"], first["reference"]), (64, -128))
        self.assertEqual((rows[192]["ORT_DISABLE_ALL"], rows[192]["ORT_ENABLE_ALL"]), (127, 127))
        self.assertFalse(report["kernel_replay"])
        for f in ("table.txt", "Proof.lean", "fit.json"):
            self.assertFalse((self.out / f).exists())

    def test_underflow_warning_blocks_fit_even_on_agreement(self):
        report, _ = self.run_case(make_model(2**-126, 2**126), 1)
        self.assertEqual(report["status"], "runtime_warning")
        self.assertIsNone(report["runtime_disagreement"])
        self.assertTrue(any("underflow" in msg for msg in report["runtime_warnings"]))
        self.assertFalse((self.out / "Proof.lean").exists())

    def test_selected_edge_keeps_shape_attributes_and_offsets(self):
        model = make_model(0.125, 0.375, -17, 9)
        g = model.graph
        for info in [g.input[0], g.output[0]]:
            info.CopyFrom(helper.make_tensor_value_info(info.name, TensorProto.INT8, [1, 3, 4, 5]))
        g.node[-1].attribute.extend([helper.make_attribute("output_dtype", TensorProto.INT8)])
        g.node[0].input[0] = "codes"
        g.node.insert(0, helper.make_node("Identity", ["x"], ["codes"]))
        g.node.extend([helper.make_node("QuantizeLinear", ["f", "input_scale", "iz"], ["other"])])
        g.output.extend([helper.make_tensor_value_info("other", TensorProto.INT8, [1, 3, 4, 5])])
        with self.assertRaisesRegex(ValueError, "--edge"):
            isolate(model, None, 1024)
        report, rows = self.run_case(model, 0, "--edge", "y")
        self.assertEqual(report["edge"]["input"], "codes")
        self.assertEqual(report["edge"]["shape"], [1, 3, 4, 5])
        self.assertEqual((report["frames"], report["positions_per_runtime"]), (10, 600))
        self.assertEqual(self.replay_capture(0)["positions"], 600)
        self.assertIn("tensor<1x3x4x5xi8>", (self.out / "target.mlir").read_text())
        nodes = onnx.load(self.out / "probe.onnx").graph.node
        self.assertEqual([n.op_type for n in nodes], ["DequantizeLinear", "QuantizeLinear"])
        self.assertEqual(nodes[1].attribute[0].name, "output_dtype")
        self.assertEqual([r["tosa"] for r in rows],
                         [round(Fraction(x + 17, 3)) + 9 for x in range(-128, 128)])

    def test_wrong_serialized_target_is_rejected(self):
        self.source.write_bytes(make_model(0.125, 0.375).SerializeToString())
        wrong = tosa_graph([256], [{"multiplier": 1 << 30, "shift": 30,
                                   "input_zero_point": 0, "output_zero_point": 0}], False)
        with patch("measure_onnx.tosa_graph", return_value=wrong):
            report = measure(self.source, self.out)
        self.assertEqual(report["status"], "target_disagreement")
        self.assertEqual(report["target_disagreement"]["first"]["tosa"], -128)
        self.assertTrue(report["kernel_replay"])
        self.assertFalse((self.out / "target.tosa").exists())

    def test_repeated_values_are_checked(self):
        frames = probes([])
        self.assertEqual(frames.shape, (512,))
        bad = frames.copy()
        bad[-1] = -127
        failure = differences(frames, {"reference": frames, "ORT_ENABLE_ALL": bad})
        self.assertEqual(failure["inputs"], [-128])
        self.assertEqual(failure["first"]["frame"], 511)

    def test_unsupported_reference_attributes_not_silently_dropped(self):
        model = make_model(0.125, 0.375)
        model.graph.node[-1].attribute.extend([helper.make_attribute("precision", TensorProto.FLOAT)])
        self.source.write_bytes(model.SerializeToString())
        # The pinned ReferenceEvaluator dispatches this graph to QuantizeLinear_21.
        with self.assertRaisesRegex(ValueError, "reference could not evaluate"):
            measure(self.source, self.out)
        self.assertFalse(self.out.exists())

    def test_unsupported(self):
        dynamic = make_model()
        for tensor in [dynamic.graph.input[0], dynamic.graph.output[0]]:
            tensor.type.tensor_type.shape.dim[0].dim_param = "batch"
        for model in [make_model([1], [3]), make_model(0, 1), make_model(-1, 1),
                      make_model(2**-127, 1), make_model(float("inf"), 1), dynamic]:
            with self.subTest(), self.assertRaises(ValueError):
                isolate(model, None, 512)
        with self.assertRaisesRegex(ValueError, "max-elements"):
            isolate(make_model(), None, 255)


if __name__ == "__main__":
    unittest.main()
