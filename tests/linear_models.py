"""Exercise graph extraction, byte layouts, native runtimes and replay failures."""

import csv
from hashlib import sha256
import itertools
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import onnx
from onnx import helper as H, numpy_helper as N, TensorProto as T
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from linear import analyze, audit, certificate, check_proof
from linear_input import Graph, raw_layer
from linear_recode import pairs

MATRIX = np.array([[-3, 10], [7, 10], [4, 1]], dtype=np.int8)
INPUTS = np.array([[0, 2, 23], [12, 45, 0]], dtype=np.uint8)
BIAS = np.array([5, -7], dtype=np.int32)


def model(operators, inputs, outputs, constants):
    graph = H.make_graph(operators, "g", inputs, outputs, initializer=[
        N.from_array(np.asarray(v), name=k) for k, v in constants.items()])
    return H.make_model(graph, opset_imports=[H.make_opsetid("", 17),
                        H.make_opsetid("com.microsoft", 1)], ir_version=9)


def fixture(kind, *, alpha=1.0, bias=BIAS, bz=np.int8(-3), b_scale=np.float32(0.5)):
    gemm = kind == "QGemm"
    options = {}
    constants = {"az": np.uint8(5), "b": MATRIX.T if gemm else MATRIX, "bz": bz}
    if kind == "MatMulInteger":
        args = ["a", "b", "az", "bz"]
        out = T.INT32
    else:
        constants.update(sa=np.float32(0.5), sb=b_scale, sy=np.float32(2), zy=np.uint8(4))
        args = ["a", "sa", "az", "b", "sb", "bz"]
        if gemm:
            options = dict(domain="com.microsoft", transB=1, alpha=alpha)
            constants["c"] = bias
            args += ["c"]
        args += ["sy", "zy"]
        out = T.UINT8
    node = H.make_node(kind, args, ["y"], name="int_dot", **options)
    return model([node], [H.make_tensor_value_info("a", T.UINT8, [2, 3])],
                 [H.make_tensor_value_info("y", out, [2, 2])], constants)


def run_cpu(net, feeds):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    return ort.InferenceSession(net.SerializeToString(), options,
                                providers=["CPUExecutionProvider"]).run(None, feeds)


class Linear(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.source = self.root / "input"
        self.out = self.root / "audit"

    def invoke(self, mode, expected, *extra):
        run = subprocess.run([sys.executable, ROOT / "scripts/linear.py", mode,
                              self.source, self.out, *extra], timeout=120, text=True, capture_output=True)
        self.assertEqual(run.returncode, expected, run.stderr + run.stdout)
        if expected == 2:
            return run.stderr
        digest = json.loads(run.stdout)
        report = json.loads((self.out / "report.json").read_bytes())
        self.assertEqual(digest["status"], report["status"])
        self.assertEqual(report["source_sha256"], sha256(self.source.read_bytes()).hexdigest())
        return report

    def table(self, record, directory=None):
        with ((directory or self.out) / record["columns"]).open() as stream:
            return [{k: int(v) for k, v in row.items()} for row in csv.DictReader(stream)]

    def test_actual_operators(self):
        exact = (INPUTS.astype(np.int64) - 5) @ (MATRIX.astype(np.int64) + 3)
        for kind in ("QGemm", "MatMulInteger", "QLinearMatMul"):
            net = fixture(kind)
            ctx = self.root / kind
            self.source.write_bytes(net.SerializeToString())
            report = audit(self.source, ctx, dict(mode="onnx", all=False, node="int_dot", output=None))
            self.assertEqual(report["status"], "proved")
            r, = report["layers"]
            self.assertEqual(r["weight_sha256"], sha256(MATRIX.tobytes()).hexdigest())
            self.assertEqual((r["k"], r["n"]), MATRIX.shape)
            table = self.table(r, ctx)
            adjusted = INPUTS.astype(np.int64) @ MATRIX + 3 * INPUTS.sum(axis=1, dtype=np.int64)[:, None]
            folded = adjusted + [c["folded_bias_min"] for c in table]
            self.assertTrue(np.array_equal(folded, exact + (BIAS if kind == "QGemm" else 0)))
            want = folded if kind == "MatMulInteger" else np.clip(np.rint(folded / 8) + 4, 0, 255)
            got, = run_cpu(net, {"a": INPUTS})
            np.testing.assert_array_equal(got, want)

    def test_mixed_dynamic_graph(self):
        # One static weight matrix and one dynamic batched product.
        inputs = [H.make_tensor_value_info("x", T.FLOAT, ["m", 3]),
                  H.make_tensor_value_info("q", T.UINT8, [1, 2, "k"]),
                  H.make_tensor_value_info("r", T.UINT8, [1, "k", "n"]),
                  H.make_tensor_value_info("r0", T.UINT8, [])]
        outputs = [H.make_tensor_value_info("y", T.INT32, ["m", 2]),
                   H.make_tensor_value_info("z", T.INT32, [1, 2, "n"]),
                   H.make_tensor_value_info("a", T.UINT8, ["m", 3]),
                   H.make_tensor_value_info("az", T.UINT8, [])]
        graph = model([
            H.make_node("DynamicQuantizeLinear", ["x"], ["a", "sa", "az"]),
            H.make_node("MatMulInteger", ["a", "b", "az", "bz"], ["y"], name="projection"),
            H.make_node("MatMulInteger", ["q", "r", "", "r0"], ["z"], name="attention")
        ], inputs, outputs, dict(b=MATRIX, bz=np.zeros(2, np.int8)))
        self.source.write_bytes(graph.SerializeToString())
        self.assertIn("--max-k", self.invoke("onnx", 2, "--all"))
        report = self.invoke("onnx", 0, "--all", "--max-k", "2")
        static, runtime = report["layers"]
        self.assertEqual((static["max_k"], static["az_range"]), (3, [0, 255]))
        self.assertEqual((runtime["k"], runtime["max_k"], runtime["n"]), (None, 2, None))
        self.assertEqual((runtime["az_range"], runtime["bz_range"]), ([0, 0], [0, 255]))
        self.assertNotIn("columns", runtime)
        q = np.array([[[2, 51], [3, 12]]], dtype=np.uint8)
        r = np.array([[[3, 30], [1, 40]]], dtype=np.uint8)
        y, z, a, az = run_cpu(graph, dict(x=INPUTS.astype(np.float32) - 12, q=q, r=r, r0=np.array(2, np.uint8)))
        np.testing.assert_array_equal(y, (a.astype(np.int64) - int(az)) @ MATRIX)
        np.testing.assert_array_equal(z, q.astype(np.int64) @ (r.astype(np.int64) - 2))

    def test_unsigned_b_per_column_and_default_zero(self):
        matrix = np.array([[11, 200], [17, 122], [90, 0]], dtype=np.uint8)
        net = model([H.make_node("MatMulInteger", ["a", "b", "", "bz"], ["out"])],
                    [H.make_tensor_value_info("a", T.INT8, [2, 3])],
                    [H.make_tensor_value_info("out", T.INT32, [2, 2])],
                    dict(b=matrix, bz=np.array([10, 203], np.uint8)))
        self.source.write_bytes(net.SerializeToString())
        r, = self.invoke("onnx", 0, "--output", "out")["layers"]
        self.assertEqual(r["bz_range"], [10, 203])
        self.assertEqual(r["az_range"], [0, 0])
        self.assertEqual([c["centered_sum"] for c in self.table(r)], [88, -287])

    def test_overridable_initializer(self):
        net = fixture("MatMulInteger")
        net.graph.input.extend([H.make_tensor_value_info("b", T.INT8, [3, 2]),
                                H.make_tensor_value_info("bz", T.INT8, [])])
        layer, = Graph(net.SerializeToString()).select(node="int_dot")
        self.assertIsNone(layer.weights)
        self.assertEqual(layer.bz_range, [-128, 127])

    def test_reject_incompatible_shapes_and_bias_units(self):
        for net in [fixture("QGemm", alpha=2.0), fixture("QGemm", bias=BIAS.astype(np.float32)),
                    fixture("QGemm", bias=np.zeros((2, 1), np.int32)),
                    fixture("QGemm", bz=np.zeros(3, np.int8)),
                    fixture("QGemm", bz=np.uint8(1)),
                    fixture("QLinearMatMul", bz=np.array([0, 0], np.int8)),
                    fixture("QGemm", b_scale=np.float32(0))]:
            with self.assertRaises(ValueError):
                list(Graph(net.SerializeToString()).select(all=True))

    def test_raw_all_signedness_and_corners(self):
        rng = np.random.default_rng(3811)
        for a, b in itertools.product(("u8", "s8"), repeat=2):
            limits = {"u8": (0, 255), "s8": (-128, 127)}
            lo, hi = limits[a]
            bl, bh = limits[b]
            weights = rng.integers(bl, bh, size=(6, 3), dtype=np.int64, endpoint=True)
            (self.root / "w").write_bytes(weights.astype(np.uint8 if b == "u8" else np.int8).tobytes())
            spec = dict(k=6, n=3, activation=a, weight=b, weights="w", az=None,
                        bz=[bl, 1, bh], bias=[0, 3, -2])
            layer = raw_layer(json.dumps(spec), self.root)
            record = analyze(layer, self.root)
            table = self.table(record, self.root)
            for j, row in enumerate(table):
                values = [sum((x[i] - z) * (weights[i, j] - spec["bz"][j]) for i in range(6))
                          + spec["bias"][j] for x in itertools.product((lo, hi), repeat=6)
                          for z in (lo, hi)]
                self.assertEqual((row["output_min"], row["output_max"]), (min(values), max(values)))
                self.assertTrue(-record["limit"] + row["bias"] <= min(values)
                                <= max(values) <= record["limit"] + row["bias"])

    def test_tampering_and_replay(self):
        self.source.write_bytes(fixture("MatMulInteger").SerializeToString())
        report = self.invoke("onnx", 0, "--node", "int_dot")
        record, = report["layers"]
        self.invoke("verify", 0)
        self.assertIn("new evidence", self.invoke("onnx", 2, "--all"))
        altered = {**record, "limit": record["limit"] - 1}
        with self.assertRaisesRegex(ValueError, "Lean rejected"):
            check_proof(self.root, certificate([altered]))
        file = self.out / record["columns"]
        file.write_text("0\n")
        self.assertIn("replay mismatch", self.invoke("verify", 2))

    def test_unsigned_packed_columns_and_odd_width(self):
        k, n = 211, 7
        weights = np.random.default_rng(627).integers(0, 256, size=(k, n), dtype=np.uint8)
        (self.root / "w").write_bytes(weights.tobytes())
        bias = [30, -50, 80, 0, 0, -1, 2]
        bz = [0, 255, 128, 178, 25, 254, 16]
        self.source.write_text(json.dumps(dict(k=k, n=n, activation="s8", weight="u8",
                                                weights="w", az=None, bz=bz, bias=bias)))
        report = self.invoke("raw", 0, "--bind-columns")
        self.assertEqual(report["binding"]["columns"], n)
        p = report["layers"][0]["pack"]
        self.assertEqual(p["width"], 8)
        table = self.out / p["files"]["table"]["path"]
        native = np.fromfile(table, dtype="<i4").reshape(4, -1).T.ravel()[:n]
        np.testing.assert_array_equal(native, (weights.astype(np.int64) - bz).sum(axis=0))
        self.invoke("verify", 0, "--nanoda")
        corrupt = bytearray(table.read_bytes())
        corrupt[2] ^= 1
        table.write_bytes(corrupt)
        with self.assertRaisesRegex(ValueError, "Lean rejected"):
            check_proof(self.out, (self.out / "Packed.lean").read_text(), "Packed")
        self.assertIn("replay mismatch", self.invoke("verify", 2))

    def test_bound_signed_matrix_with_transpose(self):
        net = fixture("QGemm", bz=np.array([-128, 127], np.int8))
        self.source.write_bytes(net.SerializeToString())
        r, = self.invoke("onnx", 0, "--all", "--bind-columns")["layers"]
        inputs = r["pack"]["files"]
        raw = np.fromfile(self.out / inputs["weights"]["path"], np.int8)
        np.testing.assert_array_equal(raw.reshape(3, -1)[:, :2], MATRIX)
        w = self.out / inputs["weights"]["path"]
        w.write_bytes(w.read_bytes()[:-1])
        with self.assertRaisesRegex(ValueError, "unexpected size"):
            check_proof(self.out, (self.out / "Packed.lean").read_text(), "Packed")

    def test_shape_bound_exhausted(self):
        (self.root / "w").write_bytes(bytes([255]) * 33026)
        self.source.write_text(json.dumps(dict(k=33026, n=1, activation="u8", weight="u8",
                                                weights="w", az=0, bz=0, bias=0)))
        r, = self.invoke("raw", 1)["layers"]
        self.assertGreater(r["limit"], 2**31 - 1)
        self.assertNotIn("theorem checked", (self.out / "Proof.lean").read_text())

    def test_integer_output_profiles(self):
        net = fixture("QLinearMatMul", bz=np.zeros(2, np.int8), b_scale=np.array([0.25, 0.125], np.float32))
        self.source.write_bytes(net.SerializeToString())
        r, = self.invoke("onnx", 0, "--all", "--integer-output")["layers"]
        profiles = r["scale"]["profiles"]
        self.assertEqual([p["denominator"] for p in profiles], [16, 32])
        self.assertEqual(r["scale"]["zero"], 4)
        got, = run_cpu(net, {"a": INPUTS})
        dot = (INPUTS.astype(np.int64) - 5) @ MATRIX
        np.testing.assert_array_equal(got, np.clip(np.rint(dot / [16, 32]) + 4, 0, 255))
        changed = (self.out / "Scale.lean").read_text().replace(", 16, 1073741824,", ", 17, 1073741824,")
        with self.assertRaisesRegex(ValueError, "Lean rejected"):
            check_proof(self.root, changed, "Scale")

    def test_no_implicit_scale_claim(self):
        net = fixture("QGemm")
        t = next(v for v in net.graph.initializer if v.name == "sy")
        t.CopyFrom(N.from_array(np.array(0.375, np.float32), name="sy"))
        self.source.write_bytes(net.SerializeToString())
        self.assertIn("non-dyadic", self.invoke("onnx", 2, "--all", "--integer-output"))
        r, = self.invoke("onnx", 0, "--all")["layers"]
        self.assertNotIn("scale", r)
        self.assertFalse((self.out / "Scale.lean").exists())

    def test_raw_scale_domain(self):
        (self.root / "w").write_bytes(bytes([1, 2]))
        self.source.write_text(json.dumps(dict(k=1, n=2, activation="u8", weight="u8",
                                                weights="w", az=0, bz=0, bias=0)))
        self.assertIn("TOSA input bound", self.invoke("raw", 2, "--ratio", "65536", "1", "s8", "0"))
        r, = self.invoke("raw", 0, "--ratio", "1", "2", "s8", "-128")["layers"]
        self.assertEqual(r["scale"]["profiles"][0]["shift"], 31)
        self.assertEqual(r["scale"]["zero"], -128)

    def test_reject_ambiguous_raw(self):
        spec = dict(k=2, n=2, activation="s8", weight="u8", weights="w", az=-1, bz=0, bias=0)
        (self.root / "w").write_bytes(bytes(4))
        for update in (dict(k=3), dict(az=False), dict(bz=[0]), dict(az=200), dict(bz=-1),
                       dict(bias=2**31), dict(bais=2), dict(weights="../w")):
            with self.assertRaises(ValueError):
                raw_layer(json.dumps({**spec, **update}), self.root)
        with self.assertRaises(ValueError):
            raw_layer(json.dumps(spec)[:-1] + ', "k": 2}', self.root)


class Recode(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root / "comparison"
        self.a = self.root / "source.onnx"
        self.b = self.root / "target.onnx"
        self.source = fixture("MatMulInteger")
        self.target = fixture("MatMulInteger")
        for tensor in self.target.graph.initializer:
            if tensor.name in ("b", "bz"):
                unsigned = (N.to_array(tensor).astype(np.int16) + 128).astype(np.uint8)
                tensor.CopyFrom(N.from_array(unsigned, name="new_" + tensor.name))
        self.target.graph.node[0].input[1] = "new_b"
        self.target.graph.node[0].input[3] = "new_bz"

    def compare(self, expected=0, *extra):
        self.a.write_bytes(self.source.SerializeToString())
        self.b.write_bytes(self.target.SerializeToString())
        run = subprocess.run([sys.executable, ROOT / "scripts/linear_recode.py", self.a,
                              self.b, self.out, *extra], timeout=120, text=True, capture_output=True)
        self.assertEqual(run.returncode, expected, run.stderr + run.stdout)
        if expected == 2:
            return run.stderr
        report = json.loads((self.out / "report.json").read_bytes())
        self.assertEqual(report["target_sha256"], sha256(self.b.read_bytes()).hexdigest())
        return json.loads(run.stdout)

    def test_affine_source_and_native_runtime(self):
        expected, = run_cpu(self.source, {"a": INPUTS})
        actual, = run_cpu(self.target, {"a": INPUTS})
        np.testing.assert_array_equal(expected, actual)
        self.assertEqual(self.compare(), {"status": "proved", "weights": 6, "zero_points": 1, "layers": 1})
        self.assertEqual(self.compare(0, "--verify")["layers"], 1)
        # Altered bytes on disk must be detected even if the supplied Lean text is replaced.
        (self.out / "Recode.lean").write_text("import Std")
        self.assertIn("replay mismatch", self.compare(2, "--verify"))

    def test_code_mismatch_has_a_kernel_witness(self):
        t = next(v for v in self.target.graph.initializer if v.name == "new_b")
        t.raw_data = t.raw_data[:-1] + bytes([130])
        result = self.compare(1)
        self.assertEqual(result["mismatch"], {"index": 0, "buffer": "B", "offset": 5,
                                              "source": 1, "target": 130, "expected": 129})

    def test_zp_mismatch_has_a_kernel_witness(self):
        t = next(v for v in self.target.graph.initializer if v.name == "new_bz")
        t.raw_data = bytes([126])
        result = self.compare(1, "--nanoda")
        self.assertEqual(result["mismatch"]["buffer"], "Z")
        self.assertEqual(result["nanoda"][0]["root"], "LinearRecode.checked")

    def test_graph_context_must_be_unchanged(self):
        t = next(v for v in self.target.graph.initializer if v.name == "az")
        t.raw_data = bytes([6])
        with self.assertRaisesRegex(ValueError, "changed outside"):
            list(pairs(self.source.SerializeToString(), self.target.SerializeToString()))

    def test_vector_zero_points_and_activation_shape(self):
        t = next(v for v in self.target.graph.initializer if v.name == "new_bz")
        t.CopyFrom(N.from_array(np.array([125, 125], np.uint8), name=t.name))
        with self.assertRaisesRegex(ValueError, "zero point shape"):
            list(pairs(self.source.SerializeToString(), self.target.SerializeToString()))
        old = next(v for v in self.source.graph.initializer if v.name == "bz")
        old.CopyFrom(N.from_array(np.array([-3, -3], np.int8), name=old.name))
        self.assertEqual(self.compare()["zero_points"], 2)


if __name__ == "__main__":
    unittest.main()
