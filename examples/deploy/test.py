"""Exercise real ONNX serialization, ORT execution and Lean byte checks on tiny models."""
from pathlib import Path
import tempfile
import unittest

import numpy as np
import onnx
from onnx import TensorProto as T, helper as h, numpy_helper as nh
import onnxruntime as ort

from check import Decoder
from chain import check as check_chain
from certify import obstruction, verify_target
from tensors import inspect, profile
from assets import fetch, digest, write_json


def graph(directory, *, external=True):
    # Two projections share an activation. A separate branch can stay signed.
    nodes, tensors, inputs, outputs, matrices = [], [], [], [], []
    for idx in range(2):
        name = f"x{idx}"
        inputs.append(h.make_tensor_value_info(name, T.FLOAT, [2, 4]))
        nodes.append(h.make_node("DynamicQuantizeLinear", [name],
                                 [f"q{idx}", f"s{idx}", f"z{idx}"]))
    for i, (idx, column) in enumerate([(0, [127, 127, -64, 1]), (0, [-128, -1, 0, 0]),
                                       (1, [0, 32, -128, 0])]):
        w = np.tile(np.array(column, dtype="i1")[:, None], (1, 16))
        matrices.append(w.astype(np.int32))
        z = np.zeros(16 if i == 1 else (), dtype="i1")
        tensors.extend([nh.from_array(w, f"w{i}"), nh.from_array(z, f"b{i}")])
        nodes.append(h.make_node("MatMulInteger", [f"q{idx}", f"w{i}", f"z{idx}", f"b{i}"],
                                 [f"y{i}"]))
        outputs.append(h.make_tensor_value_info(f"y{i}", T.INT32, [2, 16]))
    model = h.make_model(h.make_graph(nodes, "projection", inputs, outputs, tensors),
                         opset_imports=[h.make_opsetid("", 14)], ir_version=9)
    path = directory/"source.onnx"
    if external:
        onnx.save(model, path, save_as_external_data=True, size_threshold=0,
                  all_tensors_to_one_file=True, location="weights.bin")
    else:
        onnx.save(model, path)
    return path, matrices


def order(path, ids=(2, 3), table=(0, 3, 2, 1)):
    plan = path.parent/"orders.json"
    write_json(plan, dict(model_sha256=digest(path), groups=[dict(indices=ids, order=table)]))
    return plan


class Tests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.d = Path(tmp.name)

    def execute(self, dest, matrices):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        s = ort.InferenceSession(str(dest/"model.onnx"), sess_options=opts,
                                 providers=["CPUExecutionProvider"])
        x = np.array([[255, 255, 1, 0], [64, 0, 16, 243]], "f4")
        y = x[:, ::-1].copy()
        result = s.run(None, {"x0": x, "x1": y})
        for value, a, b in zip(result, (x, x, y), matrices, strict=True):
            np.testing.assert_array_equal(value, a.astype("i4") @ b)

    def test_repair(self):
        for external in [True, False]:
            with self.subTest(external=external):
                sub = self.d/str(external)
                sub.mkdir()
                path, weights = graph(sub, external=external)
                decoder = Decoder(path, require_all=True)
                self.assertEqual(decoder.snapshot()["widths"][4]["unsafe"], 32)
                with self.assertRaisesRegex(ValueError, "qorder"):
                    decoder.direct()
                with self.assertRaisesRegex(ValueError, "qorder"):
                    decoder.repair(sub/"bad", "direct")
                self.assertFalse((sub/"bad").exists())
                for name in ("recode", "auto", "order", "hybrid"):
                    dest = sub/name
                    plan = order(path, (2, 3, 4) if name == "order" else (2, 3)) \
                        if name in {"order", "hybrid"} else None
                    record = decoder.repair(dest, name, plan)
                    self.assertEqual(record, decoder.verify(dest, name, plan))
                    checked = check_chain(path, dest/"model.onnx")
                    self.assertEqual(checked["proof"]["weights"], 192)
                    self.assertEqual(checked["proof"]["zero_points"], 18)
                    self.assertEqual(checked["proof"]["signed"],
                                     dict(auto=1, order=3, hybrid=2, recode=0)[name])
                    self.execute(dest, weights)

                    moved = [r["moved"] for r in record["proof"]["tables"]]
                    expected = {"auto": [0], "recode": [], "order": [2], "hybrid": [2]}
                    self.assertEqual(moved, expected[name])
                    with self.assertRaisesRegex(ValueError, "already exists"):
                        decoder.repair(dest, name, plan)
                    (dest/"report.json").unlink()
                    # Verify independently of any report furnished by the producer.
                    self.assertEqual(record, decoder.verify(dest, name, plan))

    def test_wrong_table(self):
        path, _ = graph(self.d)
        guard = Decoder(path)
        for plan in [[(2,), (0, 3, 2, 1)], [(2, 3), (1, 1, 0, 0)],
                     [(2, 3), (0, 1, 2, 3)], [(2, 3, 9), (0, 1, 2, 3)]]:
            with self.assertRaises(ValueError):
                guard.repair(self.d/"bad", "hybrid", order(path, *plan))
            self.assertFalse((self.d/"bad").exists())
        with self.assertRaisesRegex(ValueError, "missing activation"):
            guard.repair(self.d/"bad", "order", order(path))

    def test_tamper(self):
        path, _ = graph(self.d)
        guard = Decoder(path)
        dest = self.d/"out"
        guard.repair(dest)
        w = dest/"weights.bin"
        before = w.read_bytes()
        for offset in (0, 64, -1):
            after = bytearray(before)
            after[offset] ^= 1
            w.write_bytes(after)
            with self.assertRaisesRegex(ValueError, "differs"):
                guard.verify(dest)
            with self.assertRaisesRegex(ValueError, "qserve rejected"):
                check_chain(path, dest/"model.onnx")
            with self.assertRaises(ValueError):
                verify_target(guard.model, guard.weights, guard.groups, dest/"model.onnx")
        w.write_bytes(before)
        m = onnx.load(dest/"model.onnx", load_external_data=False)
        m.graph.node[0].input[0] = "x1"
        (dest/"model.onnx").write_bytes(m.SerializeToString())
        with self.assertRaisesRegex(ValueError, "differs"):
            guard.verify(dest)

    def test_invalid_ranges(self):
        path, _ = graph(self.d)
        for field, value in [("offset", "0"), ("offset", "-2"), ("length", "1"),
                             ("offset", "0x10"), ("location", "../data.bin")]:
            with self.subTest(field=field, value=value):
                m = onnx.load(path, load_external_data=False)
                keys = {a.key: a for a in m.graph.initializer[2].external_data}
                keys[field].value = value
                altered = self.d/"bad.onnx"
                altered.write_bytes(m.SerializeToString())
                with self.assertRaises(ValueError):
                    inspect(altered)
        data = self.d/"weights.bin"
        data.rename(self.d/"moved")
        data.symlink_to(self.d/"moved")
        with self.assertRaisesRegex(ValueError, "regular"):
            Decoder(path)

    def test_changed_context(self):
        path, _ = graph(self.d, external=False)
        dest = self.d/"order"
        Decoder(path).repair(dest, "order", order(path, (2, 3, 4)))
        candidate = dest/"model.onnx"
        for mode in ["activation", "operation", "gather", "other_tensor", "signature"]:
            model = onnx.load(candidate)
            private = next(n for n in model.graph.node if n.op_type == "Gather")
            if mode == "activation":
                private.input[0] = "q1"
            elif mode == "operation":
                model.graph.node[0].input[0] = "x1"
            elif mode == "gather":
                private.attribute[0].i = 0
            elif mode == "other_tensor":
                model.graph.initializer.append(nh.from_array(np.arange(4), "unexpected"))
            else:
                model.graph.output[0].type.tensor_type.shape.dim[0].dim_value = 3
            changed = dest/"changed.onnx"
            changed.write_bytes(model.SerializeToString())
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                check_chain(path, changed)

    def test_wrong_inputs(self):
        path, _ = graph(self.d, external=False)
        for mode in ("shared", "other_zero", "bad_zero", "rank"):
            m, spans = inspect(path)
            if mode == "shared":
                m.graph.node[3].input[1] = "w0"
            elif mode == "other_zero":
                m.graph.node[3].input[2] = "z1"
            elif mode == "bad_zero":
                m.graph.initializer[1].raw_data = b"\1"
            else:
                del m.graph.initializer[0].dims[:]
                m.graph.initializer[0].dims.extend([1, 4, 16])
            with self.assertRaises(ValueError):
                profile(m, spans)

    def test_certificate_scope(self):
        w = np.array([[127, -128], [127, 0], [0, -128], [2, 0]], "i1")
        records = obstruction([w[:, :1], w[:, 1:]], 0)
        self.assertEqual(len(records), 24)
        self.assertEqual(int.from_bytes(records[14:18], "little"), 1)
        with self.assertRaisesRegex(ValueError, "can be paired"):
            obstruction([w[:, :1]], 0)

    def test_streaming_assets(self):
        src = self.d/"large"
        src.write_bytes(bytes(range(251))*20000)
        pins = {"tiny/f": dict(bytes=src.stat().st_size, sha256=digest(src),
                               group="fixture", url=src.as_uri())}
        self.assertEqual(fetch(self.d, {"fixture"}, pins=pins), {"tiny/f": digest(src)})
        self.assertEqual(digest(self.d/"tiny/f"), digest(src))
        (self.d/"tiny/f").write_bytes(b"wrong")
        with self.assertRaisesRegex(ValueError, "cached file mismatch"):
            fetch(self.d, {"fixture"}, offline=True, pins=pins)
        pins["tiny/f"]["bytes"] -= 1
        with self.assertRaisesRegex(ValueError, "unexpected bytes"):
            fetch(self.d/"bad", {"fixture"}, pins=pins)
        self.assertFalse((self.d/"bad/tiny/f").exists())


if __name__ == "__main__":
    unittest.main()
