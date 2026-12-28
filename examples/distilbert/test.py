"""Offline regression tests. No model, dataset or CPU extension required."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import onnx
from onnx import helper as h, numpy_helper as nh, TensorProto as T

from sst2 import BATCH, HERE, N, schedules
from graphs import HEAD, head, tile, unpad
from inference import check_trace, forward
from lower import rewrite
from results import compare, keys, read, save, summarize


def binary_model():
    w = np.arange(768 * 2, dtype=np.int64).reshape(768, 2).astype("i1")
    op = h.make_node("MatMulInteger", ["x", "w", "z", "b"], ["y"], name=HEAD)
    g = h.make_graph([op], "binary", [h.make_tensor_value_info("x", T.UINT8, ["B", 768]),
                     h.make_tensor_value_info("z", T.UINT8, [])],
                     [h.make_tensor_value_info("y", T.INT32, ["B", 2])],
                     [nh.from_array(w, "w"), nh.from_array(np.zeros(2, "i1"), "b")])
    return h.make_model(g, opset_imports=[h.make_opsetid("", 11)], ir_version=9)


class Cases(unittest.TestCase):
    def test_two_class_head_roundtrip_and_export(self):
        m = binary_model()
        padded = tile(m)
        self.assertEqual(unpad(padded), m)
        recode = unpad(rewrite(padded, "recode"))
        self.assertEqual(len(recode.graph.node), 1)
        self.assertEqual(head(recode).output[0], "y")
        tensors = {t.name: nh.to_array(t) for t in recode.graph.initializer}
        w, z = [tensors[head(recode).input[i]] for i in (1, 3)]
        self.assertEqual(w.dtype, np.dtype("u1"))
        np.testing.assert_array_equal(z, np.array([128, 128], "u1"))
        np.testing.assert_array_equal(w.astype(int) - 128, nh.to_array(m.graph.initializer[0]))

    def test_head_rejects_shared_or_changed_padding(self):
        m = binary_model()
        m.graph.node.append(h.make_node("Identity", ["w"], ["shared"]))
        with self.assertRaisesRegex(ValueError, "shared"):
            tile(m)
        padded = tile(binary_model())
        p = padded.graph.initializer[0]
        a = nh.to_array(p).copy()
        a[0, -1] = 1
        p.CopyFrom(nh.from_array(a, p.name))
        with self.assertRaisesRegex(ValueError, "non-neutral"):
            unpad(padded)

    def test_batch_restoration(self):
        class Echo:
            def run(self, _, data):
                return (data["ids"].astype("<f4"),)

        x = np.arange(2*N).reshape(N, 2)
        for schedule in schedules().values():
            np.testing.assert_array_equal(forward(Echo(), {"ids": x}, schedule), x)
        bad = schedules()["ordered"]
        bad[0, 0] = bad[0, 1]
        with self.assertRaisesRegex(ValueError, "each ID"):
            forward(Echo(), {"ids": x}, bad)

    def test_binary_changes_signed_zero(self):
        left = np.array([[0., -0.], [-1, -2], [0, 1], [0, 1]], dtype="<f4")
        right = np.array([[-0., 0.], [-2, -1], [1, 0], [0, 1]], dtype="<f4")
        r = compare(left, right, np.array([0, 0, 0, 1], "u1"))
        self.assertEqual((r["changes"], r["lost"], r["gained"]), (2, 1, 1))
        self.assertEqual((r["differing_words"], r["differing_rows"]), (6, 3))
        self.assertFalse(r["equal"])

    def test_output_evidence_strict(self):
        columns = {k: np.zeros((N, 2), dtype="<f4") for k in keys(False)}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "logits.csv"
            save(path, columns)
            self.assertEqual(set(read(path)), set(columns))
            raw = path.read_text()
            for mutation in (raw.replace("\n1,", "\n0,", 1), raw + "\n",
                             raw.replace("00000000/", "100000000/", 1)):
                path.write_text(mutation)
                with self.assertRaises(ValueError):
                    read(path)
        columns["ordered/full"][0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "invalid score"):
            summarize(columns, np.arange(N) % 2)

    def test_published_controls_and_pair_counts(self):
        scores = read(HERE / "evidence/logits.csv")
        reference, raw = scores["ordered/recode"], scores["ordered/raw"]
        for key in ("split", "full", "dnnl-vnni"):
            self.assertEqual(reference.tobytes(), scores["ordered/" + key].tobytes())
        self.assertEqual(raw.tobytes(), scores["ordered/dnnl-avx2"].tobytes())
        self.assertEqual(int((raw.argmax(1) != reference.argmax(1)).sum()), 451)
        self.assertEqual(int(raw.argmax(1).sum()), 6)
        info = json.loads((HERE / "evidence/capture.json").read_text(encoding="utf-8"))
        for name, unsafe in (("full", 246852), ("reduced", 0)):
            counts = info["models"]["audits"][name]
            self.assertEqual(sum(r["k"] * r["n"] for r in counts["layers"]), 43058688)
            self.assertEqual(sum(r["pairs"] for r in counts["layers"]), 21529344)
            self.assertEqual(sum(r["unsafe"] for r in counts["layers"]), unsafe)
            self.assertEqual(counts["layers"][-1]["n"], 2)

    def test_checked_dispatch(self):
        header = ["onednn_verbose,v1,info,oneDNN v3.15.0 (commit N/A)",
                  "onednn_verbose,v1,info,cpu,isa:Intel AVX2"]
        calls = []
        for shape, n in {"512x768:768x768": 24, "512x768:768x3072": 6,
                         "512x3072:3072x768": 6, "8x768:768x768": 1, "8x768:768x16": 1}.items():
            calls.extend([f"onednn_verbose,v1,primitive,exec,cpu,matmul,gemm:jit,undef,"
                          f"src:u8::blocked:ab::f0 wei:s8::blocked:ab::f0 dst:s32::blocked:ab::f0,"
                          f"attr-zero-points:src0:0:s32,,{shape},0"] * n * (N // BATCH))
        text = "\n".join(header + calls)
        self.assertEqual(check_trace(text, "AVX2")["executions"], 4142)
        for bad in (text.replace("gemm:jit", "other", 1), text.rsplit("\n", 1)[0]):
            with self.assertRaises(ValueError):
                check_trace(bad, "AVX2")


if __name__ == "__main__":
    unittest.main()
