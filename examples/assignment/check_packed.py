#!/usr/bin/env python3
"""Exercise complete proof generation, independent byte recovery and negative cases."""

from copy import deepcopy
from pathlib import Path
import subprocess
import tempfile
import unittest

import numpy as np
import onnx

import orders
import packed
from packed_export import Export, MODULE


def examples():
    # Signed projections and certificates from ZeroProof.lean.
    q = np.array([[5, 9], [-2, -2], [27, -9], [117, 52], [-25, -29], [30, -125]], np.int8)
    proof = dict(k=6, n=2, scale=2, vertex=[[i, 1] for i in range(2, 6)],
                 cuts=[dict(price=1, members=[2, 3, 4]), dict(price=1, members=[5])],
                 moves=[[1, 3], [3, 4], [4, 1]])
    yield q, proof
    m = np.array([[-4, -98, 38, -17, 3], [-50, 34, 87, -40, 48], [-60, -15, 14, 106, 72],
                  [-127, 15, 7, -12, 60], [4, -45, 66, 24, -37], [9, -33, 44, -8, 58]], np.int8)
    yield m, dict(k=6, n=5, scale=0, vertex=[], cuts=[dict(price=1, members=[0, 1, 2])], moves=[])
    # Exercise both a partial row block and a partial 512-byte literal.
    wide = np.zeros((66, 513), dtype=np.int8)
    wide[::2, :512] = np.arange(512, dtype=np.uint8).view(np.int8)
    wide[-2:, -1] = [127, 1]
    yield wide, dict(k=66, n=513, scale=2, vertex=[], cuts=[], moves=[])


def make_model(folder):
    nodes, inputs, outputs, weights, records = [], [], [], [], []
    for i, (w, proof) in enumerate(examples()):
        a, b, c = (f"{letter}{i}" for letter in "abc")
        inputs.append(onnx.helper.make_tensor_value_info(a, onnx.TensorProto.UINT8, [1, len(w)]))
        outputs.append(onnx.helper.make_tensor_value_info(c, onnx.TensorProto.INT32, [1, w.shape[1]]))
        weights.append(onnx.numpy_helper.from_array(w, b))
        nodes.append(onnx.helper.make_node("MatMulInteger", [a, b], [c]))
        records.append(dict(indices=[i], weights_sha256=orders.digest(w), proof=proof))
    graph = onnx.helper.make_graph(nodes, "test", inputs, outputs, weights)
    model = onnx.helper.make_model(graph)
    path = folder / "test.onnx"
    onnx.checker.check_model(model)
    onnx.save(model, path)
    archive = dict(schema=orders.SCHEMA, model_sha256=orders.file_hash(path), group="activation",
                   nodes=[], groups=records)
    return path, archive


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        subprocess.run(["lake", "--wfail", "build", "Quantization.Pair.OrderPackedDual"],
                       cwd=packed.ROOT, check=True)

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.directory = Path(self.tmp.name)

    def test_replay_and_tamper(self):
        path, archive = make_model(self.directory)
        keep = self.directory / "proofs"
        actual = self.directory / "raw"
        for i, (w, proof) in enumerate(examples()):
            folder = actual / str(i)
            folder.mkdir(parents=True)
            w.tofile(folder / "original.s8")
            if proof["scale"]:
                w[orders.expand(len(w), proof["moves"])].tofile(folder / "rewritten.s8")
        result = packed.replay(path, archive, all_groups=True, keep=keep, compare=actual, jobs=2)
        groups = result["groups"]
        self.assertEqual([g["kind"] for g in groups], ["Strict", "Impossible", "Claim"])
        self.assertEqual([g.get("moved") for g in groups], [3, None, 0])
        self.assertTrue(all(g["nanoda_declarations"] > 0 for g in groups))
        w, proof = next(examples())
        candidate = w[[0, 3, 2, 4, 1, 5]]
        self.assertEqual(groups[0]["rewritten_sha256"], orders.digest(candidate))
        self.assertTrue(all(g["artifacts_equal"] for g in groups))
        w.tofile(actual / "0" / "rewritten.s8")
        with self.assertRaisesRegex(ValueError, "rewritten.s8"):
            packed.compare_buffers(actual / "0", w, candidate)
        with (keep / "0" / "export.jsonl").open("rb") as stream:
            export = Export(stream)
        wrong = w.copy()
        wrong[0, 0] += 1
        with self.assertRaisesRegex(ValueError, "signed bytes"):
            export.confirm(wrong, proof, "Strict")
        with self.assertRaisesRegex(ValueError, "moves"):
            export.confirm(w, dict(proof, moves=[[1, 4], [4, 3], [3, 1]]), "Strict")
        with self.assertRaisesRegex(ValueError, "expected"):
            export.confirm(w, proof, "Claim")
        export.thms[MODULE + ".rewritten"] = export.thms[MODULE + ".checked"]
        with self.assertRaisesRegex(ValueError, "expected"):
            export.confirm(w, proof, "Strict")

    def test_archive_checks(self):
        path, archive = make_model(self.directory)
        with self.assertRaisesRegex(ValueError, "worker"):
            packed.replay(path, archive, jobs=0)
        for bad in ([0, 0], [9]):
            with self.assertRaisesRegex(ValueError, "anchor"):
                packed.replay(path, archive, anchors=bad)
        with self.assertRaisesRegex(ValueError, "model"):
            packed.select(path, dict(archive, model_sha256="bad"))
        altered = deepcopy(archive)
        altered["groups"][0]["indices"] = [1]
        with self.assertRaisesRegex(ValueError, "grouping"):
            packed.select(path, altered)
        altered = deepcopy(archive)
        altered["groups"][0]["weights_sha256"] = "bad"
        with self.assertRaisesRegex(ValueError, "matrix bytes"):
            packed.replay(path, altered)
        w, proof = next(examples())
        for moves in (proof["moves"] * 2, [[1, 6]], [[True, 1]], [[1, "malformed"]]):
            with self.assertRaises(ValueError):
                packed.parameters(w, dict(proof, moves=moves))

    def test_kernel_rejects(self):
        def rejected(w, proof):
            src, _ = packed.source(w, *packed.parameters(w, proof))
            path = self.directory / f"{MODULE}.lean"
            path.write_text(src, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "lean failed"):
                packed.run(self.directory, "lean", f"--root={self.directory}", path)

        w, proof = next(examples())
        rejected(w, dict(proof, cuts=proof["cuts"][:1]))
        rejected(w, dict(proof, moves=[[1, 4], [4, 3], [3, 1]]))
        # Row zero is compatible with rows outside the claimed dual support.
        bad = np.array([[127], [127], [0], [0]], np.int8)
        rejected(bad, dict(k=4, n=1, scale=0, vertex=[[0, 1]], cuts=[], moves=[]))


if __name__ == "__main__":
    unittest.main()
