#!/usr/bin/env python3
"""Reconstruct the sparse lower bounds from the two embedded real-weight examples."""

from copy import deepcopy
from pathlib import Path
import subprocess
import tempfile
import unittest

import numpy as np
import onnx

import orders
import witness


def model(directory, name):
    here = Path(__file__).resolve().parent
    subprocess.run(["lake", "env", "lean", "-DwarningAsError=true", "--run",
                    here / f"{name}.lean", directory], check=True, cwd=witness.ROOT,
                   capture_output=True)
    if name == "CoverProof":
        k, files = 4, ["left", "right"]
        entry = dict(k=k, star=[0, 0], owners=[0, 1], tables=[[[1, 2], [2, 1]], [[1, 3], [3, 1]]])
    else:
        k, files = 6, ["first", "second"]
        rules = [dict(labels=[i], chain=[0, 1], row=3, restricted=False) for i in (0, 1)]
        rules.append(dict(labels=[], chain=[0], row=3, restricted=True))
        entry = dict(k=k, star=None, owners=[0, 1], clauses=[3, rules],
                     tables=[[[1, 4], [3, 1], [4, 3]], [[1, 3], [3, 1]]])
    nodes, inputs, outputs, weights, records = [], [], [], [], []
    for i, file in enumerate(files):
        w = np.fromfile(directory / f"{file}.s8", np.int8).reshape(k, -1)
        a, b, c = (f"{letter}{i}" for letter in "abc")
        inputs.append(onnx.helper.make_tensor_value_info(a, onnx.TensorProto.UINT8, [1, k]))
        outputs.append(onnx.helper.make_tensor_value_info(c, onnx.TensorProto.INT32, [1, w.shape[1]]))
        nodes.append(onnx.helper.make_node("MatMulInteger", [a, b], [c]))
        weights.append(onnx.numpy_helper.from_array(w, b))
        records.append(dict(indices=[i], weights_sha256=orders.digest(w)))
    entry["sites"] = records
    graph = onnx.helper.make_graph(nodes, name, inputs, outputs, weights)
    path = directory / f"{name}.onnx"
    m = onnx.helper.make_model(graph)
    onnx.checker.check_model(m)
    onnx.save(m, path)
    archive = dict(schema=witness.ordercover.SCHEMA, model_sha256=orders.file_hash(path),
                   unit="activation", groups=[entry])
    return path, archive


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        subprocess.run(["lake", "--wfail", "build", "Quantization.Pair.OrderWitnessLayout"],
                       check=True, cwd=witness.ROOT)

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.folder = Path(self.tmp.name)

    def check(self, name, cost, mode):
        path, archive = model(self.folder, name)
        keep = self.folder / "proofs"
        report = witness.replay(path, archive, keep=keep, layouts=(mode == "family"))
        self.assertEqual(report["lower_bound"], cost)
        self.assertEqual(report["minimum_nonidentity"], 2)
        if mode == "family":
            layouts = report["groups"][0]["layouts"]
            self.assertEqual([r["moved"] for r in layouts], [3, 2])
            self.assertTrue(all(len(r["pieces"]) == 1 for r in layouts))
        self.assertEqual(report["groups"][0]["kind"], mode)
        entry = archive["groups"][0]
        sites, _ = orders.jobs(onnx.load(path), "activation", set())
        info, demands, extra = witness.collect(sites, entry, self.folder)
        with (keep / str(entry["k"]) / "export.jsonl").open("rb") as stream:
            export = witness.Reader(stream)
        with self.assertRaisesRegex(ValueError, "lower bound"):
            export.recover(dict(info, moved=cost + 1), extra)
        with self.assertRaisesRegex(ValueError, "nonidentity"):
            export.recover(dict(info, minimum_nonidentity=1), extra)
        with self.assertRaisesRegex(ValueError, "orders"):
            swapped = deepcopy(info)
            swapped["tables"][0][0][1] ^= 1
            export.recover(swapped, extra)
        with self.assertRaisesRegex(ValueError, "weight|bytes"):
            altered = demands.copy()
            altered[0] ^= 1
            witness.check_bindings(sites, entry, self.folder, info, altered, extra)
        return info, demands, extra

    def reject(self, info, demands, extra):
        src = witness.source(info, demands, extra)
        path = self.folder / "OrderReplay.lean"
        path.write_text(src, encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "lean failed"):
            witness.run(self.folder, "lean", f"--root={self.folder}", path)

    def test_star(self):
        info, demands, extra = self.check("CoverProof", 4, "star")
        broken = dict(extra, active=[])
        self.reject(info, demands, broken)
        broken = deepcopy(extra)
        broken["ties"][0][1] = broken["ties"][0][0]
        self.reject(info, demands, broken)

    def test_family(self):
        info, demands, extra = self.check("ClauseProof", 5, "family")
        self.reject(info, demands, extra[:-1])
        broken = deepcopy(extra)
        broken[0]["links"][0][0] = 1
        self.reject(info, demands, broken)

    def test_wide_layout(self):
        # Global identity table with a partial last column block.
        w = np.zeros((2, 8193), dtype=np.int8)
        w[-2:, -1] = [127, 1]
        entry = dict(k=2, sites=[dict(indices=[10], weights_sha256=orders.digest(w))],
                     tables=[[]], owners=[0])
        report = witness.site_layout(w, entry, 0)
        self.assertEqual([(p["start"], p["n"]) for p in report["pieces"]], [(0, 8192), (8192, 1)])
        self.assertEqual(report["rewritten_sha256"], entry["sites"][0]["weights_sha256"])
        w[1, -1] = 2
        entry["sites"][0]["weights_sha256"] = orders.digest(w)
        with self.assertRaisesRegex(ValueError, "elementary bound"):
            witness.site_layout(w, entry, 0)

    def test_base(self):
        path, archive = model(self.folder, "CoverProof")
        entry = archive["groups"][0]
        entry.update(star=None, sites=entry["sites"][:1], owners=[0], tables=entry["tables"][:1])
        sites, _ = orders.jobs(onnx.load(path), "activation", {0})
        report = witness.prove(self.folder, sites, entry, self.folder)
        self.assertEqual((report["kind"], report["moved"]), ("base", 2))
        self.assertEqual(report["minimum_nonidentity"], 1)

    def test_identity(self):
        w = np.array([[-127], [-1]], dtype=np.int8)
        sites = [[(10, onnx.numpy_helper.from_array(w, "w"))]]
        entry = dict(k=2, star=None, sites=[dict(indices=[10], weights_sha256=orders.digest(w))],
                     tables=[[]], owners=[0])
        report = witness.prove(self.folder, sites, entry, self.folder)
        self.assertEqual((report["moved"], report["minimum_nonidentity"]), (0, 0))


if __name__ == "__main__":
    unittest.main()
