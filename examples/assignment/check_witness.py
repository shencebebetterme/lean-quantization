#!/usr/bin/env python3
"""Reconstruct the sparse lower bounds from the two embedded real-weight examples."""

from copy import deepcopy
import json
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
        subprocess.run(["lake", "--wfail", "build", "Quantization.Pair.OrderWitnessRoutes"],
                       check=True, cwd=witness.ROOT)

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.folder = Path(self.tmp.name)

    def check(self, name, cost, mode):
        path, archive = model(self.folder, name)
        keep = self.folder / "proofs"
        report = witness.replay(path, archive, keep=keep, layouts=(mode == "family"),
                                jobs=2 if mode == "family" else 1)
        self.assertEqual(report["lower_bound"], cost)
        self.assertEqual(report["minimum_nonidentity"], 2)
        if mode == "family":
            layouts = report["groups"][0]["layouts"]
            self.assertEqual([r["moved"] for r in layouts], [3, 2])
            self.assertTrue(all(len(r["pieces"]) == 1 for r in layouts))
            summary = witness.compact(report)
            self.assertEqual(summary["groups"][0]["panels"], 2)
            change = deepcopy(report)
            first = change["groups"][0]["layouts"][0]
            first["pieces"][0]["nanoda_declarations"] += 1
            self.assertEqual(witness.compact(change), summary)
            first["owner"] = 1
            self.assertNotEqual(witness.compact(change), summary)
            change["groups"][0]["layouts"].pop()
            with self.assertRaisesRegex(ValueError, "every site"):
                witness.compact(change)
        else:
            with self.assertRaisesRegex(ValueError, "every site"):
                witness.compact(report)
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

    def test_deployed_layouts(self):
        folder = Path(__file__).resolve().parent
        def load(path):
            return json.loads((folder / path).read_text(encoding="utf-8"))

        counts = (("qwen", "qwen", 120), ("qwen3", "q3", 112), ("helium", "he", 126))
        for model, family, panels in counts:
            with self.subTest(model=model):
                info = load(f"evidence/layout-{model}-activation.json")
                dep = load(f"evidence/elision-{family}.json")
                archive = load(f"orders/cover-{model}-activation.json")
                self.assertEqual(info["schema"], "order-layout-v1")
                self.assertEqual(info["model_sha256"], archive["model_sha256"])
                self.assertEqual(info["plan_sha256"], dep["plan_sha256"])
                self.assertEqual(info["lower_bound"], dep["moved"])
                self.assertEqual(info["minimum_nonidentity"], dep["tables"])
                self.assertEqual(info["minimum_changed_sites"], dep["gathers"])
                groups = info["groups"]
                self.assertEqual(sum(g["panels"] for g in groups), panels)
                for key in ("sites", "projections"):
                    self.assertEqual(sum(g[key] for g in groups), dep[key])
                self.assertEqual(sum(g["distinct_bytes_with_routes"] for g in groups),
                                 dep["witness_bytes"])
                self.assertEqual(sum(g["k"]*g["minimum_changed_sites"] for g in groups),
                                 dep["gathered_width"])
                for g, src in zip(groups, archive["groups"], strict=True):
                    self.assertEqual((g["k"], g["sites"]), (src["k"], len(src["sites"])))
                    self.assertEqual(g["moved"], sum(len(t) for t in src["tables"]))
                    self.assertEqual(len(bytes.fromhex(g["layouts_sha256"])), 32)

    def test_projection_layouts(self):
        data = Path(__file__).resolve().parent / "evidence/layout-qwen3-individual.json"
        report = json.loads(data.read_text())
        groups = report["groups"]
        self.assertEqual((report["unit"], report["lower_bound"], report["minimum_nonidentity"],
                          report["minimum_changed_sites"]), ("individual", 637, 3, 162))
        self.assertEqual(sum(g["bytes"] for g in groups), 440401920)
        for key in ("sites", "projections", "panels"):
            self.assertEqual(sum(g[key] for g in groups), 196)

    def test_identity(self):
        w = np.array([[-127], [-1]], dtype=np.int8)
        sites = [[(10, onnx.numpy_helper.from_array(w, "w"))]]
        entry = dict(k=2, star=None, sites=[dict(indices=[10], weights_sha256=orders.digest(w))],
                     tables=[[]], owners=[0])
        report = witness.prove(self.folder, sites, entry, self.folder, routes=True)
        self.assertEqual((report["moved"], report["minimum_nonidentity"],
                          report["minimum_changed_sites"]), (0, 0, 0))

    def test_one_pair(self):
        w = np.array([[127], [2], [0], [0]], dtype=np.int8)
        sites = [[(10, onnx.numpy_helper.from_array(w, "w"))]]
        entry = dict(k=4, star=None, sites=[dict(indices=[10], weights_sha256=orders.digest(w))],
                     tables=[[[1, 2], [2, 1]]], owners=[0])
        report = witness.prove(self.folder, sites, entry, self.folder, routes=True)
        self.assertEqual((report["forced"], report["moved"], report["minimum_nonidentity"],
                          report["minimum_changed_sites"]), (1, 2, 1, 1))

    def test_elide(self):
        path, archive = model(self.folder, "CoverProof")
        entry = archive["groups"][0]
        obj = onnx.load(path)
        zero = np.zeros((4, 1), np.int8)
        obj.graph.initializer[1].CopyFrom(onnx.numpy_helper.from_array(zero, "b1"))
        obj.graph.output[1].type.tensor_type.shape.dim[1].dim_value = 1
        onnx.checker.check_model(obj)
        onnx.save(obj, path)
        archive.update(model_sha256=orders.file_hash(path))
        entry.update(star=None, owners=[0, 0], tables=entry["tables"][:1])
        entry["sites"][1]["weights_sha256"] = orders.digest(zero)
        sites, _ = orders.jobs(obj, "activation", set())
        with self.assertRaisesRegex(ValueError, "clean site"):
            witness.collect(sites, entry, self.folder, routes=True)
        chosen = witness.ordercover.elide(sites, entry, self.folder)
        self.assertEqual(chosen["owners"], [0, 1])
        self.assertEqual(chosen["tables"][1], [])
        self.assertEqual(witness.ordercover.elide(sites, chosen, self.folder), chosen)
        plan = self.folder / "plan.json"
        rows = []
        for site, expected, owner in zip(sites, chosen["sites"], chosen["owners"], strict=True):
            w = orders.concatenate(site)
            order = orders.expand(len(w), chosen["tables"][owner])
            initial, bad = orders.costs(w)
            rows.append(dict(**expected, k=len(w), n=w.shape[1], table=owner, order=order,
                             rewritten_sha256=orders.digest(w[order]), initial=initial, bad_pairs=bad))
        orders.save(plan, dict(archive, groups=rows))
        keep = self.folder / "proofs"
        result = witness.replay(path, archive, keep=keep, elide=True, plan=plan)
        self.assertEqual(result["plan_sha256"], orders.file_hash(plan))
        self.assertEqual((result["lower_bound"], result["minimum_nonidentity"],
                          result["minimum_changed_sites"]), (2, 1, 1))
        info, demands, extra = witness.collect(sites, chosen, self.folder, routes=True)
        with (keep / "4/export.jsonl").open("rb") as stream:
            export = witness.Reader(stream)
        with self.assertRaisesRegex(ValueError, "owners"):
            export.recover(dict(info, owners=[1, 0]), extra)
        with self.assertRaisesRegex(ValueError, "changed-site"):
            export.recover(dict(info, minimum_changed_sites=2), extra)
        for key, bad in (("table", False), ("order", list(range(4))), ("rewritten_sha256", "bad")):
            altered = deepcopy(rows)
            altered[0][key] = bad
            with self.assertRaisesRegex(ValueError, "plan differs"):
                witness.collect(sites, chosen, self.folder, routes=True, plan=altered)
        orders.save(plan, dict(archive, groups=rows[:1]))
        with self.assertRaisesRegex(ValueError, "missing or extra"):
            witness.plan_groups(plan, archive)
        self.reject(dict(info, owners=[0, 0]), demands, extra)
        self.reject(dict(info, trace=info["trace"][::-1]), demands, extra)


if __name__ == "__main__":
    unittest.main()
