#!/usr/bin/env python3
"""Independent small-instance checks and optional exact replays of ONNX exports."""

from copy import deepcopy
from functools import cache
import itertools
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import onnx

import ordercover
import orders
import zero_cost as solve

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MODELS = {
    "helium": "helium-1-preview-2b-ONNX/onnx/model_int8.onnx",
    "granite": "granite-3.0-2b-instruct/onnx/model_int8.onnx",
    "qwen3": "Qwen3-0.6B-ONNX/onnx/model_int8.onnx",
    "qwen": "qwen05/onnx/model_int8.onnx",
    "mini": "mini/onnx/model_qint8_avx512_vnni.onnx",
    "reduced": "minilm/onnx/model_int8.onnx",
}


def realize(k, forbidden):
    """One dedicated column makes each prescribed pair unsafe and all others safe."""
    weights = np.zeros((k, max(1, len(forbidden))), dtype=np.int8)
    for col, (i, j) in enumerate(forbidden):
        weights[i, col] = weights[j, col] = 65 if col % 2 else -65
    return weights


def oracle(w):
    """All legal assignments to physical slots. No matching or dual formulation."""
    k = len(w)
    available = [(i, j) for i, j in itertools.permutations(range(k), 2)
                 if all(abs(int(x) + int(y)) <= 128 for x, y in zip(w[i], w[j]))]

    @cache
    def minimum(mask):
        if not mask:
            return 0
        slot = k - mask.bit_count()
        return min(((i != slot) + (j != slot+1) + minimum(mask ^ (1 << i) ^ (1 << j))
                    for i, j in available if mask >> i & 1 and mask >> j & 1),
                   default=k+1)

    best = minimum((1 << k) - 1)
    return best if best <= k else None


class Tests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def solve(self, w, method=None):
        proof, route = solve.propose(w)
        if method:
            self.assertEqual(route, method)
        out = orders.verify(w, proof, self.root)
        self.assertEqual(out.get("moved"), oracle(w))
        return proof, out

    def reject(self, w, proof, candidate=None):
        src, dst, cert = [self.root / name for name in ("a", "b", "c")]
        w.tofile(src)
        cert.write_text(json.dumps(proof))
        if candidate is None:
            args = ["--refute", src]
        else:
            candidate.tofile(dst)
            args = [src, dst]
        run = subprocess.run([orders.CHECKER, *args, cert], capture_output=True, timeout=30)
        self.assertIn(run.returncode, (1, 2))
        self.assertEqual(run.stdout, b"")
        self.assertTrue(run.stderr)

    def test_every_graph_on_four_rows(self):
        edges = list(itertools.combinations(range(4), 2))
        for mask in range(1 << len(edges)):
            with self.subTest(mask=mask):
                self.solve(realize(4, [e for t, e in enumerate(edges) if mask >> t & 1]))

    def test_random_graphs_and_bytes(self):
        rng = random.Random(45003)
        for k in (2, 6, 8, 10):
            for _ in range(12):
                p = rng.random()
                bad = [e for e in itertools.combinations(range(k), 2) if rng.random() < p]
                self.solve(realize(k, bad))
                w = np.array([rng.randrange(-128, 128) for _ in range(k*rng.randint(1, 6))],
                             np.int8).reshape(k, -1)
                self.solve(w)

    def test_thresholds(self):
        w = np.array([[-128, 127, -64, 64], [0, 1, -64, 64]], np.int8)
        self.solve(w, "identity")
        for col, change in enumerate((-1, 1, -1, 1)):
            b = w.copy()
            b[1, col] += change
            self.solve(b, "isolated")

    def test_weighted_fallback(self):
        w = realize(6, [(0, 2), (0, 4), (1, 2), (1, 3), (1, 4), (2, 5), (3, 5), (4, 5)])
        proof, out = self.solve(w, "weighted")
        self.assertEqual((out["bad_pairs"], out["permutation_bound"], out["moved"]), (1, 2, 3))
        self.assertTrue(proof["cuts"])
        # Price and scale need arbitrary precision, even for a small graph.
        multiplier = 10**80
        proof["scale"] *= multiplier
        for e in proof["vertex"]:
            e[1] *= multiplier
        for c in proof["cuts"]:
            c["price"] *= multiplier
        self.assertEqual(orders.verify(w, proof, self.root)["moved"], 3)

    def test_separator(self):
        # Removing the last two vertices leaves four odd components.
        w = np.array([[127], [127], [126], [127], [0], [0]], np.int8)
        proof, _ = self.solve(w, "tutte")
        self.assertEqual(proof["vertex"], [[4, -1], [5, -1]])
        self.assertEqual(len(proof["cuts"]), 4)
        # Changing a weight creates a new safe edge across two priced components.
        altered = w.copy()
        altered[0, 0] = 0
        self.reject(altered, proof)
        self.reject(w, dict(proof, moves=[[0, 1]]))
        self.reject(w, dict(proof, scale=1))
        self.reject(w, proof, w)

    def test_real_projections(self):
        subprocess.run(["lake", "env", "lean", "-DwarningAsError=true", "--run",
                        HERE / "ZeroProof.lean", self.root], cwd=ROOT, check=True,
                       capture_output=True, timeout=120)
        q = np.fromfile(self.root / "qwen.s8", np.int8).reshape(6, 2)
        mini = np.fromfile(self.root / "mini.s8", np.int8).reshape(6, 5)
        candidate = np.fromfile(self.root / "candidate.s8", np.int8).reshape(6, 2)
        proof, out = self.solve(q, "barrier")
        self.assertEqual((out["permutation_bound"], out["moved"]), (2, 3))
        self.assertTrue(np.array_equal(q[[0, 3, 2, 4, 1, 5]], candidate))
        refute, _ = self.solve(mini, "tutte")
        self.assertFalse(refute["vertex"])
        self.assertEqual([len(c["members"]) for c in refute["cuts"]], [3, 3])
        if os.getenv("ORDER_MODELS"):
            base = Path(os.environ["ORDER_MODELS"])
            for name, i, rows, cols, data in (
                ("qwen", 343, [0, 1, 622, 623, 686, 687], [285, 459], q),
                ("mini", 269, list(range(6)), [234, 153, 193, 8, 78], mini),
            ):
                model = onnx.load(base / MODELS[name])
                group, _ = orders.jobs(model, "individual", {i})
                self.assertTrue(np.array_equal(orders.concatenate(group[0])[rows][:, cols], data))
                del group, model
        # Mutations target both the attaining permutation and dual-only constraints.
        b = q[out["order"]]
        corrupt = b.copy()
        corrupt[0, 0] += 1
        self.reject(q, proof, corrupt)
        self.reject(q, proof, b[:-1])
        self.reject(q[:-1], proof, b)
        self.reject(q, dict(proof, k=5), b)
        self.reject(q, dict(proof, scale=0), b)
        self.reject(q, dict(proof, moves=[]), q)
        self.reject(q, dict(proof, moves=[[1, 0]]), b)
        self.reject(q, dict(proof, moves=proof["moves"]*2), b)
        self.reject(q, dict(proof, vertex=proof["vertex"]*2), b)
        self.reject(q, dict(proof, vertex=proof["vertex"] + [[6, 0]]), b)
        for members in ([5, 5, 5], [5, 6, 1], [4, 5], []):
            bad = deepcopy(proof)
            bad["cuts"][-1]["members"] = members
            self.reject(q, bad, b)
        altered = q.copy()
        altered[5, 1] = -100
        # The order still works, but the new cross edge invalidates the lower bound.
        self.assertEqual(orders.costs(altered[out["order"]]), (0, 0))
        self.reject(altered, proof, altered[out["order"]])

    def test_partial_onnx_and_replay(self):
        extras = {"q": np.array([[127], [127], [0], [0]], np.int8),
                  "k": np.array([[1], [0], [0], [0]], np.int8),
                  "z": np.array(1, np.int8)}
        nodes = [onnx.helper.make_node("MatMulInteger", params, [f"b{i}"]) for i, params in
                 enumerate((["a", "q"], ["a", "k"], ["a", "q", "", "z"], ["a", "dynamic"]))]
        inputs = [onnx.helper.make_tensor_value_info("a", onnx.TensorProto.UINT8, [1, 4]),
                  onnx.helper.make_tensor_value_info("dynamic", onnx.TensorProto.INT8, [4, 1])]
        outputs = [onnx.helper.make_tensor_value_info(f"b{i}", onnx.TensorProto.INT32, [1, 1])
                   for i in range(4)]
        graph = onnx.helper.make_graph(nodes, "order", inputs, outputs,
                                       [onnx.numpy_helper.from_array(a, b) for b, a in extras.items()])
        model = onnx.helper.make_model(graph)
        onnx.checker.check_model(model)
        with self.assertRaises(ValueError):
            orders.jobs(model, "activation", {2})
        src, plan, cert = [self.root / name for name in ("m.onnx", "plan.json", "proofs.json")]
        onnx.save(model, src)
        command = [sys.executable, HERE / "orders.py", src, plan]
        subprocess.run([*command, "--save-certificates", cert], check=True, capture_output=True)
        original = plan.read_bytes()
        out = json.loads(original)
        self.assertEqual([g["indices"] for g in out["groups"]], [[0, 1]])
        self.assertEqual([g["index"] for g in out["skipped"]], [2, 3])
        replay = [*command, "--certificates", cert]
        subprocess.run(replay, check=True, capture_output=True)
        self.assertEqual(original, plan.read_bytes())
        for key in ("model_sha256", "indices", "weights_sha256"):
            data = json.loads(cert.read_bytes())
            (data if key == "model_sha256" else data["groups"][0])[key] = "bogus"
            mutated = self.root / "bad.json"
            orders.save(mutated, data)
            run = subprocess.run([*replay[:-1], mutated], capture_output=True)
            self.assertNotEqual(run.returncode, 0)
            self.assertEqual(original, plan.read_bytes())

    def test_onnx_external_data(self):
        w = np.array([[10], [10], [-100], [-120]], np.int8)
        name = "weight"
        graph = onnx.helper.make_graph(
            [onnx.helper.make_node("MatMulInteger", ["a", name], ["b"])], "site",
            [onnx.helper.make_tensor_value_info("a", onnx.TensorProto.UINT8, [1, 4])],
            [onnx.helper.make_tensor_value_info("b", onnx.TensorProto.INT32, [1, 1])],
            [onnx.numpy_helper.from_array(w, name)])
        src, plan, proof = [self.root / n for n in ("x.onnx", "plan.json", "proofs.json")]
        onnx.save_model(onnx.helper.make_model(graph), src, save_as_external_data=True,
                        all_tensors_to_one_file=True, location="x.data", size_threshold=0)
        command = [sys.executable, HERE / "ordercover.py", src, plan]
        subprocess.run([*command, "--save-certificates", proof], capture_output=True, check=True)
        self.assertEqual(json.loads(plan.read_bytes())["summary"]["minimum"], 2)
        subprocess.run([*command, "--certificates", proof], capture_output=True, check=True)
        # Alter a safe byte only in the sidecar, preserving the main model digest.
        (self.root / "x.data").write_bytes(bytes([11]) + w.tobytes()[1:])
        run = subprocess.run([*command, "--certificates", proof], capture_output=True)
        self.assertNotEqual(run.returncode, 0)
        self.assertIn(b"matrix bytes differ", run.stderr)

    def test_elide_clean_sites(self):
        values = [np.array([[127], [2], [0], [0]], np.int8),
                  np.array([[127], [1], [-1], [-127]], np.int8)]
        sites = [[(i, onnx.numpy_helper.from_array(w, str(i)))] for i, w in enumerate(values)]
        proposal = dict(k=4, tables=[[[1, 2], [2, 1]]], owners=[0, 0], star=None)
        self.assertEqual(ordercover.verify_width(sites, proposal, ".", orders.CHECKER,
                                                 self.root)[1]["minimum"], 2)
        chosen = ordercover.elide(sites, proposal, ".")
        self.assertEqual(proposal["owners"], [0, 0])
        self.assertEqual(chosen["owners"], [0, 1])
        self.assertEqual(chosen["tables"], [proposal["tables"][0], []])
        self.assertEqual(ordercover.elide(sites, chosen, "."), chosen)
        groups, report, _ = ordercover.verify_width(sites, chosen, ".", orders.CHECKER, self.root)
        self.assertEqual(report["moved"], [2, 0])
        self.assertEqual(groups[1]["weights_sha256"], groups[1]["rewritten_sha256"])
        with self.assertRaisesRegex(ValueError, "invalid site owner"):
            ordercover.elide(sites, dict(proposal, owners=[0, 1]), ".")

    def test_shared_cover(self):
        subprocess.run(["lake", "env", "lean", "-DwarningAsError=true", "--run",
                        HERE / "CoverProof.lean", self.root], cwd=ROOT, check=True,
                       capture_output=True, timeout=120)
        left, right = [np.fromfile(self.root / f"{n}.s8", np.int8).reshape(4, 4)
                       for n in ("left", "right")]
        if os.getenv("ORDER_MODELS"):
            src = Path(os.environ["ORDER_MODELS"]) / MODELS["qwen3"]
            model = onnx.load(src)
            for indices, columns, expected in (
                ({115, 119, 123}, [3024, 3539, 3981, 4033], left),
                ({621, 625, 629}, [3397, 3570, 3580, 3788], right),
            ):
                sites, _ = orders.jobs(model, "activation", indices)
                actual = orders.concatenate(sites[0])[[510, 511, 964, 965]][:, columns]
                self.assertTrue(np.array_equal(actual, expected))
        groups = [[(i, onnx.numpy_helper.from_array(w))] for i, w in enumerate((left, right))]
        certificate = ordercover.choose(groups, ".")
        _, report, _ = ordercover.verify_width(groups, certificate, ".", orders.CHECKER, self.root)
        self.assertEqual(report["minimum"], 4)
        self.assertEqual(oracle(np.concatenate((left, right), axis=1)), None)
        self.assertEqual(oracle(left) + oracle(right), 4)
        data, proof = self.root / "sites.s8", self.root / "proof.json"
        original = json.loads(proof.read_bytes())

        def rejected(payload):
            orders.save(proof, payload)
            run = subprocess.run([orders.CHECKER, "--cover", data, proof], capture_output=True)
            self.assertIn(run.returncode, (1, 2))
            self.assertEqual(run.stdout, b"")

        for star in (None, [0, 4], [2, 0]):
            rejected(dict(original, star=star))
        rejected(dict(original, sites=original["sites"][::-1]))
        rejected(dict(original, sites=[[4, 0], [4, 2]]))
        rejected(dict(original, tables=original["tables"]*2))
        rejected(dict(original, sites=original["sites"][:1]))
        data.write_bytes(data.read_bytes()[:-1])
        rejected(original)

    def test_connected_clauses(self):
        subprocess.run(["lake", "env", "lean", "-DwarningAsError=true", "--run",
                        HERE / "ClauseProof.lean", self.root], cwd=ROOT, check=True,
                       capture_output=True, timeout=120)
        a = np.fromfile(self.root / "first.s8", np.int8).reshape(6, 4)
        b = np.fromfile(self.root / "second.s8", np.int8).reshape(6, 2)
        self.assertIsNone(oracle(np.concatenate((a, b), axis=1)))
        self.assertEqual((oracle(a), oracle(b)), (3, 2))
        groups = [[(i, onnx.numpy_helper.from_array(w))] for i, w in enumerate((a, b))]
        # Two conflicting sites force both shared demands to be paid twice.
        # A third clause requires a move at a previously safe original pair.
        clauses = [dict(row=3, restricted=False, labels=[i], chain=[0, 1]) for i in (0, 1)]
        clauses.append(dict(row=3, restricted=True, labels=[], chain=[0]))
        proof = dict(k=6, tables=[[[1, 4], [3, 1], [4, 3]], [[1, 3], [3, 1]]], owners=[0, 1],
                     star=None, clauses=[3, clauses])
        _, report, _ = ordercover.verify_width(groups, proof, ".", orders.CHECKER, self.root)
        self.assertEqual((report["minimum"], report["depth"], report["clauses"]), (5, 3, 3))
        chosen = ordercover.choose(groups, ".")
        self.assertEqual(ordercover.verify_width(groups, chosen, ".", orders.CHECKER,
                                                self.root)[1]["minimum"], 5)
        for idx, field, val in [(0, "labels", [1]), (1, "chain", [1]), (0, "row", 6),
                                (2, "restricted", False), (2, "chain", [2])]:
            altered = deepcopy(proof)
            altered["clauses"][1][idx][field] = val
            with self.assertRaisesRegex(ValueError, "Lean rejected"):
                ordercover.verify_width(groups, altered, ".", orders.CHECKER, self.root)
        for shorter in (clauses[:-1], clauses[1:]):
            with self.assertRaisesRegex(ValueError, "Lean rejected"):
                ordercover.verify_width(groups, dict(proof, clauses=[3, shorter]),
                                        ".", orders.CHECKER, self.root)
        if os.getenv("ORDER_BIG_MODELS"):
            src = Path(os.environ["ORDER_BIG_MODELS"]) / MODELS["helium"]
            model = onnx.load(src, load_external_data=False)
            sites, _ = orders.jobs(model, "activation", set(), src.parent)
            projections = {s[0][0]: s for s in sites}
            for columns, reference in (
                ([(1583, 2386), (297, 2613), (1163, 721), (2318, 3436)], a),
                ([(428, 297), (428, 3918)], b),
            ):
                weights = [orders.concatenate(projections[u], src.parent)[:, j] for u, j in columns]
                actual = np.stack(weights, axis=1)[[358, 359, 824, 825, 1986, 1987]]
                self.assertTrue(np.array_equal(actual, reference))

    @unittest.skipUnless(os.getenv("ORDER_BIG_MODELS"), "set ORDER_BIG_MODELS for the 2B models")
    def test_external_models(self):
        base = Path(os.environ["ORDER_BIG_MODELS"])
        for model, groups, sites, costs in (
            ("helium", 97, 169, [[373, 2], [7]]), ("granite", 160, 280, [[0], [0]])
        ):
            with self.subTest(model=model):
                src, plan = base / MODELS[model], self.root / "cover.json"
                archive = HERE / "orders" / f"cover-{model}-activation.json"
                run = subprocess.run([sys.executable, HERE / "ordercover.py", src, plan,
                                      "--certificates", archive], capture_output=True, check=True)
                summary = json.loads(run.stdout)
                self.assertEqual((summary["groups"], summary["projections"]), (groups, sites))
                self.assertEqual([r["moved"] for r in summary["widths"]], costs)
                if model == "helium":
                    logical = {i: g["order"] for g in json.loads(plan.read_bytes())["groups"]
                               for i in g["indices"]}
                    full = self.root / "tables.json"
                    subprocess.run([sys.executable, HERE / "orders.py", src, full,
                                    "--group", "partition", "--certificates",
                                    HERE / "orders/helium-tables.json"], capture_output=True, check=True)
                    actual = json.loads(full.read_bytes())["groups"]
                    self.assertEqual([g["moved"] for g in actual], [373, 2, 7])
                    self.assertEqual([g["permutation_bound"] for g in actual], [372, 2, 7])
                    self.assertEqual(logical, {i: g["order"] for g in actual for i in g["indices"]})

    @unittest.skipUnless(os.getenv("ORDER_MODELS"), "set ORDER_MODELS to the model cache")
    def test_pinned_covers(self):
        for name, unit, groups, tables, costs in (
            ("qwen", "activation", 96, 2, [[335], [19]]),
            ("qwen3", "activation", 112, 4, [[476, 2], [127], [34]]),
            ("qwen3", "individual", 196, 4, [[476, 0], [127], [34]]),
        ):
            with self.subTest(name=name, unit=unit):
                src = Path(os.environ["ORDER_MODELS"]) / MODELS[name]
                plan = self.root / "plan.json"
                archive = HERE / "orders" / f"cover-{name}-{unit}.json"
                run = subprocess.run([sys.executable, HERE / "ordercover.py", src, plan, "--unit", unit,
                                      "--certificates", archive], capture_output=True, check=True)
                s = json.loads(run.stdout)
                self.assertEqual(s["groups"], groups)
                self.assertEqual(s["tables"], tables)
                self.assertEqual([w["moved"] for w in s["widths"]], costs)
                self.assertEqual(s["minimum"], sum(map(sum, costs)))
                if name == "qwen3" and unit == "activation":
                    entries = json.loads(plan.read_bytes())["groups"]
                    self.assertEqual([e["indices"] for e in entries if e["table"] == 1],
                                     [[419, 423], [1109, 1113]])

    @unittest.skipUnless(os.getenv("ORDER_MODELS"), "set ORDER_MODELS to the model cache")
    def test_pinned_models(self):
        for name, group, expected in (
            ("qwen", "activation", (96, 168, 715, 0, 658, 665, 7)),
            ("qwen3", "activation", (112, 196, 2283, 0, 1900, 1909, 6)),
            ("qwen", "individual", (168, 168, 715, 0, 697, 711, 14)),
            ("qwen", "width", (2, 168, 715, 0, 354, 354, 0)),
            ("mini", "activation", (24, 36, 85238, 24, 0, 0, 0)),
            ("mini", "individual", (36, 36, 85238, 36, 0, 0, 0)),
            ("reduced", "activation", (24, 36, 0, 0, 0, 0, 0)),
        ):
            with self.subTest(name=name, group=group):
                src = Path(os.environ["ORDER_MODELS"]) / MODELS[name]
                plan = self.root / "plan.json"
                cert = HERE / "orders" / f"{name}-{group}.json"
                run = subprocess.run([sys.executable, HERE / "orders.py", src, plan, "--group", group,
                                      "--certificates", cert], capture_output=True, check=True)
                s = json.loads(run.stdout)
                self.assertEqual((s["groups"], s["sites"], s["initial"], s["infeasible"],
                                  s["optimal_permutation_bound"], s["optimal_moved"],
                                  len(s["strict"])), expected)
                if name == "qwen" and group == "activation":
                    self.assertEqual(s["strict"], [[343], [736], [867], [1260], [1285],
                                                   [2583, 2587], [3250]])


if __name__ == "__main__":
    unittest.main()
