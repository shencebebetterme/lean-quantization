#!/usr/bin/env python3
"""Test projected optimality replay and its binding to the real small matrices."""

from copy import deepcopy
import json
from pathlib import Path
import subprocess
import tempfile
import unittest

import check_witness
import graph_witness as graph
import orders
import witness


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        subprocess.run(["lake", "--wfail", "build", "Quantization.Pair.OrderGraphReplay"],
                       cwd=witness.ROOT, check=True)

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.here = Path(folder.name)

    def check(self, case, expected):
        path, archive = check_witness.model(self.here, case)
        src, dest = self.here / "cover.json", self.here / "edges.json"
        orders.save(src, archive)
        bound = graph.replay(src, dest, path, save=True)
        self.assertTrue(bound["model_bound"])
        path.unlink()
        keep = self.here / "export"
        offline = graph.replay(src, dest, keep=keep)
        self.assertEqual(offline, dict(bound, model_bound=False))
        self.assertTrue(offline["groups"][0]["exact_sparse"])
        self.assertEqual((offline["lower_bound"], offline["minimum_nonidentity"],
                          offline["minimum_changed_sites"]), (expected, 2, 2))
        edges = json.loads(dest.read_text())["groups"][0]["edges"]
        entry = archive["groups"][0]
        info, demands, extra = graph.select(entry, edges)
        self.assertEqual(graph.edges_used(info, demands, extra, projected=True), edges)
        with (keep / str(entry["k"]) / "export.jsonl").open("rb") as stream:
            reader = witness.Reader(stream)
        self.assertEqual(reader.recover(info, extra, project=True), (demands, extra))
        sparse = reader.thms["OrderReplay.sparse"]
        reader.thms["OrderReplay.sparse"] = reader.thms["OrderReplay.graph"]
        with self.assertRaisesRegex(ValueError, "Graph.Optimal"):
            reader.recover(info, extra, project=True)
        reader.thms["OrderReplay.sparse"] = sparse
        reader.thms["OrderReplay.graph"] = reader.thms["OrderReplay.checked"]
        with self.assertRaisesRegex(ValueError, "Graph.Decision"):
            reader.recover(info, extra, project=True)
        with self.assertRaisesRegex(ValueError, "sorted edges"):
            graph.select(entry, edges[::-1])
        swapped = deepcopy(entry)
        swapped["owners"].reverse()
        with self.assertRaisesRegex(ValueError, "forbidden"):
            graph.select(swapped, edges)
        # Both original tables are nonidentity. Swapping them preserves the
        # three numerical totals while introducing a forbidden edge. Require
        # Lean to reject this assignment independently of graph.select.
        folder = keep / str(entry["k"])
        lean = folder / "Swap.lean"
        name = "star" if info["kind"] == "star" else "families"
        m = entry["k"] // 2
        lean.write_text(f"""import OrderReplay
open OrderReplay
example : {witness.GRAPH}check {m} {expected} 2 2
    ({witness.GRAPH}{name} {m} demands visits {name}) plans owners.reverse = false :=
  by decide +kernel
""")
        witness.run(folder, "lean", "-DwarningAsError=true", f"--root={folder}", lean)
        with self.assertRaisesRegex(ValueError, "canonical"):
            altered = demands.copy()
            i = next(i for i, t in enumerate(altered) if t)
            altered[i] ^= 1
            graph.edges_used(info, altered, extra, projected=True)
        src.write_text(src.read_text() + "\n")
        with self.assertRaisesRegex(ValueError, "do not match"):
            graph.replay(src, dest)

    def test_catalogue(self):
        folder = Path(__file__).resolve().parent / "orders"
        cases = {
            "granite-activation": (0, 0, 0, 0),
            "qwen-activation": (386, 354, 2, 76),
            "qwen3-activation": (1768, 639, 4, 97),
            "qwen3-individual": (730, 637, 3, 162),
            "helium-activation": (8208, 382, 3, 72),
        }
        for name, expected in cases.items():
            with self.subTest(name=name):
                source = folder / f"cover-{name}.json"
                archive = json.loads(source.read_text())
                proof = json.loads((folder / f"graph-{name}.json").read_text())
                self.assertEqual(proof["cover_sha256"], orders.file_hash(source))
                totals = [0, 0, 0, 0]
                for entry, block in zip(archive["groups"], proof["groups"], strict=True):
                    self.assertEqual(entry["k"], block["k"])
                    info, data, extra = graph.select(entry, block["edges"])
                    self.assertEqual(graph.edges_used(info, data, extra, True), block["edges"])
                    totals[0] += len(block["edges"])
                    totals[1] += info["moved"]
                    totals[2] += info["minimum_nonidentity"]
                    totals[3] += info["minimum_changed_sites"]
                self.assertEqual(tuple(totals), expected)

    def test_star(self):
        self.check("CoverProof", 4)

    def test_family(self):
        self.check("ClauseProof", 5)


if __name__ == "__main__":
    unittest.main()
