"""Compaction regressions. Test arithmetic, not download or hardware setup."""
import json
from pathlib import Path
import subprocess
import tempfile
import unittest

import numpy as np

from sst2 import HERE, ROOT
from compact import EXACT, POLICIES, hazard, pack, retain, unpack
from lower import residual
from proof import check_module
from residual_audit import coefficients
from results import read
from signed import COLUMNS, verify_capture


def direct(a, weights, z):
    products = a[..., None].astype("i4") * weights
    sums = products[:, ::2] + products[:, 1::2]
    return sums.clip(-32768, 32767).sum(1) - z*weights.sum(0)


class Compact(unittest.TestCase):
    def test_omitting_zeros_can_create_a_new_hazard(self):
        side = np.zeros((4, 32), "i1")
        side[1::2, 0] = [28, 120]
        self.assertFalse(np.any(hazard(side)))
        self.assertTrue(hazard(side[1::2])[0, 0])
        idx, data, count = pack(side, 16)
        self.assertEqual(count, 1)
        self.assertEqual(idx.tolist(), [[1, 0, 3, 0], [0, 0, 0, 0]])
        np.testing.assert_array_equal(unpack(4, 32, idx, data), side)
        with self.assertRaisesRegex(ValueError, "duplicated"):
            unpack(4, 32, idx % 2, data)
        with self.assertRaisesRegex(ValueError, "index"):
            unpack(4, 32, idx * 2, data)
        mutated = data.copy()
        mutated[0, 1, 0] = 1
        with self.assertRaisesRegex(ValueError, "padding"):
            unpack(4, 32, idx, mutated)
        with self.assertRaisesRegex(ValueError, "adjacency"):
            unpack(4, 32, idx, data[:, [0, 2, 1, 3], :])

    def test_roundtrip_and_budget(self):
        rng = np.random.default_rng(132)
        for k, n in ((32, 2), (128, 16), (128, 32), (384, 128)):
            a = rng.integers(0, 256, (8, k), dtype="u1")
            w = rng.integers(-128, 128, (k, n), dtype="i1")
            a[0], a[1] = 0, 255
            base, delta = residual(w)
            self.assertFalse(np.any(hazard(base)))
            for policy in POLICIES:
                kept = retain(delta, policy, "/other")
                budget = 255 * np.abs(delta.astype("i4") - kept).sum(0)
                if np.any(kept):
                    idx, parts, _ = pack(kept, 128 if policy == "wide" else 16)
                    np.testing.assert_array_equal(unpack(k, n, idx, parts), kept)
                for z in (0, 119, 255):
                    correct = (a.astype("i4") - z) @ w.astype("i4")
                    got = direct(a, base, z)
                    if np.any(kept):
                        got += np.concatenate([direct(a[:, rows], part, z)
                                               for rows, part in zip(idx, parts, strict=True)], 1)
                    self.assertTrue((np.abs(correct - got) <= budget).all())
                    if policy in EXACT:
                        np.testing.assert_array_equal(correct, got)

    def test_kernel_checks_the_gather_indices(self):
        subprocess.run(["lake", "--wfail", "build", "Quantization.Pair.Repair",
                        "Quantization.Linear.Radix"], cwd=ROOT, check=True)
        source = (HERE / "Compact.lean").read_text(encoding="utf-8") + """
namespace CheckTile
open SST2.Compact
def input : List Item := [⟨0,1,120,120,true⟩, ⟨2,3,120,120,true⟩]
def side : List Item := [⟨1,0,112,0,true⟩, ⟨3,0,112,0,true⟩]
theorem checked : Certified input side := certify (by decide +kernel) (by decide +kernel)
#print axioms checked
end CheckTile
"""
        with tempfile.TemporaryDirectory() as tmp:
            def check(text):
                check_module(Path(tmp), "TestTile", "CheckTile.checked", text.encode())

            check(source)
            # Both residual weights are the same. A bad Gather can still look plausible.
            with self.assertRaisesRegex(ValueError, "error"):
                check(source.replace("3,0,112", "1,0,112"))

    def test_serialized_coefficient_gate(self):
        class Node:
            input = ("x", "w")

        w = np.full((4, 16), 120, dtype="i1")
        base, delta = residual(w)
        idx, data, _ = pack(delta, 16)
        tensors = {"w": base, "__sst2_side_7_idx": idx, "__sst2_side_7_d": data,
                   "__sst2_side_7_zb": np.array(0, "i1")}
        exact, _ = coefficients("compact", 7, Node, w, tensors)
        np.testing.assert_array_equal(exact, w)
        data[0, 0, 0] = 0
        with self.assertRaisesRegex(ValueError, "omitted"):
            coefficients("compact", 7, Node, w, tensors)
        data[0, 0, 0] = 1
        with self.assertRaisesRegex(ValueError, "residual coefficient"):
            coefficients("compact", 7, Node, w, tensors)

    def test_recorded_profiles(self):
        root = HERE / "evidence"
        report = json.loads((root / "signed/capture.json").read_text(encoding="utf-8"))
        verify_capture(report)
        tile = json.loads((root / "signed/tile.json").read_text(encoding="utf-8"))
        pair = json.loads((root / "pair/capture.json").read_text(encoding="utf-8"))
        integers = json.loads((root / "signed/integers.json").read_text(encoding="utf-8"))
        self.assertEqual(integers["batch_starts"], [248, 520])
        self.assertEqual(integers["layers"], 38)
        records = integers["graphs"]
        self.assertEqual(set(records), {"reference", *POLICIES})
        for key, observed in records.items():
            self.assertEqual(sum(t["cells"] for t in observed["batches"]), 42479648)
            if key in (*EXACT, "reference"):
                self.assertEqual(observed, records["reference"])
            else:
                ceiling = report["profiles"]["stats"][key]["max_abs_error_bound"]
                self.assertTrue(all(0 < t["max_abs_error"] <= ceiling for t in observed["batches"]))
        self.assertEqual(tile["activation_sha256"],
                         [pair["witnesses"][name]["activation_sha256"] for name in ("single", "neighbor")])
        self.assertEqual(tile["compact_sha256"], report["profiles"]["models"]["compact"])
        self.assertEqual(tile["exact"], tile["guarded_avx2"])
        self.assertEqual(tile["naive_avx2"], [-538, -6965])
        self.assertTrue(tile["guest"]["entry_checked"])
        values = read(root / "signed/logits.csv", COLUMNS)
        self.assertEqual(values["reference"].tobytes(), read(root / "logits.csv")["ordered/recode"].tobytes())
        for key in (*EXACT, "split", "sparse"):
            self.assertEqual(values[key].tobytes(), values["reference"].tobytes())
        for key in set(POLICIES) - set(EXACT):
            self.assertFalse(np.array_equal(values[key].argmax(1), values["reference"].argmax(1)))
        report["profiles"]["stats"]["compact"]["layers"][0]["max_column_dropped_l1"] += 1
        with self.assertRaisesRegex(ValueError, "layer report"):
            verify_capture(report)

    def test_every_new_adjacency_has_a_counterexample(self):
        root = HERE / "evidence/signed"
        cases = json.loads((root / "gathers.json").read_text(encoding="utf-8"))
        stats = json.loads((root / "capture.json").read_text(encoding="utf-8"))["profiles"]
        rows = cases["witnesses"]
        self.assertEqual(cases["compact_sha256"], stats["models"]["compact"])
        self.assertEqual(cases["reference_sha256"], stats["models"]["reference"])
        self.assertEqual(len({(t["index"], t["column"]) for t in rows}), cases["columns"])
        self.assertEqual(len(rows), stats["stats"]["compact"]["repaired_adjacencies"])
        self.assertEqual(sum(t["potential"] for t in rows), cases["potential"])
        self.assertEqual(sum(t["nonpadding"] for t in rows), cases["nonpadding"])
        self.assertEqual(sum(t["observed"] is not None for t in rows), cases["observed"])
        self.assertEqual((cases["columns"], cases["observed"], cases["nonpadding"]), (32, 17, 261250))
        for t in rows:
            self.assertNotEqual(t["unguarded"], t["exact"])
            self.assertEqual(t["endpoint"], t["observed"] is None)
            self.assertEqual(t["endpoint"], t["nonpadding"] == 0)
            self.assertTrue(0 <= t["nonpadding"] <= t["potential"] <= 872*64)


if __name__ == "__main__":
    unittest.main()
