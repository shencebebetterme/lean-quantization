"""Negative Lean checks for the generated ImageNetV2 certificate. No model or images."""

import os
from pathlib import Path
import subprocess
import tempfile
import unittest

from certify import (ROOT, annotation, connect, export_stem, fields, generate, nanoda, pack_score,
                     parameters, replay_module, setup)
from protocol import ALL, CPU, STEM, WIDTH, WITNESS
from witnesses import COUNTS, Cases


def sample(modes):
    tied = bytes([0, 9, 9]) + bytes(WIDTH - 3)
    moved = bytes([0, 8, 10]) + bytes(WIDTH - 3)
    return dict(zip(modes, (tied, moved, tied, tied, tied), strict=True))


class Certificates(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.workspace = tempfile.TemporaryDirectory()
        cls.path = Path(cls.workspace.name)
        cls.env = os.environ.get("LEAN_PATH")
        setup(cls.path, stem=True)
        cls.deployed = (cls.path / "Compiled.lean").read_text(encoding="utf-8")
        cls.catalog = (cls.path / "Catalog.lean").read_text(encoding="utf-8")
        cls.sweep = (cls.path / "Sweep.lean").read_text(encoding="utf-8")
        cls.sparse = (cls.path / "Specialized.lean").read_text(encoding="utf-8")
        source = cls.path / "Observed.lean"
        generate([sample(ALL)] * 101, source)
        cls.good = source.read_text(encoding="utf-8")
        replay_module(cls.path, "Observed")
        nanoda(cls.path, "Observed", ["Observed.checked", "Observed.each", "Observed.counts"])
        # One measured scalar discrepancy with a synthetic tied pair of score vectors.
        raw = COUNTS.pack(1, 2, 3) + WITNESS.pack(5, 114082, 6, 5, 1286660403, 40,
                                                 983130563, 1124433920)
        row = sample(STEM)
        tag = annotation(raw, row, 0, Cases(parameters()))
        generate([row], source, STEM, tags=[tag])
        cls.paired = source.read_text(encoding="utf-8")
        replay_module(cls.path, "Observed")
        nanoda(cls.path, "Observed", ["Observed.joint", "Observed.transitions"])

    @classmethod
    def tearDownClass(cls):
        if cls.env is None:
            os.environ.pop("LEAN_PATH", None)
        else:
            os.environ["LEAN_PATH"] = cls.env
        cls.workspace.cleanup()

    def reject(self, original, mutation, expected="decide", *, paired=False, proof=None):
        good = proof or (self.paired if paired else self.good)
        self.assertIn(original, good)
        source = self.path / "Tampered.lean"
        source.write_text(good.replace(original, mutation, 1), encoding="utf-8")
        result = subprocess.run(["lake", "env", "lean", "-j1", "-R", str(self.path), str(source)],
                                cwd=ROOT, capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(expected, (result.stdout + result.stderr).lower())

    def test_exported_stem_imports(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)
            export_stem(self.path, dest)
            names = {p.stem for p in dest.glob("*.lean")}
            self.assertTrue({"Cases", "Specialized", "Paired", "Rank"} <= names)
            for name in names:
                lines = (dest / f"{name}.lean").read_text(encoding="utf-8").splitlines()
                for line in lines:
                    if line.startswith("import ") and not line.startswith("import Quantization."):
                        self.assertIn(line.split()[1], names, f"missing import in {name}")

    def test_incomplete_sweep(self):
        self.reject("batch < 52", "batch < 51", expected="omega", proof=self.sweep)

    def test_omitted_rare_case(self):
        self.reject("⟨31413, 1073741824, -1⟩", "⟨1073741824, 1073741824, 0⟩", proof=self.sparse)

    def test_wrong_sparse_direction(self):
        self.reject("⟨114082, 168773, 1⟩", "⟨114082, 168773, -1⟩", proof=self.sparse)

    def test_spurious_sparse_hit(self):
        self.reject("⟨66661, 1073741824, -1⟩", "⟨66661, 66662, -1⟩", proof=self.sparse)

    def test_missing_discrepancy(self):
        self.reject("(10, 31413)", "(10, 31414)", proof=self.catalog)

    def test_wrong_probe_patch(self):
        self.reject("[-128, -128, -127", "[-127, -128, -127", proof=self.catalog)

    def test_wrong_lookup_boundary(self):
        self.reject("157, 471, 785", "157, 472, 785", proof=self.deployed)

    def test_shifted_gather(self):
        self.reject("1752495685, 39, 0⟩", "1752495685, 39, 1⟩", proof=self.deployed)

    def test_corrupt_scale_decimal(self):
        self.reject("39847137, 12500000000", "39847140, 12500000000", proof=self.deployed)

    def test_false_winner_under_tie(self):
        self.reject("⟨v0, 1, 0⟩", "⟨v0, 2, 0⟩")

    def test_wrong_rank(self):
        self.reject("⟨v1, 2, 1⟩", "⟨v1, 2, 0⟩")

    def test_changed_repair(self):
        self.reject("v0, v0, 2, 0⟩", "v1, v0, 2, 0⟩")

    def test_false_distance(self):
        self.reject("v0, v0, 2, 0⟩", "v0, v0, 1, 0⟩")

    def test_reset_class_index(self):
        self.reject("Checked 100 block100", "Checked 99 block100")

    def test_forged_total(self):
        self.reject("def totals : Summary := ⟨101,", "def totals : Summary := ⟨102,", "type mismatch")

    def test_wrong_observed_code(self):
        self.reject("114082, 6, 5⟩", "114082, 7, 5⟩", paired=True)

    def test_missing_lane(self):
        self.reject("⟨1, some ⟨4, 114082, 6, 5⟩⟩", "⟨1, none⟩", paired=True)

    def test_untied_claim_under_tie(self):
        self.reject("⟨1, ⟨1, 1, 0⟩, ⟨0, 0, 0⟩⟩", "⟨1, ⟨1, 1, 0⟩, ⟨1, 1, 0⟩⟩", paired=True)

    def test_guard_bits_only(self):
        row = bytes(i % 256 for i in range(WIDTH))
        for tag in (0, 5, 50000, 65535):
            value = int(pack_score(row, tag), 16)
            self.assertEqual(bytes((value >> (10 * i)) & 255 for i in range(WIDTH)), row)
        with self.assertRaises(ValueError):
            pack_score(row, 65536)

    def test_join_parts_and_labels(self):
        rows = [sample(ALL)] * 11
        parts = []
        for start in range(0, len(rows), 4):
            name = f"Part{start}"
            report = generate(rows[start:start + 4], self.path / f"{name}.lean", ALL, start)
            replay_module(self.path, name)
            parts.append((name, start, fields(report)))
        connect(parts, rows, ALL, self.path)
        replay_module(self.path, "Observed")
        nanoda(self.path, "Observed", ["Observed.checked", "Observed.counts"])

    def test_optimized_names(self):
        source = self.path / "Observed.lean"
        generate([sample(CPU)], source, CPU)
        replay_module(self.path, "Observed")


if __name__ == "__main__":
    unittest.main()
