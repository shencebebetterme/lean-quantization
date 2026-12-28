"""Negative Lean checks for the generated ImageNetV2 certificate. No model or images."""

import os
from pathlib import Path
import subprocess
import tempfile
import unittest

from certify import ROOT, connect, fields, generate, nanoda, pack_score, replay_module, setup
from protocol import ALL, CPU, WIDTH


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
        setup(cls.path)
        source = cls.path / "Observed.lean"
        generate([sample(ALL)] * 101, source)
        cls.good = source.read_text(encoding="utf-8")
        replay_module(cls.path, "Observed")
        nanoda(cls.path, "Observed", ["Observed.checked", "Observed.each", "Observed.counts"])

    @classmethod
    def tearDownClass(cls):
        if cls.env is None:
            os.environ.pop("LEAN_PATH", None)
        else:
            os.environ["LEAN_PATH"] = cls.env
        cls.workspace.cleanup()

    def reject(self, original, mutation, expected="decide"):
        self.assertIn(original, self.good)
        source = self.path / "Tampered.lean"
        source.write_text(self.good.replace(original, mutation, 1), encoding="utf-8")
        result = subprocess.run(["lake", "env", "lean", "-j1", "-R", str(self.path), str(source)],
                                cwd=ROOT, capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(expected, (result.stdout + result.stderr).lower())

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
