"""Exercise qgreedy on small files, including invalid claims and FP edge cases."""

import json
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
EXE = ROOT / ".lake/build/bin/qgreedy"


class TestGreedy(unittest.TestCase):
    def verify(self, expected, data, *ids, budget=2, vocab=4):
        with tempfile.TemporaryDirectory(prefix="greedy-") as tmp:
            path = Path(tmp) / "logits.f32"
            path.write_bytes(data)
            result = subprocess.run([EXE, "--config", str(vocab), str(budget), "2", "3",
                                     path, *map(str, ids)], text=True, capture_output=True)
        self.assertEqual(result.returncode, 0 if expected else 1, result.stderr)
        self.assertEqual(json.loads(result.stdout), dict(accepted=expected, rows=len(ids),
                                                        vocab=vocab, budget=budget, tokens=list(ids)))

    def test_first_index_and_exact_dyadics(self):
        tie = struct.pack("<4f", -0., +0., -1., -2.)
        tiny = struct.pack("<4I", 0, 1, 0x80000001, 0x80000000)
        self.verify(True, tie + tiny, 0, 1)
        self.verify(False, tie + tiny, 1, 1)
        self.verify(False, tie + tiny, 0, 0)
        self.verify(False, tie + tiny, 4, 1)
        self.verify(True, struct.pack("<4I", 0x7f7ffffe, 0x7f7fffff, 0, 0), 1, budget=1)

    def test_first_stop_or_budget(self):
        ordinary = struct.pack("<4f", 1, 0, 0, 0)
        early = struct.pack("<4f", 0, 0, 1, 1)
        end = struct.pack("<4f", 0, 0, 0, 1)
        self.verify(True, early, 2)
        self.verify(True, ordinary + end, 0, 3)
        self.verify(True, ordinary + ordinary, 0, 0)
        self.verify(False, ordinary, 0)
        self.verify(False, early + end, 2, 3)
        self.verify(False, ordinary * 2 + end, 0, 0, 3)

    def test_finiteness_and_extent(self):
        for bits in (0x7f800000, 0xff800000, 0x7fc00000, 0xff800001):
            self.verify(False, struct.pack("<4I", 0, bits, 1, 0), 2)
        valid = struct.pack("<4f", 0, 0, 1, 0)
        for data in (b"", valid[:-1], valid + b"\0", valid * 2):
            self.verify(False, data, 2)
        self.verify(False, valid, 2, budget=0)
        self.verify(False, valid, 2, vocab=0)


if __name__ == "__main__":
    unittest.main()
