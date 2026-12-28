"""Exercise qgreedy on small files, including invalid claims and FP edge cases."""

import json
from pathlib import Path
import random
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


class TestRows(unittest.TestCase):
    def verify(self, expected, data, ids, vocab=4, block=2):
        with tempfile.TemporaryDirectory(prefix="rows-") as tmp:
            logits, pred = Path(tmp) / "logits.f32", Path(tmp) / "pred.i32"
            logits.write_bytes(data)
            pred.write_bytes(ids)
            result = subprocess.run([EXE, "--rows", logits, pred, str(vocab), str(block)],
                                    text=True, capture_output=True)
        self.assertEqual(result.returncode, 0 if expected else 1, result.stderr)
        payload = json.loads(result.stdout)
        self.assertIs(payload["accepted"], expected)
        self.assertEqual(payload["vocab"], vocab)
        if expected:
            rows = len(ids) // 4
            self.assertEqual(payload["rows"], rows)
            self.assertEqual(payload["blocks"], (rows + block - 1) // block)
        return payload

    def test_independent_rows_and_last_partial_block(self):
        data = b"".join(struct.pack("<4I", *row) for row in (
            (0, 1, 2, 3), (0x80000000, 0, 0xff7fffff, 0x80000001),
            (0x80800000, 0x807fffff, 0x80000001, 0x80000001),
            (0x7f7fffff, 0x7f7fffff, 0, 0), (0, 0x80000000, 0x80000000, 0)))
        ids = struct.pack("<5i", 3, 0, 2, 0, 0)
        for block in (1, 2, 5, 6):
            self.verify(True, data, ids, block=block)
        for bad in (-1, 1, 4, 2**31 - 1):
            result = self.verify(False, data, ids[:-4] + struct.pack("<i", bad))
            self.assertEqual((result["blocks"], result["rows"]), (2, 4))
        self.verify(True, struct.pack("<f", -1.), struct.pack("<i", 0), vocab=1)

    def test_finiteness_and_extent(self):
        good = struct.pack("<4f", -1, 1, 0, 0)
        ids = struct.pack("<i", 1)
        for bits in (0x7f800000, 0xff800000, 0x7fc00000, 0xff800001):
            for index in range(4):
                data = bytearray(good)
                struct.pack_into("<I", data, index * 4, bits)
                self.verify(False, data, ids)
        for data, pred in ((b"", b""), (good, ids[:-1]), (good, ids + b"\0"),
                           (good, ids * 2), (good[:-1], ids), (good + b"\0", ids),
                           (good * 2, ids), (good * 3, ids * 2)):
            self.verify(False, data, pred)
        self.verify(False, good + good + good, ids + ids + ids + b"\0")

    def test_finite_random_bit_patterns(self):
        rng = random.Random(416)
        vocab = 211
        words = [rng.randrange(0x7f800000) | (rng.randrange(2) << 31)
                 for _ in range(vocab * 137)]
        data = struct.pack(f"<{len(words)}I", *words)
        ids = [row.index(max(row)) for row in struct.iter_unpack(f"<{vocab}f", data)]
        self.verify(True, data, struct.pack("<137i", *ids), vocab=vocab, block=31)
        ids[134] = (ids[134] + 1) % vocab
        self.verify(False, data, struct.pack("<137i", *ids), vocab=vocab, block=31)

    def test_invalid_arguments(self):
        for args in (["0"], ["-1"], [str(2**31 + 1)], ["1", "0"], ["1", str(2**65)]):
            result = subprocess.run([EXE, "--rows", "missing", "missing", *args],
                                    text=True, capture_output=True)
            self.assertEqual(result.returncode, 2)
            self.assertIn("qgreedy --rows", result.stderr)


if __name__ == "__main__":
    unittest.main()
