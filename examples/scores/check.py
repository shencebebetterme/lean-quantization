"""Offline boundary, mutation and multi-block replay tests. No model download."""

import json
import os
from pathlib import Path
import random
import struct
import subprocess
import tempfile
import unittest

import replay
from score_export import FILES, confirm_inputs


def fixture():
    zero_tie = (1 << 63, 0, 0xc000000000000000)
    negatives = (0xc000000000000000, 0xbff0000000000000, 0xbff0000000000000)
    tiny = (0, 1 << 63, 1)
    boundary = (0xffefffffffffffff, 0x0010000000000000, 0x7fefffffffffffff)
    cases = [
        (zero_tie, negatives, 0, 1, 0),
        (negatives, tiny, 1, 2, 2),
        (boundary, zero_tie, 2, 0, 1),
        (tiny, boundary, 2, 2, 2),
    ]
    out = {k: bytearray() for k in FILES}
    # Three uneven blocks. The list of changes itself spans multiple blocks.
    for x, y, p, q, label in (cases * 21)[:83]:
        values = (struct.pack("<3Q", *x), struct.pack("<3Q", *y),
                  bytes([p]), bytes([q]), bytes([label]))
        for k, v in zip(FILES, values):
            out[k].extend(v)
    return {k: bytes(v) for k, v in out.items()}


class ReplayTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        subprocess.run(["lake", "--wfail", "build", "Quantization.ScoreCohort"],
                       check=True, cwd=replay.ROOT)
        subprocess.run(["lake", "env", "lean", "-DwarningAsError=true", replay.HERE / "Edges.lean"],
                       check=True, cwd=replay.ROOT)
        cls.files = fixture()

    def test_sample(self):
        saved = json.loads((replay.HERE / "sample.json").read_text(encoding="utf-8"))
        self.assertEqual(saved["ids"], [1, 3, 93, 138])
        files = {k: bytes.fromhex("".join(saved["hex"][k])) for k in FILES}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            for name, data in files.items():
                (path / name).write_bytes(data)
            records = replay.rows(replay.read_inputs(path, 77), 77)
            self.assertEqual([r[2:] for r in records],
                             [(11, 11, 11), (12, 11, 11), (32, 67, 32), (34, 63, 17)])
            # The four-row proof uses local positions 0..3.
            summary = dict(rows=4, recodeCorrect=2, rawCorrect=2,
                           changes=[1, 2, 3], regressions=[2], improvements=[1], wrongSwitches=[3])
            replay.prove(path, files, 77, records, summary)

    def test_snapshot(self):
        reference = json.loads((replay.HERE / "banking77.json").read_text(encoding="utf-8"))
        self.assertTrue(replay.banking77(reference, True))
        for key in FILES:
            altered = dict(reference, sha256={**reference["sha256"], key: "0"*64})
            with self.assertRaisesRegex(ValueError, "snapshot mismatch"):
                replay.banking77(altered, True)
            if key.endswith(".scores.bin"):
                self.assertFalse(replay.banking77(altered, False))
            else:
                with self.assertRaisesRegex(ValueError, "snapshot mismatch"):
                    replay.banking77(altered, False)

    def test_shapes(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            for name, data in self.files.items():
                (path / name).write_bytes(data)
            self.assertEqual(replay.read_inputs(path, 3), self.files)
            for width in (0, 2, 4, 257):
                with self.assertRaises(ValueError):
                    replay.read_inputs(path, width)
            for name, data in self.files.items():
                for invalid in (data[:-1], data + b"\0", b""):
                    (path / name).write_bytes(invalid)
                    with self.assertRaises(ValueError):
                        replay.read_inputs(path, 3)
                (path / name).write_bytes(data)

    def test_multi_block(self):
        records = replay.rows(self.files, 3)
        expected = dict(rows=83, recodeCorrect=41, rawCorrect=41,
                        changes=[i for i in range(83) if i % 4 != 3],
                        regressions=list(range(0, 83, 4)),
                        improvements=list(range(1, 83, 4)),
                        wrongSwitches=list(range(2, 83, 4)))
        self.assertEqual(replay.summarize(0, records), expected)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            evidence = replay.prove(path, self.files, 3, records, expected)
            self.assertTrue(evidence["exportBytesEqual"])
            # Compare the same proof to modified inputs. Flipping even one
            # low bit in a losing score must be detected by the byte check.
            with (path / "export.jsonl").open("rb") as stream:
                for key, data in self.files.items():
                    changed = bytearray(data)
                    changed[16 if key.endswith(".scores.bin") else 0] ^= 1
                    stream.seek(0)
                    with self.assertRaisesRegex(ValueError, "exact bytes"):
                        confirm_inputs(stream, 3, {**self.files, key: changed}, expected)
                stream.seek(0)
                swapped = dict(expected, regressions=expected["improvements"])
                with self.assertRaisesRegex(ValueError, "summary"):
                    confirm_inputs(stream, 3, self.files, swapped)
                stream.seek(0)
                with self.assertRaisesRegex(ValueError, "class count"):
                    confirm_inputs(stream, 2, self.files, expected)

    def test_bad_predictions_rejected_in_kernel(self):
        mutations = [
            ("recode.pred.bin", b"\x01"),  # later +0 tied with -0
            ("raw.pred.bin", b"\x02"),     # later -1 tied with -1
            ("raw.pred.bin", b"\x00"),     # smaller finite score
            ("labels.bin", b"\x03"),       # class outside [0, 3)
            ("recode.scores.bin", struct.pack("<Q", 0x7ff0000000000000)),
            ("raw.scores.bin", struct.pack("<Q", 0xfff8000000000001)),
        ]
        for key, prefix in mutations:
            with self.subTest(key=key, prefix=prefix), tempfile.TemporaryDirectory() as tmp:
                changed = dict(self.files)
                changed[key] = prefix + changed[key][len(prefix):]
                record = replay.rows(changed, 3)[:1]
                src = Path(tmp) / "Invalid.lean"
                src.write_text(replay.source(3, record, replay.summarize(0, record)), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, r"(?s)decide.*verify 3 0 block0.*is false"):
                    replay.run(tmp, "lean", f"--root={tmp}", src)


    @unittest.skipUnless(os.environ.get("SCORE_STRESS") == "1", "set SCORE_STRESS=1 for 3080 rows")
    def test_dense(self):
        # Every prediction differs. Nonpositive scores cover a wide range of
        # exponents and include later ties between oppositely signed zeros.
        rng = random.Random(219)
        files = {}
        for shift, key in enumerate(("recode", "raw")):
            scores, predictions = bytearray(), bytearray()
            sign = 1 << 63
            for i in range(3080):
                j = (i + shift) % 77
                row = [sign | rng.randrange(2, 0x7ff0000000000000) for _ in range(77)]
                row[j] = sign + 1
                if i % 7 == 0 and j < 76:
                    row[j+1] = row[j]
                if i % 11 == 0:
                    row[j] = sign
                    if j < 76:
                        row[j+1] = 0
                predictions.append(j)
                scores.extend(struct.pack("<77Q", *row))
            files[f"{key}.pred.bin"] = bytes(predictions)
            files[f"{key}.scores.bin"] = bytes(scores)
        files["labels.bin"] = bytes((i + i % 3) % 77 for i in range(3080))
        records = replay.rows(files, 77)
        result = replay.summarize(0, records)
        self.assertEqual(result["changes"], list(range(3080)))
        with tempfile.TemporaryDirectory() as tmp:
            replay.prove(Path(tmp), files, 77, records, result)


if __name__ == "__main__":
    unittest.main()
