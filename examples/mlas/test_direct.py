"""Replay and mutate the original-layout interventions without model downloads."""

from pathlib import Path
import struct
import subprocess
import tempfile
import unittest

import direct as d


class TestDirect(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = d.manifest()["cases"]
        cls.data = d.check_all(cls.cases)
        subprocess.run(["lake", "--wfail", "build", "Quantization.Choice", "Quantization.Pair.Zero"],
                       cwd=d.ROOT, check=True)

    def test_positions(self):
        self.assertEqual(sum(len(d.positions(i)) for i in d.GROUPS), 42)
        for key, expected in [("guest", [6, 3, 6, 0, 0]), ("native", [7, 4, 6, 1, 0])]:
            counts = []
            for i in d.GROUPS:
                case = self.cases[str(i)]
                counts.append(sum(case[key][str(r)]["answer"] == case["gold"] for r in d.positions(i)))
            self.assertEqual(counts, expected)

    def test_integer_payload(self):
        for i in d.GROUPS:
            case = self.cases[str(i)]
            integers, scores = d.unpack(i)
            with self.assertRaisesRegex(ValueError, "length"):
                d.verify(i, case, integers[:-1], scores)
            with self.assertRaisesRegex(ValueError, "checksum"):
                d.verify(i, case, integers[:-1]+bytes([integers[-1] ^ 1]), scores)
            if i in d.KEY:
                with self.assertRaisesRegex(ValueError, "vocabulary"):
                    d.verify(i, case, integers, scores | {-1: scores[d.KEY[i]]})

    def test_lean(self):
        with tempfile.TemporaryDirectory(prefix="direct-negative-") as tmp:
            work = Path(tmp)
            d.lean(self.data, work).check_returncode()
            sample = self.data[3]
            for name, offset, body in (
                ("activation.u8", 78*d.WIDTH+5, bytes([254])),
                ("after.i32", 0, struct.pack("<i", -1)),
                ("after.i32", 4*(78*d.COLS+62), struct.pack("<i", 1134)),
                ("logits.f32", 4*425, struct.pack("<f", 11.0)),
                ("logits.f32", 4*(d.VOCAB-1), struct.pack("<f", float("nan"))),
                ("logits.f32", 4*(d.VOCAB-1), struct.pack("<f", 15.59)),
            ):
                with self.subTest(file=name, offset=offset):
                    altered = bytearray(sample[name])
                    altered[offset:offset+len(body)] = body
                    result = d.lean(self.data | {3: sample | {name: altered}}, work)
                    self.assertEqual(result.returncode, 1)
                    self.assertEqual(result.stdout, "")


if __name__ == "__main__":
    unittest.main()
