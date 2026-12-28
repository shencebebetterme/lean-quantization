"""Corruption tests for the three uniform ONNX corrections. Requires Lean only."""

from pathlib import Path
import struct
import subprocess
import tempfile
import unittest

import guard_proof as g


class TestGuard(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.meta = g.metadata()
        cls.data = g.unpack()
        cls.groups = g.groups(cls.meta)
        cls.expected = g.verify(cls.meta, cls.data, cls.groups)
        subprocess.run(["lake", "--wfail", "build", "Quantization.Choice"], cwd=g.ROOT, check=True)

    def test_sections(self):
        records = self.groups | {"residual": list(self.groups["residual"])}
        raw = bytearray(records["residual"][17])
        raw[4] ^= 1
        records["residual"][17] = bytes(raw)
        with self.assertRaisesRegex(ValueError, "shared"):
            g.verify(self.meta, self.data, records)
        with self.assertRaisesRegex(ValueError, "boundaries"):
            g.verify(self.meta | {"lengths": list(reversed(self.meta["lengths"]))}, self.data, self.groups)

    def test_xor(self):
        inputs = b"\x03\x00\xab\x00"
        outputs = b"\xfa\x01\xab\x00"
        self.assertEqual(g.xor(inputs, g.xor(inputs, outputs)), outputs)
        with self.assertRaisesRegex(ValueError, "length"):
            g.xor(inputs, outputs[:-1])

    def test_lean(self):
        with tempfile.TemporaryDirectory(prefix="guard-negative-") as tmp:
            work = Path(tmp)
            for key, index, value in (
                ("points.u8", 1, bytes([0])),
                ("row.i32", 1, bytes([255])),
                ("pair.i32", 4*62, struct.pack("<i", 0)),
                ("exact.i32", 4*62, struct.pack("<i", 0)),
                # Keep the unrestricted winner, shrink its margin to < 1/2.
                ("scores.f32", 4*(g.VOCAB-1), struct.pack("<f", 19.3)),
            ):
                with self.subTest(key=key):
                    data = bytearray(self.data[key])
                    if data[index:index+len(value)] == value:
                        data[index] ^= 1
                    else:
                        data[index:index+len(value)] = value
                    result = g.lean(self.data | {key: data}, work)
                    self.assertEqual(result.returncode, 1)
                    self.assertEqual(result.stdout, "")


if __name__ == "__main__":
    unittest.main()
