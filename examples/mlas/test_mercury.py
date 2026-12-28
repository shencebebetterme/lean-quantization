"""Negative tests for the standalone Mercury bundle. Requires Lean only."""

from pathlib import Path
import struct
import subprocess
import tempfile
import unittest

import mercury as m


class MercuryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.meta, cls.payload, cls.scores = m.unpack()
        cls.data = m.verify(cls.meta, cls.payload, cls.scores)
        subprocess.run(["lake", "--wfail", "build", "Quantization.Choice", "Quantization.Pair.Zero"],
                       cwd=m.ROOT, check=True)

    def test_repeat(self):
        row = self.meta["calls"][-1] | {"logits_sha256": "0" * 64}
        meta = self.meta | {"calls": self.meta["calls"][:-1] + [row]}
        with self.assertRaisesRegex(ValueError, "different score bytes"):
            m.verify(meta, self.payload, self.scores)
        with self.assertRaisesRegex(ValueError, "archive length"):
            m.verify(self.meta, self.payload + b"\0", self.scores)

    def test_spurious_cell_after_updating_digest(self):
        changed = bytearray(self.payload)
        changed[-1] ^= 1
        row = self.meta["calls"][-1] | {"changed_sha256": m.digest(changed[-m.SIZE:])}
        meta = self.meta | {"calls": self.meta["calls"][:-1] + [row]}
        with self.assertRaisesRegex(ValueError, "unexpected correction"):
            m.verify(meta, bytes(changed), self.scores)

    def test_lean(self):
        with tempfile.TemporaryDirectory(prefix="mercury-test-") as tmp:
            result = m.lean(self.data, Path(tmp))
            result.check_returncode()
            self.assertEqual(int(result.stdout).to_bytes(44, "little"), m.packed(self.meta))
            for name, offset, body in (
                ("activation.u8", 24*m.WIDTH+17, bytes([252])),
                ("after.i32", 0, struct.pack("<i", -1)),
                ("logits.f32", 4*425, struct.pack("<f", 13.4)),
                ("logits.f32", 4*(m.VOCAB-1), struct.pack("<f", 17.0)),
                ("logits.f32", 4*(m.VOCAB-1), struct.pack("<f", 16.35)),
            ):
                with self.subTest(file=name, offset=offset, body=body):
                    data = bytearray(self.data[name])
                    data[offset:offset+len(body)] = body
                    result = m.lean(self.data | {name: data}, Path(tmp))
                    self.assertEqual(result.returncode, 1)
                    self.assertEqual(result.stdout, "")


if __name__ == "__main__":
    unittest.main()
