"""Exercise captured-column and whole-matrix checkers without ORT."""

import json
from pathlib import Path
from struct import pack
import subprocess
import tempfile
import unittest

HERE = Path(__file__).resolve().parent


class TestProjection(unittest.TestCase):
    def setUp(self):
        # The first row's uncentered pair clips. The centered dot is zero.
        self.capture = {
            "a.u8": bytes([255] * 4 + [3, 7, 11, 13]),
            "ap.u8": bytes([255] * 4 + [3, 11, 7, 13]),
            "b.s8": bytes([127, 127, 0, 0]),
            "bp.s8": bytes([127, 0, 127, 0]),
            "order.u32": pack("<4I", 0, 2, 1, 3),
            "raw.i32": pack("<2i", -32003, -63500),
            "clean.i32": pack("<2i", 0, -63500),
        }

    def verify(self, expected=None, **changes):
        with tempfile.TemporaryDirectory(prefix="projection-") as tmp:
            for filename, data in (self.capture | changes).items():
                (Path(tmp) / filename).write_bytes(data)
            result = subprocess.run(
                ["lake", "env", "lean", "-DwarningAsError=true", "--run", HERE / "Projection.lean",
                 tmp, "2", "2", "255"], cwd=HERE.parents[1], capture_output=True, text=True)
        self.assertEqual(result.returncode, int(expected is None), result.stderr)
        if expected is not None:
            self.assertEqual(json.loads(result.stdout), expected)
        else:
            self.assertEqual(result.stdout, "")

    def test_both_clipping_directions(self):
        self.verify([-32003, 0])
        self.verify([32257, 0], **{
            "b.s8": pack("<4b", -128, -127, 0, 0), "bp.s8": pack("<4b", -128, 0, -127, 0),
            "raw.i32": pack("<2i", 32257, 63752), "clean.i32": pack("<2i", 0, 63752)})

    def test_inconsistent_captures(self):
        for name, data in (("raw.i32", pack("<2i", -32004, -63500)),
                           ("clean.i32", pack("<2i", 0, -63499)),
                           ("a.u8", self.capture["a.u8"][:-1]),
                           ("bp.s8", self.capture["bp.s8"] + b"\0"),
                           ("order.u32", pack("<4I", 0, 2, 1, 4)),
                           # This zero-weight activation can change without changing the dot.
                           ("ap.u8", self.capture["ap.u8"][:-1] + b"\0")):
            with self.subTest(name=name):
                self.verify(**{name: data})

    def test_repeated_channel_and_unsafe_order(self):
        # The repeated channel has weight zero and matches the captured values.
        self.verify(**{"order.u32": pack("<4I", 0, 2, 1, 2),
                       "ap.u8": self.capture["ap.u8"][:-1] + bytes([11])})
        # Both observed outputs satisfy the raw kernel, but the pairing is unsafe.
        self.verify(**{"order.u32": pack("<4I", 0, 1, 2, 3),
                       "ap.u8": self.capture["a.u8"], "bp.s8": self.capture["b.s8"],
                       "clean.i32": self.capture["raw.i32"]})


class TestOnePair(unittest.TestCase):
    def verify(self, values, *, ids=(0, 2, 1, 3), pair=0, column=0,
               mismatch=False, expected=None, invalid=False):
        def pack_rows(rows):
            return b"".join(pack("<bb", *row) for row in rows)

        with tempfile.TemporaryDirectory(prefix="one-pair-") as tmp:
            before, after, plan = [Path(tmp) / name for name in ("w.s8", "v.s8", "order.txt")]
            before.write_bytes(pack_rows(values))
            moved = [values[i] for i in ids]
            if mismatch:
                moved[-1] = (1, 1)
            after.write_bytes(pack_rows(moved))
            plan.write_text("4 2\n" + " ".join(map(str, ids)) + "\n", encoding="ascii")
            result = subprocess.run(
                ["lake", "env", "lean", "-DwarningAsError=true", "--run", HERE / "OnePair.lean",
                 before, after, plan, str(pair), str(column)], cwd=HERE.parents[1], capture_output=True, text=True)
        self.assertEqual(result.returncode, 2 if invalid else int(expected is None), result.stderr)
        if expected is None:
            self.assertEqual(result.stdout, "")
        else:
            self.assertEqual(json.loads(result.stdout), expected)

    def test_unique_unsafe_entry(self):
        w = [(127, 0), (127, 1), (0, 2), (0, 3)]
        self.verify(w, expected=[127, 127])
        self.verify([(0, 0), (1, 0), (2, -128), (3, -127)],
                    pair=1, column=1, expected=[-128, -127])
        for kwargs in (dict(pair=1), dict(column=1), dict(column=2), dict(mismatch=True),
                       dict(ids=(0, 2, 1, 2)), dict(ids=(0, 2, 1), invalid=True)):
            with self.subTest(kwargs=kwargs):
                self.verify(w, **kwargs)
        # A single swap resolves both columns, so the minimum test alone would pass.
        self.verify([(127, -128), (127, -127), (0, 0), (0, 0)])


if __name__ == "__main__":
    unittest.main()
