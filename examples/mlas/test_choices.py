"""Tiny ARC fixtures, including invalid gathers and first-maximum ties."""

import json
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
CODES = (362, 425, 356, 422, 468)
LOWEST = 0xff7fffff


def words(*ints):
    return struct.pack(f"<{len(ints)}I", *ints)


class TestChoices(unittest.TestCase):
    def verify(self, rows, scores, predicted, *, widths=None, expected=None, extra=b"",
               codes=CODES, passed=None):
        data = bytearray(4 * 469 * len(rows))
        for index, row in enumerate(rows):
            for j, value in enumerate(row):
                struct.pack_into("<I", data, 4 * (469 * index + codes[j]), value)
        with tempfile.TemporaryDirectory(prefix="choices-") as tmp:
            work = Path(tmp)
            if widths is None:
                widths = list(map(len, rows))
            (work / "widths.u8").write_bytes(bytes(widths))
            (work / "test.f32").write_bytes(data + extra)
            (work / "test.choices.f32").write_bytes(words(*scores))
            (work / "test.pred.i32").write_bytes(words(*predicted))
            flags = [] if passed is None else ["--codes", *map(str, passed)]
            result = subprocess.run(
                ["lake", "env", "lean", "-DwarningAsError=true", "--run", HERE / "Choices.lean",
                 *flags, "469", work, "test"], cwd=HERE.parents[1], capture_output=True, text=True)
        self.assertEqual(result.returncode, int(expected is None), result.stderr)
        if expected is None:
            self.assertEqual(result.stdout, "")
        else:
            self.assertEqual(json.loads(result.stdout), [expected])

    def test_three_four_five_choices(self):
        # Padding ties for the maximum. The third row ties at C and E.
        low = LOWEST
        a = [low] * 3
        b = [0x80000000, 0, 0x80000001, 0x80000002]
        c = [0, 1, 3, 2, 3]
        magnitude = (2**24 - 1) * 2**253
        self.verify([a, b, c], [low] * 5 + b + [low] + c, [0, 0, 2],
                    expected=[[0, *([-magnitude] * 3)], [0, 0, 0, -1, -2], [2, *c]])

    def test_bad_selection_or_answer(self):
        row = [3, 2, 3, 0]
        scores = [*row, LOWEST]
        self.verify([row], scores, [2])  # Tie must go to A, despite C's lower token ID.
        self.verify([row], scores, [4])
        self.verify([row], [3, 1, 3, 0, LOWEST], [0])
        self.verify([row], [*row, 0], [0])
        self.verify([[0x7f800000, 0, 1]], [0x7f800000, 0, 1, LOWEST, LOWEST], [0])

    def test_wrong_extent(self):
        row = [0, 1, 2]
        self.verify([row], [*row, LOWEST, LOWEST], [2], extra=b"\0")
        self.verify([row], [*row, LOWEST, LOWEST], [])
        self.verify([row], [0, 1, LOWEST, LOWEST, LOWEST], [1], widths=[2])

    def test_configurable_tokens(self):
        row = [5, 4, 1]
        codes = (468, 7, 0, 10, 9)
        self.verify([row], [*row, LOWEST, LOWEST], [0], codes=codes, passed=codes,
                    expected=[[0, *row]])
        for invalid in ((468, 7, 0, 9, 9), (468, 7, 0, 10, 469), (0, 7, 468, 10, 9)):
            self.verify([row], [*row, LOWEST, LOWEST], [0], codes=codes, passed=invalid)


if __name__ == "__main__":
    unittest.main()
