"""Independent exhaustive interval oracle via monotone binary searches."""

import json
import subprocess
import unittest
from fractions import Fraction
from pathlib import Path

BINARY = Path(__file__).resolve().parents[1] / ".lake/build/bin/qfit"
INPUTS = range(-128, 128)
MAX_M = (1 << 31) - 1


def clip(y):
    return max(-128, min(127, y))


def invoke(*args, table="", code=0):
    result = subprocess.run([BINARY, *map(str, args)], input=table, capture_output=True,
                            text=True, timeout=20)
    if result.returncode != code:
        raise AssertionError(f"{args} returned {result.returncode}, expected {code} {result.stderr}")
    return json.loads(result.stdout) if result.stdout else None


def oracle(want, iz, oz):
    """Seek both breakpoints of each clipped monotone row without rearranging inequalities."""
    intervals = []
    for s in range(62, 1, -1):
        bias = 1 << (s - 1)
        if not (-bias <= -128 - iz and 127 - iz < bias):
            continue
        lo, hi = 1, MAX_M
        for x, y in zip(INPUTS, want, strict=True):
            v = x - iz
            direction = 1 if v >= 0 else -1

            def first_at_least(target):
                left, right = lo, hi + 1
                while left < right:
                    mid = (left + right) // 2
                    observed = clip(((v * mid + bias) >> s) + oz)
                    if direction * observed >= target:
                        right = mid
                    else:
                        left = mid + 1
                return left

            lo, hi = first_at_least(direction * y), first_at_least(direction * y + 1) - 1
            if hi < lo:
                break
        if lo <= hi:
            intervals.append({"shift": s, "min_multiplier": lo, "max_multiplier": hi})
    return intervals


class Fit(unittest.TestCase):
    def check_table(self, values, iz, oz, ratio=None):
        intervals = oracle(values, iz, oz)
        code = 0 if intervals else 1
        raw = " \n".join(map(str, values))
        table = invoke("table", iz, oz, table=raw, code=code)
        self.assertEqual(table["intervals"], intervals)
        self.assertEqual(table["parameter_pairs"], sum(
            p["max_multiplier"] - p["min_multiplier"] + 1 for p in intervals))
        if ratio:
            report = invoke("ratio", *ratio, iz, oz, code=code)
            self.assertEqual(report["intervals"], intervals)
            self.assertEqual(report["candidate"], table["candidate"])
        if intervals:
            candidate = table["candidate"]
            self.assertEqual(candidate["multiplier"], intervals[0]["min_multiplier"])
            self.assertEqual(candidate["shift"], intervals[0]["shift"])
            m, s = candidate["multiplier"], candidate["shift"]
            expected = [clip((((x - iz) * m + (1 << (s - 1))) >> s) + oz) for x in INPUTS]
            self.assertEqual(expected, values)
        else:
            self.assertIsNone(table["candidate"])

    def test_rational_and_table(self):
        cases = [
            (1, 2, 0, 0), (3, 256, 0, 0), (1, 3, 0, 0), (9, 7, -13, 4),
            (19, 4, -128, 127), (1, 1 << 50, 127, -128), (999999999, 1, -128, -127),
            (1, 256, -1, 127), (5, 8, 0, 0), (1, 1, 0, 0), (3, 2, -127, 126),
        ]
        for a, b, iz, oz in cases:
            with self.subTest(a=a, b=b, iz=iz, oz=oz):
                values = [clip(round(Fraction((x - iz) * a, b)) + oz) for x in INPUTS]
                self.check_table(values, iz, oz, (a, b))

    def test_no_fixed_point_and_nonmonotone(self):
        self.check_table([2] * 256, 0, 0)
        self.check_table([0, 1] * 128, -3, 1)

    def test_errors(self):
        for args in [("ratio", 1, 0, 0, 0), ("ratio", -1, 1, 0, 0), ("table", 128, 0),
                     ("ratio", 1, 3, 0, -129), (), ("ratio", 1, 2)]:
            self.assertIsNone(invoke(*args, code=2))
        for text in ["0 " * 255, "0 " * 257, "bad " * 256, "0 " * 255 + "128"]:
            self.assertIsNone(invoke("table", 0, 0, table=text, code=2))


if __name__ == "__main__":
    unittest.main()
