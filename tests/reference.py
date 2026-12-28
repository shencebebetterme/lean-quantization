"""Black-box tests of the compiled Lean tool. Only Python's standard library is used."""

import csv
import io
import json
import random
import subprocess
import unittest
from fractions import Fraction
from pathlib import Path

BINARY = Path(__file__).resolve().parents[1] / ".lake/build/bin/qaudit"


def invoke(*args, code=0):
    run = subprocess.run([BINARY, *map(str, args)], capture_output=True, text=True, timeout=10)
    if run.returncode != code:
        raise AssertionError(f"{args} returned {run.returncode}, expected {code}\n{run.stderr}")
    return run.stdout


def cases():
    yield 1 << 30, 31, 0, 0
    yield 1 << 30, 31, 127, 0
    yield 1 << 30, 31, -128, 0
    yield 1 << 30, 31, 0, 127
    yield 1 << 30, 31, 0, -128
    yield 1 << 30, 38, -1, 127
    yield 1 << 30, 30, 0, 0
    yield 3 << 29, 31, 13, -4
    yield 1, 8, 0, 0
    yield (1 << 31) - 1, 8, 0, 0
    yield (1 << 31) - 1, 9, -128, 127
    yield (1 << 31) - 1, 62, 127, -128
    rng = random.Random(42117)
    for shift in range(9, 63):
        # Mix arbitrary ratios with frequent exact half-integer inputs.
        m = rng.randint(1, (1 << 31) - 1)
        if shift % 2 and shift < 39:
            nbits = min(shift - 1, 30)
            m = rng.randrange(1, 1 << (31 - nbits), 2) << nbits
        yield m, shift, rng.randint(-128, 127), rng.randint(-128, 127)


def clip(x):
    return max(-128, min(127, x))


class Audit(unittest.TestCase):
    def test_rows_and_json(self):
        profiles = list(cases())
        for profile in profiles:
            with self.subTest(profile=profile):
                m, s, iz, oz = profile
                rows = csv.DictReader(io.StringIO(invoke("rows", *profile)))
                self.assertEqual(rows.fieldnames, "x onnx tosa corrected rvv_rne rvv_rnu".split())
                diffs = []
                raw = 0
                rvv = []
                sticky = [False, False]
                witness = None
                for x, row in zip(range(-128, 128), rows, strict=True):
                    n = (x - iz) * m
                    src = round(Fraction(n, 1 << s))
                    dst = (n + (1 << (s - 1))) >> s
                    raw += src != dst
                    a, b = clip(src + oz), clip(dst + oz)
                    self.assertEqual(list(map(int, row.values())), [x, a, b, a, a, b])
                    self.assertIn(b - a, (0, 1))
                    es, us = (a != src + oz), (b != dst + oz)
                    sticky[0] |= es
                    sticky[1] |= us
                    if (a, es) != (b, us):
                        rvv.append({"x": x, "rne": a, "rnu": b,
                                    "rne_saturated": es, "rnu_saturated": us})
                    if a != b:
                        diffs.append(x)
                        if witness is None:
                            witness = {"x": x, "onnx": a, "tosa": b, "corrected": a}
                report = json.loads(invoke("check", *profile, code=int(bool(diffs))))
                flags = json.loads(invoke("check-rvv", *profile, code=int(bool(rvv))))
                self.assertEqual(flags["mismatch_inputs"], [w["x"] for w in rvv])
                self.assertEqual(flags["equivalent"], not rvv)
                self.assertEqual(flags["byte_equivalent"], not diffs)
                self.assertEqual(flags["first_mismatch"], rvv[0] if rvv else None)
                self.assertEqual(flags["vxsat_after_sweep"], {
                    "rne": sticky[0], "rnu": sticky[1], "repaired": sticky[0]})
                self.assertEqual(report["mismatch_inputs"], diffs)
                self.assertEqual(report["equivalent"], not diffs)
                self.assertEqual(report["first_mismatch"], witness)
                self.assertEqual(report["mismatches"], len(diffs))
                self.assertEqual(report["hidden_by_saturation"], raw - len(diffs))
                for key in ["corrected_mismatches", "rvv_rne_vs_onnx_mismatches", "rvv_rnu_vs_tosa_mismatches"]:
                    self.assertEqual(report[key], 0)
        print(f"Fraction + shift oracle passed {len(profiles)} profiles × 256 signed bytes")

    def test_cli(self):
        self.assertIn("64/256", invoke())
        self.assertEqual(invoke(), invoke("demo"))
        report = json.loads(invoke("scan", 1 << 30, 31, 0, 0))
        self.assertEqual(report["mismatch_inputs"], list(range(-127, 128, 4)))
        self.assertIn("SHIFT", invoke("--help"))
        bad = [
            ("check-rvv", 1, 63, 0, 0),
            ("scan",), ("other", 1, 31, 0, 0), ("rows", 0, 31, 0, 0),
            ("scan", 1 << 31, 31, 0, 0), ("check", 1, 63, 0, 0),
            ("rows", 1, 999999999, 0, 0), ("check", "oops", 31, 0, 0),
            ("scan", 1, 31, 128, 0), ("scan", 1, 31, 0, -129),
            ("scan", 1, 8, 1, 0), ("check", 1, 7, 0, 0),
        ]
        for args in bad:
            self.assertEqual(invoke(*args, code=2), "")


if __name__ == "__main__":
    unittest.main()
