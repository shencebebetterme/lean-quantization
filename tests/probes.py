"""Differential test of exact right-shift substitution, including saturation events."""
import json
import subprocess
import unittest
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
QAUDIT = ROOT / ".lake/build/bin/qaudit"
I8 = range(-128, 128)


def observe(y):
    clipped = max(-128, min(127, y))
    return clipped, y != clipped


class Probes(unittest.TestCase):
    def test_half_census(self):
        output = subprocess.check_output(["lake", "env", "lean", "-DwarningAsError=true", "--run",
                                          "tests/ProbeCensus.lean"], cwd=ROOT, text=True, timeout=90)
        safe_values, safe_flags = [], []
        values_changed = 0
        for iz, line in zip(I8, output.splitlines(), strict=True):
            answers = iter(map(int, line.split()))
            exact = [Fraction(x-iz, 2) for x in I8]
            rounded = [(x, round(q), int((q + Fraction(1, 2)) // 1))
                       for x, q in zip(I8, exact, strict=True)]
            for oz in I8:
                byte_diff, event_diff = set(), set()
                for x, a, b in rounded:
                    if a == b:
                        continue  # Same value and event for every output zero point.
                    lhs, rhs = observe(a+oz), observe(b+oz)
                    if lhs[0] != rhs[0]:
                        byte_diff.add(x)
                    if lhs != rhs:
                        event_diff.add(x)
                for diff, accepted in ((byte_diff, safe_values), (event_diff, safe_flags)):
                    got = next(answers)
                    if diff:
                        self.assertIn(got, diff)
                    else:
                        self.assertEqual(got, -129)
                        accepted.append((iz, oz))
                values_changed += len(byte_diff)
            self.assertIsNone(next(answers, None))
        self.assertEqual(safe_values, [(-128, 127), (-127, 127), (-126, 127), (127, -128), (127, -127)])
        self.assertEqual(safe_flags, [(127, -128)])
        self.assertEqual(values_changed, 3_487_040)
        print("1/2 census: 65,536 zero-point pairs × 256 inputs, 5 byte-safe pairs, 1 flag-safe pair")

    def test_cli(self):
        # Every exponent representable by an exact positive right shift,
        # plus all five byte-safe half profiles and nearby failures.
        offsets = [(0, 0), (-128, 127), (-126, 126), (127, -127), (125, -128), (42, -13)]
        cases = [(k, *offsets[k % len(offsets)]) for k in range(1, 63)]
        cases += [(1, iz, oz) for iz, oz in [
            (-128, 127), (-127, 127), (-126, 127), (-125, 127),
            (127, -128), (127, -127), (127, -126), (0, 127), (0, 0)]]
        for k, iz, oz in cases:
            shift = min(30 + k, 62)
            params = (1 << (shift-k), shift, iz, oz)
            values, events = {}, {}
            for x in I8:
                q = Fraction(x-iz, 1 << k)
                even, se = observe(round(q)+oz)
                up, su = observe((q + Fraction(1, 2)) // 1 + oz)
                if even != up:
                    values[x] = dict(x=x, onnx=even, tosa=up, corrected=even)
                if (even, se) != (up, su):
                    events[x] = dict(x=x, rne=even, rnu=up, rne_saturated=se, rnu_saturated=su)
            r = subprocess.run([QAUDIT, "probes", *map(str, params)], capture_output=True, timeout=10)
            self.assertEqual(r.returncode, int(bool(events)), (params, r.stderr))
            result = json.loads(r.stdout)
            self.assertEqual(result["denominator"], 1 << k)
            self.assertEqual(result["byte_equivalent"], not values)
            self.assertEqual(result["equivalent"], not events)
            h = 1 << (k-1)
            probes = [x for x in (iz+h, iz-3*h) if x in I8]
            self.assertEqual(result["probe_inputs"], probes)
            for name, failures in (("byte_witness", values), ("rvv_witness", events)):
                if failures:
                    x = result[name]["x"]
                    self.assertIn(x, probes)
                    self.assertEqual(result[name], failures[x])
                else:
                    self.assertIsNone(result[name])
        for m, shift in [(1 << 30, 30), (3 << 29, 31), (3 << 29, 37), (1, 7)]:
            result = subprocess.run([QAUDIT, "probes", str(m), str(shift), "0", "0"],
                                    capture_output=True, timeout=10)
            self.assertEqual((result.returncode, result.stdout), (2, b""))


if __name__ == "__main__":
    unittest.main()
