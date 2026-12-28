"""Compare each compiled ArgMax decision with exact scores and all small perturbations."""
from fractions import Fraction
from itertools import product
import json
import random
import subprocess
import unittest

from reference import BINARY, cases, clip

HALF = (1 << 30, 31, 0, 0)


def gate(body, profile=HALF):
    return subprocess.run([BINARY, "argmax", *map(str, profile)], input=body,
                          text=True, capture_output=True, timeout=20)


def witness(row, profile, index):
    m, s, iz, oz = profile
    scale = Fraction(m, 1 << s)
    scores = [(x - iz) * scale for x in row]
    ref = [clip(round(x) + oz) for x in scores]
    direct = [clip((x + Fraction(1, 2)) // 1 + oz) for x in scores]
    first, target = ref.index(max(ref)), direct.index(max(direct))
    robust = True
    for delta in product((0, 1), repeat=len(row)):
        candidate = [x + d for x, d in zip(ref, delta, strict=True)]
        if candidate.index(max(candidate)) != first:
            robust = False
            break
    return dict(row=index, class_count=len(row), onnx=first, tosa=target, corrected=first,
                robust=robust, winner_changed=(target != first),
                mismatching_codes=sum(a != b for a, b in zip(ref, direct, strict=True)))


class Decisions(unittest.TestCase):
    def test_exact(self):
        rng = random.Random(41257)
        rows = [[1, 2], [-128], [2, 0], [-1, 1], [4, 5], [0, 0, 0], [4, 0], [127, -128, 127]]
        for i, profile in enumerate(cases()):
            extra = [[rng.randrange(-128, 128) for _ in range(k)] for k in range(1, 9)]
            with self.subTest(profile=i):
                batch = rows + extra
                expect = [witness(row, profile, j) for j, row in enumerate(batch)]
                proc = gate("\n".join(map(json.dumps, batch)), profile)
                self.assertEqual(proc.returncode, int(any(x["winner_changed"] for x in expect)),
                                 proc.stderr)
                self.assertEqual([json.loads(x) for x in proc.stdout.splitlines()], expect)

    def test_large_row(self):
        # A linear scan should not recurse once per class on the native stack.
        proc = gate(json.dumps([1] * 65535 + [6]) + "\r\n")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(json.loads(proc.stdout),
                         dict(row=0, class_count=65536, onnx=65535, tosa=65535, corrected=65535,
                              robust=True, winner_changed=False, mismatching_codes=65535))

    def test_invalid(self):
        for invalid in ("", "\n", "[]", "[", "{}", "null", "[true]", '["1"]', "[1.0]", "[1e3]",
                        "[1.5]", "[[0]]", "[0,]", "[-129]", "[128]", "[0] [1]", "[0]\n\n"):
            with self.subTest(invalid=invalid):
                proc = gate(invalid)
                self.assertEqual(proc.returncode, 2, proc.stdout)
                self.assertIn("qaudit:", proc.stderr)
        self.assertEqual(gate("[1,2]", (1, 8, 1, 0)).returncode, 2)
        proc = gate("[1,2]\n[]")
        self.assertEqual(proc.returncode, 2)
        self.assertIn("row 1", proc.stderr)
        self.assertTrue(json.loads(proc.stdout)["winner_changed"])


if __name__ == "__main__":
    unittest.main()
