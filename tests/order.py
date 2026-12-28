"""Challenge the shared-layout checker independently of ONNX and the assignment solver."""
import itertools
import json
from pathlib import Path
import subprocess
import tempfile
import unittest

BIN = Path(__file__).resolve().parents[1] / ".lake/build/bin/qorder"


class Order(unittest.TestCase):
    def exercise(self, rows, order, status, *, tamper=False):
        k, n = len(rows), len(rows[0])
        src = bytes(x & 255 for row in rows for x in row)
        dst = bytearray(x & 255 for i in order for x in rows[i])
        if tamper:
            dst[-1] ^= 1
        with tempfile.TemporaryDirectory() as tmp:
            a, b, p = (Path(tmp)/f for f in ("a", "b", "p"))
            a.write_bytes(src)
            b.write_bytes(dst)
            p.write_text(" ".join(map(str, [k, n, *order])) + "\n", encoding="ascii")
            res = subprocess.run([BIN, a, b, p], text=True, capture_output=True)
        self.assertEqual(res.returncode, status, (order, res.stdout, res.stderr))
        if status == 0:
            value = json.loads(res.stdout)
            self.assertEqual(value["moved"], sum(i != v for i, v in enumerate(order)))
            self.assertEqual(value["moved"], value["lower_bound"])
            self.assertEqual(value["remaining"], 0)
            return value

    def test_two_shared_columns(self):
        rows = [(127, 40), (127, 20), (-60, -128), (-65, -1)]
        for order in itertools.permutations(range(4)):
            moves = sum(i != v for i, v in enumerate(order))
            safe = all(abs(rows[l][t]+rows[r][t]) <= 128 for t in range(2)
                       for l, r in zip(order[::2], order[1::2]))
            result = self.exercise(rows, order, 0 if moves == 2 and safe else 1)
            if result:
                self.assertEqual(result["initial"], 2)
        self.exercise(rows, [0, 3, 2, 1], 1, tamper=True)
        self.exercise(rows, [0, 3, 2, 3], 1)

    def test_single_unsafe_pair(self):
        # The four Qwen down-projection weights at rows 2246..2249, column 62.
        rows = [(-7,), (-127,), (3,), (0,)]
        for order in itertools.permutations(range(4)):
            moves = sum(i != v for i, v in enumerate(order))
            safe = all(abs(rows[l][0]+rows[r][0]) <= 128
                       for l, r in zip(order[::2], order[1::2]))
            result = self.exercise(rows, order, 0 if safe and moves == 2 else 1)
            if result:
                self.assertEqual((result["initial"], result["lower_bound"]), (1, 2))
        self.exercise(rows, [0, 2, 1, 3], 0)
        self.exercise(rows, [0, 2, 2, 3], 1)

    def test_zero_lower_bound_and_strict_bound(self):
        # Both first rows need one of the two zero rows. A safe three-cycle
        # cannot attain the bound of two, so the checker declines it.
        rows = [(127, 127), (127, 127), (127, 0), (0, 0), (0, 127), (0, 0)]
        self.exercise(rows, [0, 3, 2, 4, 1, 5], 1)
        self.exercise([(-128,), (0,), (1,), (127,)], [0, 1, 2, 3], 0)


if __name__ == "__main__":
    unittest.main()
