"""Challenge the shared-layout checker independently of ONNX and the assignment solver."""
import itertools
import json
from pathlib import Path
import subprocess
import tempfile
import unittest

BIN = Path(__file__).resolve().parents[1] / ".lake/build/bin/qorder"


class Order(unittest.TestCase):
    def exercise(self, rows, order, status, *, tamper=False, clean=False):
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
            res = subprocess.run([BIN, *(["--clean"] if clean else []), a, b, p],
                                 text=True, capture_output=True)
        self.assertEqual(res.returncode, status, (order, res.stdout, res.stderr))
        if status == 0:
            value = json.loads(res.stdout)
            self.assertEqual(value["moved"], sum(i != v for i, v in enumerate(order)))
            self.assertGreaterEqual(value["moved"], value["lower_bound"])
            if not clean:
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
        res = self.exercise(rows, [0, 3, 2, 4, 1, 5], 0, clean=True)
        self.assertEqual((res["moved"], res["lower_bound"]), (3, 2))
        self.exercise(rows, [0, 3, 2, 4, 1, 5], 1, clean=True, tamper=True)
        self.exercise(rows, [0, 1, 2, 3, 4, 5], 1, clean=True)
        self.exercise(rows, [0, 3, 2, 4, 1, 1], 1, clean=True)
        self.exercise([(-128,), (0,), (1,), (127,)], [0, 1, 2, 3], 0)

    def check_bytes(self, a, b, *flags):
        with tempfile.TemporaryDirectory() as tmp:
            src, dst = Path(tmp)/"a", Path(tmp)/"b"
            src.write_bytes(a)
            dst.write_bytes(b)
            res = subprocess.run([BIN, flags[0], src, *flags[1:], dst], capture_output=True)
        if res.returncode == 0:
            self.assertTrue(json.loads(res.stdout)["accepted"])
        return res.returncode

    def test_all_signed_codes(self):
        src, dst = bytes(range(256)), bytes(i ^ 128 for i in range(256))
        self.assertEqual(self.check_bytes(src, dst, "--shift"), 0)
        for bad in [dst[:-1], dst+b"\0", dst[:-1]+b"\0", src]:
            self.assertEqual(self.check_bytes(src, bad, "--shift"), 1)
        self.assertEqual(self.check_bytes(b"", b"", "--shift"), 1)

    def test_impossible_to_share(self):
        # Row zero can be ruled out against every possible partner, but the
        # second and third exclusions rely on distinct output columns.
        src = bytes([127, 128, 127, 0, 0, 128, 2, 0])
        cert = bytes(6) + bytes([127, 127, 0, 0, 0, 0, 128, 128, 1, 0, 0, 0,
                                 127, 2, 0, 0, 0, 0])
        args = ["--isolated", "4", "2", "0"]
        self.assertEqual(self.check_bytes(src, cert, *args), 0)
        self.assertEqual(self.check_bytes(src, cert[:-1], *args), 2)
        self.assertEqual(self.check_bytes(src[:-1], cert, *args), 2)
        for i in (6, 7, 9, 12, 14, 18, 19):
            corrupted = bytearray(cert)
            corrupted[i] ^= 1
            self.assertEqual(self.check_bytes(src, corrupted, *args), 1)
        # A pair summing to +128 is valid even with a matching signed record.
        self.assertEqual(self.check_bytes(src[:-2]+b"\1\0", cert[:-5]+b"\1\0\0\0\0", *args), 1)


if __name__ == "__main__":
    unittest.main()
