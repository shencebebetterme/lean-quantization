"""Black-box negative controls for byte order, ties, padding and non-finite values."""
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest

BINARY = Path(__file__).resolve().parents[1] / ".lake/build/bin/qpool"


def verify(hidden, mask, centers, claims, status, shape=(2, 2, 2)):
    with tempfile.TemporaryDirectory() as tmp:
        args = [BINARY]
        for name, raw in (("hidden", hidden), ("mask", mask), ("centers", centers), ("p", claims)):
            path = Path(tmp)/name
            path.write_bytes(raw)
            args.append(path)
        out = subprocess.run([*args, *map(str, shape)], capture_output=True, text=True)
        if out.returncode != status:
            raise AssertionError((out.returncode, status, out.stdout, out.stderr))


class Head(unittest.TestCase):
    def test_ties_padding_and_exact_dyadics(self):
        mask = bytes([1, 0, 1, 1])
        rows = struct.pack("<8f", 1, 1, 0, 1000, -100, 0, 30, -20)
        centers = struct.pack("<4d", 1, 0, 0, 1)
        verify(rows, mask, centers, bytes([0, 1]), 0)
        verify(rows, mask, centers, bytes([1, 1]), 1)
        verify(rows, bytes([1, 1, 1, 1]), centers, bytes([0, 1]), 1)
        tiny = struct.pack("<II", 0, 1)
        small_centers = struct.pack("<4Q", 0, 0, 0, 1)
        # Exact product 2^-1223 is strictly positive, even though binary64 would underflow.
        verify(tiny, b"\x01", small_centers, b"\x01", 0, (1, 2, 2))
        verify(tiny, b"\x01", small_centers, b"\x00", 1, (1, 2, 2))

    def test_fail_closed(self):
        a = struct.pack("<4f", 0, 1, 2, 3)
        centers = struct.pack("<4d", 1, 0, 0, 1)
        mask = bytes([1, 1])
        verify(a[:-1], mask, centers, b"\1", 2)
        verify(a, mask, centers, b"\1", 2, (2, 2, 0))
        verify(a, mask, centers, b"\2", 1)
        verify(a, bytes([0, 0]), centers, b"\0", 1)
        verify(a, bytes([2, 1]), centers, b"\1", 1)
        verify(a[:-4]+struct.pack("<f", float("nan")), bytes([1, 0]), centers, b"\1", 1)
        verify(a, mask, centers[:-8]+struct.pack("<d", float("inf")), b"\1", 1)


if __name__ == "__main__":
    unittest.main()
