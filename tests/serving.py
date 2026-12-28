"""No model downloads. Edit one part of the logical graph or physical kernel at a time."""
import json
from pathlib import Path
import subprocess
import tempfile
import unittest

BINARY = Path(__file__).resolve().parents[1] / ".lake/build/bin/qserve"
TRACE = b"P 1 Q\nO nonlinear\nP 2 V\n"
FILES = {
    "catalog": b"1 4 1 0\n2 4 1 1\n",
    "source.trace": TRACE, "target.trace": TRACE,
    "1.s8": bytes([249, 129, 4, 0]), "1.out": bytes([249, 0, 4, 129]),
    "1.zero": b"\0", "1.target-zero": b"\0", "1.order": b"0 3 2 1\n",
    "2.s8": bytes([127, 127, 128, 0]), "2.out": bytes([255, 255, 0, 128]),
    "2.zero": b"\0", "2.target-zero": b"\x80",
}


class Serving(unittest.TestCase):
    def invoke(self, **delta):
        with tempfile.TemporaryDirectory() as work:
            for name, data in (FILES | delta).items():
                (Path(work)/name).write_bytes(data)
            call = subprocess.run([BINARY, work], text=True, capture_output=True)
            self.assertIn(call.returncode, (0, 1), call.stderr)
            self.assertEqual(call.returncode, int(bool(delta)), delta)
            return json.loads(call.stdout)

    def test_plan(self):
        self.assertEqual(self.invoke(), dict(accepted=True, nodes=3, signed=1, unsigned=1,
                                             weights=8, zero_points=2))

    def test_corruption(self):
        for change in [
            {"target.trace": TRACE.replace(b"Q", b"V")},
            {"target.trace": TRACE.replace(b"nonlinear", b"identity")},
            {"target.trace": TRACE.replace(b"P 2 V\n", b"")},
            {"catalog": b"1 4 1 0\n"},
            {"catalog": b"1 4 1 0\n1 4 1 0\n", "source.trace": b"P 1 Q\n"*2,
             "target.trace": b"P 1 Q\n"*2},
            {"1.out": FILES["1.s8"], "1.order": b"0 1 2 3\n"},
            {"1.order": b"0 3 2 2\n"},
            {"1.order": b"0 3 2 1 4\n"},
            {"1.zero": b"\1", "1.target-zero": b"\1"},
            {"2.target-zero": b"\0"},
            {"2.s8": FILES["2.s8"][:-1]},
            {"2.out": bytes([255, 255, 1, 128])},
        ]:
            with self.subTest(change=change):
                self.assertEqual(self.invoke(**change), dict(accepted=False))


if __name__ == "__main__":
    unittest.main()
