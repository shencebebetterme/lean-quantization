"""Small independent checks for the integer audit. No model or emulator needed."""

import unittest
import numpy as np

from audit import FRAGMENTS, centered, saturation, trace_fragments
from cross import first_difference


class TestAudit(unittest.TestCase):
    def test_quantizer_boundary(self):
        mask = np.ones((16, 64), dtype=np.int64)

        def captured(probability):
            data = [np.float32(0)] * 156
            prob = np.zeros((16, 12, 64, 64), dtype=np.float32)
            prob[0, 0, 0, 0] = 1
            prob[0, 1, 9, 17] = np.array(probability, dtype=np.uint32).view(np.float32)
            scale = np.float32(1) / np.float32(255)
            data[12:15] = [np.rint(prob / scale).astype(np.uint8), scale, np.uint8(0)]
            data[145] = prob
            return data

        guest = captured(0x3cd0d0d2)
        native = captured(0x3cd0d0d3)
        row = first_difference(111, guest, native, mask)
        self.assertEqual(row["mode"], "code")
        self.assertEqual(row["changed"], [[0, 1, 9, 17]])
        self.assertEqual([w[-1] for w in row["witnesses"]], [6, 7])
        with self.assertRaises(ValueError):
            first_difference(111, guest, guest, mask)
        # A prior quantizer mismatch or changed attention scores invalidates the attribution.
        for slot in (0, 144):
            bad = native.copy()
            bad[slot] = np.float32(1)
            with self.assertRaises(ValueError):
                first_difference(111, guest, bad, mask)

    def test_trace_enters_the_matching_block(self):
        sig = FRAGMENTS["U8S8"]
        head = [b"IN:", b"0x1234: 90  nop"]
        body = [f"0x1235: {sig[:4].hex(' ')} ".encode(), f"0x1239: {sig[4:].hex(' ')} ".encode()]
        entry = b"Trace 2: 0xbeef [00000000/00001234/1040c0b3/00008000]"
        found = {"U8S8"}
        self.assertEqual(trace_fragments(head + body + [entry], dynamic=True), (found, found))
        for gap in ([b"--"], [b"0x1299: 90  nop"]):
            self.assertEqual(trace_fragments(head + gap + body + [entry], dynamic=True),
                             (found, set()))
        self.assertEqual(trace_fragments(head + body + [entry.replace(b"1234", b"1235")],
                                         dynamic=True), (found, set()))
        self.assertEqual(trace_fragments(head + body[:1] + [b"--"] + body[1:] + [entry],
                                         dynamic=True), (set(), set()))

    def test_pair_cancellation(self):
        # The raw pairs are 32768 and -32769. Both saturate, with net error zero.
        a = np.array([[176, 84, 255, 3]], dtype=np.uint8)
        b = np.array([[127, 127], [124, 124], [-127, 127], [-128, 127]], dtype=np.int8)
        correction, hits = saturation(a, b)
        self.assertEqual(hits.tolist(), [0, 0, 0])
        self.assertEqual(correction.tolist(), [[0, -1]])

    def test_saturation_before_compensation(self):
        rng = np.random.default_rng(7)
        a = rng.integers(0, 256, (2, 7, 32), dtype=np.uint8)
        b = rng.integers(-128, 128, (32, 17), dtype=np.int8)
        a[0, 0] = 255
        b[:, :4] = np.tile([[127, -128, 127, -128], [127, -128, 1, 0]], (16, 1))
        correction, rows = saturation(a, b)
        za = np.uint8(136)
        zb = np.zeros(17, dtype=np.int8)
        observed = centered(a, b, za, zb) + correction
        total = 0
        for r, x in enumerate(a.reshape(-1, 32).tolist()):
            for j, w in enumerate(b.T.tolist()):
                value = -136 * sum(w)
                for k in range(0, len(w), 2):
                    raw = x[k] * w[k] + x[k + 1] * w[k + 1]
                    clipped = max(-32768, min(32767, raw))
                    total += clipped != raw
                    value += clipped
                self.assertEqual(observed.reshape(-1, 17)[r, j], value)
        self.assertEqual(len(rows), total)
        self.assertGreaterEqual(total, 32)
        np.testing.assert_array_equal(
            centered(a, b, za, zb),
            centered(a, (b.astype(np.int16) + 128).astype(np.uint8), za, np.uint8(128)))

    def test_attention_dot_and_bounds(self):
        a = np.array([[[[255, 1], [0, 255]]]], dtype=np.uint8)
        b = np.array([[[[255], [0]]]], dtype=np.uint8)
        y = centered(a, b, np.uint8(0), np.uint8(132))
        self.assertEqual(y.tolist(), [[[[31233], [-33660]]]])
        with self.assertRaises(ValueError):
            centered(np.zeros((1, 1537), np.uint8), np.zeros((1537, 1), np.uint8),
                     np.uint8(0), np.uint8(0))
        with self.assertRaises(ValueError):
            saturation(a, np.zeros((3, 1), dtype=np.int8))


if __name__ == "__main__":
    unittest.main()
