"""Model-free tests of sampling, backend traces, suppression and timed reads."""
from common import EOS, VOCAB, features, select
from io import BytesIO
from types import SimpleNamespace
import unittest

import numpy as np
import soundfile as sf

from cell import KEY, TimedReads, locate_values
from cross import TREATMENTS, intervene
from measure import check_trace
from recognize import MIN_SCORE, check_rows, masked


class Protocol(unittest.TestCase):
    def test_sample(self):
        rows = [(f"{i%40}-0-{i}", i%40) for i in range(2620)]
        for count in (1, 8):
            plan = select(rows, count)
            self.assertEqual(len(plan), count*40)
            self.assertEqual(plan, select(reversed(rows), count)[::-1])
        with self.assertRaises(ValueError):
            select([rows[0], *rows[:-1]], 8)
        with self.assertRaises(ValueError):
            select(rows, 0)

    def test_no_truncation(self):
        for frames, rate, channels in [(480001, 16000, 1), (1000, 8000, 1), (1000, 16000, 2)]:
            buf = BytesIO()
            sf.write(buf, np.zeros((frames, channels)), rate, format="FLAC")
            buf.seek(0)
            with self.assertRaises(ValueError):
                features(buf, None)

    def test_greedy(self):
        suppress = np.arange(VOCAB) > EOS
        suppress[220] = True
        a = np.full(VOCAB, -1, dtype="<f4")
        a[1:3] = [-0.0, 0.0]
        a[[220, EOS+1]] = [20, 30]
        b = masked(a, suppress)
        self.assertEqual(b[220], MIN_SCORE)
        self.assertEqual(b.argmax(), 1)
        check_rows(b[None, :], [1])
        with self.assertRaises(ValueError):
            check_rows(b[None, :], [2])
        for value in (np.nan, np.inf, MIN_SCORE):
            a[0] = value
            with self.assertRaises(ValueError):
                masked(a, suppress)

    def test_read(self):
        class Decoder:
            def run(self, _, feed):
                return [feed[KEY], np.asarray([1], dtype=np.float32)]

            def get_outputs(self):
                return [None, SimpleNamespace(name="present.0.decoder.key")]

        base = {KEY: "original"}
        alternate = "saturating"
        reset = {"past_key_values.0.decoder.key": np.zeros(1, dtype=np.float32)}
        wrapper = TimedReads(Decoder(), alternate, (2, 3), reset)
        results = [wrapper.run(None, base) for _ in range(4)]
        self.assertEqual([x[0] for x in results], ["original", alternate, alternate, "original"])
        self.assertEqual([int(x[1][0]) for x in results], [1, 1, 0, 1])
        self.assertEqual(base[KEY], "original")
        with self.assertRaises(ValueError):
            intervene(base, {}, ["past_key_values.0.decoder.key"])

    def test_nonmonotonic(self):
        start = {k: np.zeros(3, dtype="<f4") for k in TREATMENTS["values"]}
        donor = {k: np.ones(3, dtype="<f4") for k in TREATMENTS["values"]}
        costs = [1, 2, 1, 2, 3, 4, 0, 1, 2, 2, 0, 1, 3]
        result = locate_values(start, donor, lambda state: costs[int(sum(x.sum() for x in state.values()))])
        i = result["rank"]
        self.assertLessEqual(costs[i], costs[0])
        self.assertGreater(costs[i+1], costs[0])
        with self.assertRaises(ValueError):
            locate_values(start, donor, lambda state: 0)

    def test_dnnl(self):
        lines = ["onednn_verbose,v1,info,oneDNN v3.15.0 (commit N/A)",
                 "onednn_verbose,v1,info,cpu,isa:Intel AVX2"]
        for m in [1, 2, 1500]:
            for suffix, n in [("384:384x384", 24), ("384:384x1536", 4), ("1536:1536x384", 4)]:
                lines += [("onednn_verbose,v1,primitive,exec,cpu,matmul,gemm:jit,undef,"
                           "src:u8::blocked:ab::f0 wei:s8::blocked:ab::f0 dst:s32::blocked:ab::f0,"
                           f"attr-scratchpad:user attr-zero-points:src0:0:s32,,{m}x{suffix},0.1")]*n
        self.assertEqual(check_trace(lines, 1, 2)["calls"], 96)
        for bad in [lines[1:], lines[:-1], lines[:1] + lines[2:],
                    lines[:-1] + [lines[-1].replace("gemm:jit", "other")]]:
            with self.assertRaises(ValueError):
                check_trace(bad, 1, 2)


if __name__ == "__main__":
    unittest.main()
