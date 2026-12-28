"""Probe packed decision proofs with adversarial binary32 words and wrong claims."""
from pathlib import Path
import tempfile
import unittest

from run import build_lean
from sst2 import N
from proof import prove
from results import compare
from pair import EVENTS, K, witness

import numpy as np


class Packed(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        build_lean()
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.dest = Path(cls.tmp.name)
        cls.labels = (np.arange(N) % 2).astype("u1")
        # Cartesian product covers signed zeros, subnormals, normal/subnormal
        # crossings and largest finite values in both orders, including ties.
        words = np.array([0, 1, 0x007fffff, 0x00800000, 0x3f800000, 0x7f7fffff], "<u4")
        words = np.concatenate([words, words + np.uint32(1 << 31)])
        pairs = np.stack(np.meshgrid(words, words), axis=-1).reshape(-1, 2)
        a = np.resize(pairs, (N, 2)).view("<f4")
        cls.scores = {"a": a, "b": np.roll(a, 7, axis=0)}
        cls.report = compare(a, cls.scores["b"], cls.labels)

    def test_edges(self):
        certificate = prove(self.dest, self.labels, self.scores, [("a", "b", self.report)])
        self.assertEqual(certificate["root"], "SST2.Capture.checked")

    def test_wrong_claim(self):
        report = dict(self.report, lost=self.report["lost"] + 1)
        with self.assertRaisesRegex(ValueError, "error"):
            prove(self.dest, self.labels, self.scores, [("a", "b", report)])

    def test_nonfinite_word(self):
        scores = {"a": self.scores["a"].copy()}
        scores["a"][-1, 1] = np.nan
        with self.assertRaisesRegex(ValueError, "error"):
            prove(self.dest, self.labels, scores, [])

    def test_single_pair_proof_rejects_off_by_one_after(self):
        a = np.full(768, 255, "i4")
        w = np.zeros(768, "i4")
        w[:2] = w[K:K+2] = 127
        ref = np.array([0, 1], "<f4")
        before = (255-240) * 127 * 4
        after = before + 32767 - 2*255*127
        args = (self.dest, EVENTS["single"], 1, a, w, 240, before)
        proof = witness(*args, after, ref, ref[::-1], False)
        self.assertEqual(proof["saturating_pairs"], 2)
        with self.assertRaisesRegex(ValueError, "error"):
            witness(*args, after + 1, ref, ref[::-1], False)


if __name__ == "__main__":
    unittest.main()
