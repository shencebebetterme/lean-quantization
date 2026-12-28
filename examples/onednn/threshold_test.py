"""Replay the published six-key interventions offline from finite binary32 words."""

from collections import Counter
from decimal import Decimal, localcontext
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import unittest

import numpy as np

from threshold import words


def decode(word):
    return Fraction(float(np.uint32(int(word, 16)).view(np.float32)))


def rounded(x):
    """Round a rational directly, independent of Lean's integer decoder."""
    if not x:
        return Fraction()
    e = abs(x.numerator).bit_length() - x.denominator.bit_length()
    if abs(x) < Fraction(2)**e:
        e -= 1
    unit = Fraction(2)**max(-149, e-23)
    return round(x/unit) * unit


def probabilities(scores):
    with localcontext() as ctx:
        ctx.prec = 60
        weights = []
        for v in scores:
            x = v-max(scores)
            weights.append(rounded(Fraction((Decimal(x.numerator)/x.denominator).exp())))
    a, b, c, d, e, f = weights
    total = rounded(rounded(rounded(a+b) + rounded(c+d)) + rounded(e+f))
    inv = rounded(1/total)
    return [rounded(x*inv) for x in weights]


class ThresholdTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads((Path(__file__).parent / "evidence/optimizer.json").read_text())
        cls.cases = cls.data["interventions"]

    def test_finite_words(self):
        self.assertEqual(words(np.float32(0.125)), "0x3e000000")
        for x in (np.float32(np.inf), np.float32(np.nan), np.float64(1)):
            with self.assertRaises(ValueError):
                words(x)

    def test_compiler_controls(self):
        controls, sites = self.data["controls"], self.data["sites"]
        ref = controls["all"]
        self.assertEqual([controls[k]["token"] for k in ("all", "no_norm", "no_scale", "neither",
                                                         "disabled")], [95456, 9454, 2124, 9454, 9454])
        for key in ("no_QuickGeluFusion", "no_MatMulIntegerToFloatFusion", "no_DynamicQuantizeMatMulFusion"):
            self.assertEqual(controls[key], ref)
        self.assertEqual(len({s["output"] for s in sites}), 72)
        self.assertEqual(Counter(s["fusion"] for s in sites),
                         {"MatMulScaleFusion": 24, "SimplifiedLayerNormFusion": 48})
        self.assertEqual(Counter(s["token"] for s in sites), {95456: 65, 31242: 3, 39814: 3, 9454: 1})
        for key, count in (("logits_sha256", 16), ("kv_sha256", 27)):
            self.assertEqual(sum(s[key] == ref[key] for s in sites), count)
            self.assertEqual(self.cases["whole"][key], sites[0][key])
            self.assertEqual(self.cases["baseline"][key], ref[key])
            self.assertNotEqual(self.cases["whole"][key], controls["disabled"][key])

    def test_byte_interventions(self):
        old, new = self.cases["baseline"], self.cases["whole"]
        isolated = self.cases["key_1"]
        self.assertEqual(isolated["changes"], dict(score=1, prob=6, context=63, codes=1,
                                                   used=1, accum=764, projection=764))
        self.assertEqual([self.cases[k]["changes"]["codes"] for k in ("force_100", "restore_101")],
                         [0, 1])
        self.assertEqual([self.cases[k]["changes"]["used"] for k in ("force_100", "restore_101")],
                         [1, 0])
        step = Fraction(2)**-30
        threshold = decode(self.data["scale_word"])*13/2
        self.assertEqual((decode(old["context_word"])-threshold)/step, Fraction(77, 16))
        self.assertEqual((threshold-decode(isolated["context_word"]))/step, Fraction(51, 16))
        for key, row in self.cases.items():
            changed = key in {"whole", "key_1", "key_3", "key_4", "materialized_key_1", "force_100"}
            expected = new if changed else old
            for field in ("used", "token", "logits_sha256", "kv_sha256"):
                self.assertEqual(row[field], expected[field])

    def test_every_score_selection(self):
        old, new = self.cases["baseline"], self.cases["whole"]
        table = self.data["combinations"]
        self.assertEqual([r["mask"] for r in table], list(range(32)))
        self.assertEqual(Counter(r["code"] for r in table), {100: 20, 101: 12})
        scale, zp = decode(self.data["scale_word"]), self.data["zero_point"]
        values = list(map(decode, self.data["value_words"]))
        for mask, row in enumerate(table):
            scores = [decode((new if mask & (1 << i) else old)["score_words"][i]) for i in range(6)]
            self.assertEqual(list(map(decode, row["score_words"])), scores)
            p = probabilities(scores)
            self.assertEqual(list(map(decode, row["probability_words"])), p)
            context = Fraction()
            for a, b in zip(p, values, strict=True):
                context = rounded(a*b + context)
            self.assertEqual(context, decode(row["context_word"]))
            self.assertEqual(round(context/scale)+zp, row["code"])
            expected = new if row["code"] == 100 else old
            self.assertEqual(row["changes"]["score"], mask.bit_count())
            for key in ("token", "logits_sha256", "kv_sha256"):
                self.assertEqual(row[key], expected[key])

    def test_all_decisions(self):
        controls = self.data["controls"]
        keys = ["all", "no_norm", "no_scale", "neither"]
        seq = [controls[k] for k in [*keys, "disabled", "no_QuickGeluFusion",
                                     "no_MatMulIntegerToFloatFusion", "no_DynamicQuantizeMatMulFusion",
                                     *keys]]
        seq.extend(self.data["sites"])
        seq.extend(self.cases[k] for k in ("baseline", "whole", *(f"key_{i}" for i in range(6)),
                                           "materialized", "materialized_key_1", "force_100",
                                           "restore_101", "restore_whole"))
        seq.extend(self.data["combinations"])
        for r in seq:
            self.assertEqual(r["top5"][0], r["token"])
            self.assertEqual(len(set(r["top5"])), 5)
            self.assertEqual(len(r["logits"]), 5)
            self.assertEqual(r["logits"], sorted(r["logits"], reverse=True))
        check = self.data["greedy"]
        self.assertTrue(check["accepted"])
        self.assertEqual((len(seq), check["rows"], check["blocks"], check["vocab"]), (129, 129, 2, 151936))
        self.assertEqual(sha256(np.array([s["token"] for s in seq], "<i4")).hexdigest(), check["tokens_sha256"])
        self.assertIn("OneDNN.Threshold.sweep", self.data["proof"]["roots"])
