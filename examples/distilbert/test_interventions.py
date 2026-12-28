"""Offline evidence regressions and rejection tests for intervention studies."""
from fractions import Fraction
import json
import unittest

import numpy as np

from sst2 import HERE, N
from results import read
import context
import deploy
import localize
import pair
import threshold


ROOT = HERE / "evidence"


def capture(study):
    return json.loads((ROOT / study / "capture.json").read_text(encoding="utf-8"))


def scores(study, columns):
    return read(ROOT / study / "logits.csv", columns)


class Interventions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.main = read(ROOT / "logits.csv")

    def test_site_plan(self):
        sites = capture("layers")["sites"]
        plan = localize.plan(sites)
        self.assertEqual(len(plan), 52)
        for i in range(6):
            inside = set(plan[f"only-{i}"])
            outside = set(plan[f"fix-{i}"])
            self.assertEqual((len(inside), len(outside)), (6, 32))
            self.assertFalse(inside & outside)
            self.assertEqual(inside | outside, set(plan["raw"]))
        with self.assertRaisesRegex(ValueError, "distinct projections"):
            localize.plan(sites[:-1] + [sites[0]])
        sites[0]["name"] = "/other"
        with self.assertRaisesRegex(ValueError, "encoder block"):
            localize.plan(sites)

    def test_projection_endpoints_and_collapse(self):
        layers = scores("layers", localize.plan(capture("layers")["sites"]))
        for key in ("split", "raw"):
            self.assertEqual(layers[key].tobytes(), self.main["ordered/" + key].tobytes())
        for key, winner in (("site-418", 0), ("site-509", 1)):
            self.assertTrue(np.all(layers[key].argmax(1) == winner))
        self.assertEqual(layers["site-726"].tobytes(), layers["split"].tobytes())

    def test_pair_ranking_ignores_padding(self):
        w = np.array([[127, 127], [127, 127], [-128, 0], [-128, 0]], "i4")
        a = np.array([[240, 240, 0, 0], [0, 0, 255, 255]], "i4")
        self.assertEqual(pair.ranked(a, w, np.array([1, 0])), ((0, 0, 0), 2))
        self.assertEqual(pair.ranked(a, w, np.array([1, 1])), ((1, 2, 0), 3))

    def test_pair_witnesses(self):
        report = capture("pair")
        values = scores("pair", pair.COLUMNS)
        labels = np.zeros(N, "u1")
        labels[249] = 1
        pair.check_witnesses(values, labels, report)
        self.assertEqual(values["reference"].tobytes(), self.main["ordered/recode"].tobytes())
        self.assertEqual(values["direct"].tobytes(), self.main["ordered/raw"].tobytes())
        self.assertEqual(values["all"].tobytes(), values["tokens"].tobytes())
        self.assertEqual(values["padding"].tobytes(), values["identity"].tobytes())
        for name, target in (("single", 249), ("neighbor", 527)):
            before, after = (values[key].argmax(1) for key in ("reference", name))
            self.assertEqual(np.flatnonzero(before != after).tolist(), [target])
        report["witnesses"]["neighbor"]["before"] += 1
        with self.assertRaisesRegex(ValueError, "arithmetic"):
            pair.check_witnesses(values, labels, report)
        values["single"][249, 0] = 0
        with self.assertRaisesRegex(ValueError, "logits"):
            pair.check_witnesses(values, labels, capture("pair"))

    def test_swap_preserves_ids_and_changes_only_a_peer(self):
        ordered, swapped = context.schedules_pair()
        self.assertEqual(np.flatnonzero(ordered != swapped).tolist(), [0, 520])
        np.testing.assert_array_equal(np.sort(swapped.ravel()), np.arange(N))
        values = scores("context", context.COLUMNS)
        report = capture("context")
        context.check(values, report)
        self.assertEqual(values["reference"].tobytes(), self.main["ordered/recode"].tobytes())
        self.assertEqual(values["fp32"].tobytes(), self.main["ordered/fp32"].tobytes())
        self.assertEqual(values["fp32"].tobytes(), values["fp32-swapped"].tobytes())
        diff = np.flatnonzero((values["reference"] != values["swapped"]).any(1))
        self.assertEqual(diff.tolist(), [*range(8), *range(520, 528)])
        self.assertEqual(report["effects"]["swapped_changes"], [527])
        self.assertEqual(report["effects"]["peer_changes"], 67)
        self.assertEqual(len(report["effects"]["affected_peers"]), 29)
        self.assertEqual(report["event"]["trial"],
                         scores("pair", pair.COLUMNS)["neighbor"][520:528].view("<u4").tolist())
        report["swap"]["frozen_trial"][7][0] ^= 1
        with self.assertRaisesRegex(ValueError, "peer outputs"):
            context.check(values, report)

    def test_cross_cpu_threshold_and_batch_direction(self):
        record = json.loads((ROOT / "deploy/threshold.json").read_text(encoding="utf-8"))
        threshold.check(record)
        meta = capture("deploy")
        self.assertTrue(deploy.check_capture(meta))
        self.assertEqual(meta["cpu"], record["cpu"])
        self.assertEqual(meta["models"]["recode"], record["model_sha256"])
        self.assertEqual(meta["qemu_sha256"], record["qemu_sha256"])
        values = scores("deploy", deploy.COLUMNS + deploy.MORE)
        for cpu, numerator in (("native", 214796864), ("guest", 214796880)):
            c = record["results"][cpu]
            x, s = np.array([int(c[k], 16) for k in ("x", "scale")], "<u4").view("<f4")
            exact = Fraction(float(x)) / Fraction(float(s))
            self.assertEqual(exact, Fraction(numerator, 9990553))
            self.assertEqual(round(exact) + 96, 117)
            self.assertEqual(round(float(x / s)) + 96, c["code"])
            self.assertEqual(round(float(x * (np.float32(1) / s))) + 96, c["code"])
            self.assertEqual(values[cpu + "/optimized-recode"][248:256].view("<u4").tolist(),
                             c["scores"])
        record["results"]["guest"]["code"] = 117
        with self.assertRaisesRegex(ValueError, "threshold"):
            threshold.check(record)

    def test_guest_sample_requires_the_same_batches_and_all_score_bits(self):
        recorded = capture("deploy")
        self.assertTrue(deploy.check_capture(recorded))
        values = scores("deploy", deploy.COLUMNS + deploy.MORE)
        traces = recorded["translated_fragments"]
        self.assertEqual(deploy.SAMPLE.tolist(), [*range(248, 256), *range(520, 528)])
        sample = {"guest/" + k: values["guest/" + k][deploy.SAMPLE] for k in traces}
        deploy.check_sample(sample, values, traces)
        sample["guest/recode"].view("<u4")[-1, 0] ^= 1
        with self.assertRaisesRegex(ValueError, "sample logits"):
            deploy.check_sample(sample, values, traces)
        del sample["guest/recode"]
        with self.assertRaisesRegex(ValueError, "missing graphs"):
            deploy.check_sample(sample, values, traces)

    def test_stock_ort_matches_each_guest_control(self):
        recorded = capture("deploy")
        self.assertTrue(deploy.check_capture(recorded))
        values = scores("deploy", deploy.COLUMNS + deploy.MORE)
        for key in deploy.MODELS:
            self.assertEqual(values["native/" + key].tobytes(), self.main["ordered/" + key].tobytes())
        for key, control in (("full", "raw"), ("recode", "split")):
            self.assertEqual(values["guest/" + key].tobytes(), values["guest/" + control].tobytes())
        full = values["guest/full"].argmax(1)
        reference = values["guest/recode"].argmax(1)
        self.assertEqual(int((full != reference).sum()), 452)
        self.assertEqual(int(full.sum()), 5)
        self.assertEqual(np.flatnonzero(full != values["native/raw"].argmax(1)).tolist(), [216])
        for key in ("optimized-full", "optimized-recode"):
            self.assertEqual(values["native/" + key].tobytes(),
                             self.main["ordered/" + key].tobytes())
        for cpu in ("native", "guest"):
            self.assertEqual(values[cpu + "/compact"].tobytes(), values[cpu + "/recode"].tobytes())
        self.assertEqual(values["native/compact"].tobytes(), values["native/unguarded"].tobytes())
        unguarded = values["guest/unguarded"].argmax(1)
        self.assertEqual(int((unguarded != reference).sum()), 15)
        optim = values["guest/optimized-recode"].argmax(1)
        self.assertEqual(int((optim != values["guest/optimized-full"].argmax(1)).sum()), 458)
        self.assertEqual(int((optim != reference).sum()), 7)
        self.assertEqual(int((full != values["guest/optimized-full"].argmax(1)).sum()), 7)
        self.assertEqual(np.flatnonzero(optim != values["native/optimized-recode"].argmax(1)).tolist(),
                         [249])
        hashes = recorded["models"]
        gather = json.loads((ROOT / "signed/gathers.json").read_text(encoding="utf-8"))
        self.assertEqual(hashes["compact"], gather["compact_sha256"])
        self.assertEqual(hashes["unguarded"], gather["diagnostic_sha256"])
        self.assertEqual(hashes["recode"], gather["reference_sha256"])
        hashes["optimized-full"] = "0"*64
        with self.assertRaisesRegex(ValueError, "graph"):
            deploy.check_capture(recorded)
        # The smaller off-only capture is still available via deploy.py measure.
        recorded["models"] = {k: hashes[k] for k in deploy.MODELS}
        recorded["translated_fragments"] = {"full": ["U8S8"], "recode": ["U8U8"]}
        self.assertFalse(deploy.check_capture(recorded))
        recorded["cpu"]["guest"]["avx512vnni"] = "1"
        with self.assertRaisesRegex(ValueError, "CPU"):
            deploy.check_capture(recorded)


if __name__ == "__main__":
    unittest.main()
