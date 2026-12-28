"""Offline evidence regressions and rejection tests for intervention studies."""
import json
import unittest

import numpy as np

from sst2 import HERE
from results import read
import localize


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


if __name__ == "__main__":
    unittest.main()
