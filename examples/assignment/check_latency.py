#!/usr/bin/env python3
"""Recompute the published latency summaries and test timing and capture checks."""

from collections import Counter
from copy import deepcopy
from hashlib import sha256
from itertools import permutations
import os
from pathlib import Path
import tempfile
import unittest

import latency
import numpy as np


MEASURED = ("qwen",)


class Tests(unittest.TestCase):
    def test_balance(self):
        expected = Counter(permutations(range(len(latency.MODES))))
        rows = latency.schedule()
        for stage in latency.STAGES:
            for prompt in range(len(latency.QUESTIONS)):
                orders = Counter(tuple(t) for s, p, t in rows if (s, p) == (stage, prompt))
                self.assertEqual(orders, expected)
        self.assertEqual(Counter(r[0] for r in rows[::2]), {"prefill": 72, "decode": 72})

    def test_summary(self):
        times = (100, 80, 110, 120)
        values = [dict(stage=s, prompt=i, order=o, ns=[times[j] for j in o], cpu_ns=[120]*4,
                       involuntary=[0]*4) for s, i, o in latency.schedule(True)]
        result = latency.summary(values, quick=True)
        self.assertEqual(result["decode"]["elide"]["paired_ratio_vs_perm"], [0.8]*3)
        self.assertEqual(result["prefill"]["auto"]["p50_ms"], 110/1e6)
        self.assertEqual(result["prefill"]["recode"]["faster_than_perm"], 0)
        with self.assertRaises(ValueError):
            latency.summary(values[-1:], quick=True)
        for field, bad in (("order", [0]*4), ("ns", [1, 0, 1, 1]), ("involuntary", [-1]*4)):
            changed = deepcopy(values)
            changed[0][field] = bad
            with self.assertRaises(ValueError):
                latency.summary(changed, quick=True)
        report = dict(summary=result, rounds=values)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "timings.json"
            latency.save(path, report)
            self.assertEqual(latency.load(path), report)
            with self.assertRaises(FileExistsError):
                latency.save(path, report)

    def test_outputs(self):
        x = [np.zeros((1, 2), dtype="<f4"), np.zeros((1, 3, 64, 4), dtype="<f4")]
        y = deepcopy(x)
        self.assertTrue(latency.identical(x, y))
        y[-1][0, 1, -1, 2] = -0.0
        self.assertFalse(latency.identical(x, y))
        self.assertNotEqual(latency.fingerprint(x), latency.fingerprint(y))
        self.assertFalse(latency.identical(x, x[:1]))
        y[-1][0, 1, -1, 2] = np.inf
        with self.assertRaisesRegex(ValueError, "non-finite"):
            latency.fingerprint(y)

    def test_receipts(self):
        for family in MEASURED:
            with self.subTest(family=family):
                obj = latency.load(latency.HERE / "evidence" / f"latency-{family}.json")
                self.assertEqual(obj["schema"], "order-latency-v1")
                self.assertEqual(obj["family"], family)
                self.assertEqual(obj["modes"], list(latency.MODES))
                self.assertEqual(obj["files"], latency.approved(family))
                self.assertEqual(obj["summary"], latency.summary(obj["rounds"]))
                self.assertEqual(obj["seed"], latency.SEED)
                self.assertEqual((obj["quick"], obj["optimized"], obj["plugin"]), (False, False, None))
                self.assertEqual(obj["warmup_rounds"], len(latency.schedule(True)))
                self.assertEqual((obj["prefill_tokens"], obj["decode_tokens"]), (64, 1))
                self.assertLess(sum(sum(r["ns"]) for r in obj["rounds"]), obj["elapsed_ns"])
                cpus = {r["cpu"] for r in obj["topology"]}
                self.assertEqual(len(cpus), obj["threads"])
                self.assertEqual(len(cpus), 4)
                for x in obj["topology"]:
                    self.assertTrue(cpus.isdisjoint(x["siblings"]))
                    for cpu in [x["cpu"], *x["siblings"]]:
                        self.assertTrue(0 <= obj["busy_fraction"][str(cpu)] <= 1)
                names = tuple((x["split"], x["index"]) for x in obj["prompts"])
                self.assertEqual(names, latency.QUESTIONS)
                tokens = [q[k]["token"] for q in obj["prompts"] for k in latency.STAGES]
                self.assertTrue(obj["greedy"]["accepted"])
                self.assertEqual(obj["greedy"]["rows"], len(tokens))
                self.assertEqual(obj["greedy"]["tokens_sha256"],
                                 sha256(np.array(tokens, dtype="<i4")).hexdigest())

    @unittest.skipUnless(os.environ.get("ORDER_MODELS"), "set ORDER_MODELS to the local ARC model cache")
    def test_common_lengths(self):
        cache = Path(os.environ["ORDER_MODELS"])
        latency.evaluate.download(cache, offline=True)
        common = None
        for family in ("qwen", "q3", "he"):
            path = cache / latency.suite.FOLDERS[family] / "tokenizer.json"
            tok = latency.evaluate.Tokenizer.from_file(str(path))
            corpus = latency.evaluate.examples(cache, tok, latency.evaluate.labels(tok), None)
            rows = {(s, i): ids for s, i, _, _, ids in corpus if len(ids) == latency.LENGTH}
            common = set(rows) if common is None else common.intersection(rows)
            if family not in MEASURED:
                continue
            report = latency.load(latency.HERE / "evidence" / f"latency-{family}.json")
            self.assertEqual([r["ids_sha256"] for r in report["prompts"]],
                             [sha256(np.array(rows[k], dtype="<i4")).hexdigest() for k in latency.QUESTIONS])
        self.assertEqual(set(latency.QUESTIONS), common)


if __name__ == "__main__":
    unittest.main()
