#!/usr/bin/env python3
"""Fail closed on capture, provenance and row changes in the ARC elision check."""

from hashlib import sha256
from pathlib import Path
import struct
import tempfile
import unittest

import pyarrow as pa
import pyarrow.parquet as pq

import elision


class Tests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.base, self.run = root / "recode", root / "elide"
        self.files = {"model.onnx": dict(sha256="ordered", bytes=100)}
        self.info = dict(protocol="plain-v1", requests=1, vocab=6, tokens=15,
                         answer_ids=[0, 1, 2, 3, 4], tokenizer_sha256="tokenizer",
                         prompts_sha256="queries", threads=4, system={}, optimized=False,
                         plugin_sha256=None, stats={}, lean=dict(accepted=True))
        for folder in (self.base, self.run):
            folder.mkdir()
            folder.joinpath("choices.f32").write_bytes(struct.pack("<5f", 5, 4, 3, 2, 1))
            folder.joinpath("predicted.i32").write_bytes(struct.pack("<i", 0))
            folder.joinpath("full.f32").write_bytes(struct.pack("<6f", 5, 4, 3, 2, 1, 0.0))
            pq.write_table(pa.Table.from_pylist([dict(sample_id=0)]), folder / "decisions.parquet")
        self.info.update(scores_sha256=elision.digest(self.base / "choices.f32"),
                         predicted_sha256=elision.digest(self.base / "predicted.i32"),
                         final_logits_sha256=elision.digest(self.base / "full.f32"))
        self.actual = dict(self.info, files=self.files, model_proto_sha256="ordered")

    def compare(self):
        elision.write_json(self.run / "summary.json", self.actual)
        elision.compare(self.base, self.info, self.run, dict(candidate=self.files))

    def test_public_measurements(self):
        for family, count in (("qwen", 76), ("q3", 97), ("he", 72)):
            with self.subTest(family=family):
                name = elision.suite.DEPLOY[family]
                receipt = elision.load(elision.HERE / f"evidence/elision-{family}.json")
                corpus = elision.report.prove.read(elision.ARC / "evidence" / f"{family}.bin")
                records = elision.load(elision.HERE / f"orders/cover-{name}-activation.json")
                token, source = elision.report.pinned(family, "stock")
                reference = elision.report.pinned(family, "recode")[1]
                self.assertEqual(receipt["model"], name)
                self.assertEqual(receipt["source"], source)
                self.assertEqual(receipt["reference"], reference)
                self.assertEqual(receipt["gathers"], count)
                total = sum(g["k"]*len(g["sites"]) for g in records["groups"])
                self.assertEqual(receipt["gathered_width"] + receipt["omitted_width"], total)
                prices = [len(t) for g in records["groups"] for t in g["tables"] if t]
                self.assertEqual((receipt["tables"], receipt["moved"]), (len(prices), sum(prices)))
                arc = receipt["arc"]
                self.assertEqual(arc["tokenizer_sha256"], token)
                self.assertEqual((arc["optimized"], arc["plugin_sha256"]), (False, None))
                self.assertEqual(arc["requests"], len(corpus))
                self.assertEqual(arc["vocab"] * len(corpus), arc["extraction"]["vocabulary_values"])
                self.assertEqual(sum(row[0]+1 for row in corpus), arc["extraction"]["selected"])
                self.assertEqual(sha256(b"".join(row[4:24] for row in corpus)).hexdigest(),
                                 arc["scores_sha256"])
                predictions = b"".join(struct.pack("<i", row[2]) for row in corpus)
                self.assertEqual(sha256(predictions).hexdigest(), arc["predicted_sha256"])
                self.assertEqual(sum(row[1] == row[2] for row in corpus),
                                 sum(split["correct"] for split in arc["stats"].values()))

    def test_full_capture(self):
        self.compare()
        # Changing only the sign of zero outside the choices preserves every score and winner.
        (self.run / "full.f32").write_bytes(struct.pack("<6f", 5, 4, 3, 2, 1, -0.0))
        with self.assertRaisesRegex(ValueError, "full.f32"):
            self.compare()

    def test_provenance(self):
        self.actual["model_proto_sha256"] = "unapproved"
        with self.assertRaisesRegex(ValueError, "model"):
            self.compare()
        self.actual.update(model_proto_sha256="ordered", optimized=True)
        with self.assertRaisesRegex(ValueError, "optimized"):
            self.compare()

    def test_decision_records(self):
        pq.write_table(pa.Table.from_pylist([dict(sample_id=1)]), self.run / "decisions.parquet")
        with self.assertRaisesRegex(ValueError, "metadata"):
            self.compare()


if __name__ == "__main__":
    unittest.main()
