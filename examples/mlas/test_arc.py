"""ARC scoring and projection controls without model downloads or QEMU."""

from pathlib import Path
from struct import unpack as fields
import tempfile
import unittest

import numpy as np

from arc_exchange import permute, swaps, unsafe
from arc_prefix import audit_pair
from arc_proof import captures, load, unpack, verify
from arc_scores import compare, select, transition, units
from projection import Query


class TestArc(unittest.TestCase):
    def test_unchanged_winner_does_not_hide_modified_score(self):
        for family in ("qwen25", "qwen3"):
            qs, left, right = [], [], []
            for row in load(family)["disabled"]:
                n, gold, a, b, *words = fields("<4B10I", row)
                qs.append(dict(choices=n+1, gold=gold))
                left.append(dict(prediction=a, bits=words[:n+1]))
                right.append(dict(prediction=b, bits=words[5:6+n]))
            report = dict(family=family, questions=qs, results={"stock": dict(rows=left), "perm": dict(rows=right)})
            verify(report)
            scores = left[0]["bits"]
            scores[(left[0]["prediction"]+1) % 4] ^= 1
            actual = np.array(scores, dtype="<u4").view("<f4").argmax()
            self.assertEqual(actual, left[0]["prediction"])
            with self.assertRaisesRegex(ValueError, "score records changed"):
                verify(report)

    def test_packed_sections(self):
        question = dict(choices=4, gold=2)
        a = dict(rows=[dict(bits=[4, 3, 2, 1], prediction=0)])
        b = dict(rows=[dict(bits=[3, 4, 2, 1], prediction=1)])
        records = {"keep-676-868": a, "keep-868": b, "keep-none": b, "keep-676": a}
        report = dict(questions=[question], results=dict(stock=a, perm=b),
                      isolation=dict(sample_id=0, exchange=dict(records=records)))
        packed = dict(captures(report))
        ab, = packed["disabled"]
        bb = packed["exchange"][0]
        self.assertEqual(ab[:4], bytes([3, 2, 0, 1]))
        self.assertEqual(ab[20:24], bytes.fromhex("ffff7fff"))
        self.assertEqual(bb[:4], bytes([3, 2, 1, 1]))
        self.assertEqual(packed["exchange"], [bb, ab, bb, ab])
        body = ab*32 + bb*32 + ab*32 + b"".join(packed["exchange"])
        self.assertEqual(unpack("qwen25", body)["exchange"], packed["exchange"])
        for data in (body[:-1], body+b"\0"):
            with self.assertRaises(ValueError):
                unpack("qwen25", data)

    def test_exact_swings_and_padding(self):
        codes = [2, 4, 0, 3, 1]
        words = np.array([[0, 99, 0x80000000, 3, 0], [4, 4, 4, 4, 7]], dtype="<u4")
        full = words.view("<f4")
        scores, ids = select(full, codes, np.array([3, 5]))
        self.assertEqual(ids.tolist(), [0, 1])
        self.assertEqual(scores[0, 3:].tolist(), [np.finfo(np.float32).min] * 2)
        a = dict(sample_id=0, prediction=0, units=list(map(units, scores[0, :3])))
        b = dict(sample_id=0, prediction=1, units=list(map(units, scores[1, :3])))
        self.assertEqual(transition(a, b, 2)["swing_units"], 3)
        self.assertEqual(transition(b, a, 2)["after_units"], 0)
        with self.assertRaises(ValueError):
            transition(a, dict(b, units=a["units"]), 2)
        full[0, 1] = np.nan  # Outside the offered answers.
        with self.assertRaises(ValueError):
            select(full, codes, np.array([3, 5]))

    def test_word_and_answer_changes_are_distinct(self):
        questions = [dict(split="test", gold=0)]
        full = {"stock": np.array([[0., -0., 0.]], dtype="<f4"),
                "perm": np.array([[0., 0., 0.]], dtype="<f4")}
        results = {key: dict(rows=[dict(bits=value.view("<u4")[0].tolist(), unrestricted=0,
                                        prediction=0)]) for key, value in full.items()}
        r = compare(questions, full, results)["stock -> perm"]["test"]
        self.assertEqual((r["full_words_changed"], r["option_words_changed"]), (1, 1))
        self.assertEqual((r["top_changed"], r["flips"]), (0, []))

    def test_disjoint_swaps(self):
        b = np.array([[127, 0], [127, 1], [0, 2], [0, 3],
                      [0, -128], [1, -127], [2, 0], [3, 0]], dtype="i1")
        self.assertEqual(unsafe(b), [0, 2])
        plan = swaps(b)
        self.assertEqual(len({i for pair in plan.values() for i in pair}), 4)
        for retained in ([], [0], [2], [0, 2]):
            order = permute(len(b), plan, retained)
            self.assertEqual(sorted(order.tolist()), list(range(len(b))))
            self.assertEqual(unsafe(b[order]), retained)

    def test_changed_column(self):
        a = np.array([[255, 255, 255, 255], [3, 7, 11, 13]], dtype="u1")
        b = np.array([[127, 0], [127, 1], [0, 2], [0, 3]], dtype="i1")
        p = np.array([0, 2, 1, 3], dtype="<i8")
        y = (a.astype("<i4") - 255) @ b
        z = y.copy()
        z[0, 0] -= 32003
        left = Query("a", a, b, 255, z, None)
        right = Query("a", a[:, p], b[p], 255, y, p)
        with tempfile.TemporaryDirectory(prefix="arc-") as tmp:
            result = audit_pair(left, right, Path(tmp), minimum=True)
            self.assertEqual((result["cells"], result["clips"], result["changed"]), (4, 1, 1))
            self.assertEqual(result["matrix"]["lower_bound"], 2)
            self.assertEqual(result["verified"][0]["deltas"], [-32003, 0])
            z[0, 1] += 1
            with self.assertRaises(AssertionError):
                audit_pair(left, right, Path(tmp))


if __name__ == "__main__":
    unittest.main()
