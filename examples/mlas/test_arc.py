"""ARC scoring and projection controls without model downloads or QEMU."""

from hashlib import sha256
from pathlib import Path
from struct import unpack as fields
import subprocess
import tempfile
import unittest

import numpy as np

from arc_exchange import permute, swaps, unsafe
from arc_gain import certify_cell, events, verify_values
from arc_prefix import audit_pair
from arc_proof import captures, load, unpack, verify
from arc_scores import compare, select, transition, units
from direct_run import measured
from projection import Query
from qworker import VOCAB


class TestArc(unittest.TestCase):
    def test_unreordered_repetitions(self):
        positions = np.array([-1, 7, 8, 8, 7, -1], "<i4")
        a = np.zeros((6, 9, 4864), "u1")
        a[:, 7:, :] = 253
        z = np.full(6, 253, "u1")
        raw = np.zeros((6, 9, 896), "<i4")
        raw[:, 7:, 62] = 1134
        changed = raw.copy()
        changed[[1, 4], 7, 62] = 0
        changed[[2, 3], 8, 62] = 0
        scores = np.zeros((6, VOCAB), "<f4")
        with tempfile.TemporaryDirectory(prefix="direct-") as tmp:
            def run():
                np.savez(Path(tmp)/"guest-24-7.npz", positions=positions, activation=a, zero=z,
                         raw=raw, changed=changed, scores=scores)
                return measured(Path(tmp), 24, "guest", 9, scores[0])

            self.assertEqual(run()[1], 253)
            scores[4, -1] = -0.
            with self.assertRaisesRegex(ValueError, "repeat"):
                run()
            scores[4, -1] = 0.
            changed[1, 8, 62] = 0
            with self.assertRaisesRegex(ValueError, "integer"):
                run()
            changed[1, 8, 62] = 1134
            a[-1, 6, 0] = 3
            with self.assertRaisesRegex(ValueError, "raw integers"):
                run()

    def test_single_cell(self):
        a = np.array([[3, 4, 5, 6], [7, 8, 253, 253]], dtype="<u1")
        b = np.array([[0, 1], [2, 3], [-7, 4], [-127, 5]], dtype="<i1")
        after = (a.astype("<i4") - 253) @ b
        before = after.copy()
        before[1, 0] += 1134
        clip = dict(position=1, channel=2, activation=[253, 253], weight=[-7, -127], pair_sum=-33902)
        event, = events(dict(clips=1, verified=[dict(column=0, clips=[clip])]))
        self.assertEqual(event["undo"], -1134)
        with tempfile.TemporaryDirectory(prefix="arc-cell-") as tmp:
            result = certify_cell(Path(tmp), event, before, after, a, b)
            self.assertEqual(result["before"] - result["after"], 1134)
            for args in [(dict(event, channel=0), before, after, a, b),
                         (event, before, after, a[:-1], b),
                         (event, before, after, a, np.zeros_like(b))]:
                with self.assertRaises(subprocess.CalledProcessError):
                    certify_cell(Path(tmp), *args)
            after[0, 1] += 1
            with self.assertRaises(subprocess.CalledProcessError):
                certify_cell(Path(tmp), event, before, after, a, b)
            a[1] = 253
            after = (a.astype("<i4") - 253) @ b
            before = after.copy()
            before[1, 0] = 1134
            result = certify_cell(Path(tmp), event, before, after, a, b, zero=253)
            self.assertEqual((result["before"], result["after"]), (1134, 0))
            with self.assertRaises(subprocess.CalledProcessError):
                certify_cell(Path(tmp), event, before, after, a, b, zero=254)

    def test_repeat_and_accumulated_corrections(self):
        spec = dict(corrections=[(0, 1, 3), (0, 1, 8), (0, 1, -1)], tokens=[0, 1, 2], gold=1)
        counts = np.array([0, 3, 1, 2, 2, 1], dtype="<i4")
        raw = np.tile(np.array([[7, 0, 0]], dtype="<i4"), (6, 1, 1))
        changed = raw.copy()
        changed[:, 0, 1] = [0, 10, 3, 11, 11, 3]
        scores = np.zeros((6, VOCAB), dtype="<f4")
        scores[:, :3] = changed[:, 0]
        report = dict(projection=dict(rows=1, n=3, left_sha256=sha256(raw[0]).hexdigest(),
                                      right_sha256=sha256(changed[1]).hexdigest()))
        data = dict(counts=counts, scores=scores, raw=raw, changed=changed)
        self.assertEqual(verify_values(data, spec, report), (1, 2, 3))
        scores[-1, -1] = -0.
        with self.assertRaisesRegex(ValueError, "repeated call"):
            verify_values(data, spec, report)
        scores[-1, -1] = 0.
        changed[2, 0, 2] = 5
        with self.assertRaises(AssertionError):
            verify_values(data, spec, report)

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
        body = ab*32 + bb*32 + ab*32 + b"".join(packed["exchange"]) + ab*4 + bb*32 + ab*32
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
            here = Path(__file__).resolve().parent
            work = Path(tmp)
            b.tofile(work/"before.s8")
            b[p].tofile(work/"after.s8")
            (work/"order.txt").write_text("4 2 0 2 1 3")
            a.tofile(work/"activation.u8")
            (work/"points.u8").write_bytes(bytes([255, 255]))

            def full():
                z.tofile(work/"raw.i32")
                y.tofile(work/"exact.i32")
                return subprocess.run(
                    ["lake", "env", "lean", "-DwarningAsError=true", "--run", here/"OnePair.lean",
                     work/"before.s8", work/"after.s8", work/"order.txt", "0", "0", work],
                    cwd=here.parents[1], text=True, stdout=subprocess.PIPE).returncode

            self.assertEqual(full(), 0)
            # The delta still agrees when both observed copies are wrong.
            z[0, 1] += 1
            y[0, 1] += 1
            self.assertEqual(full(), 1)
            y[0, 1] -= 1
            with self.assertRaises(AssertionError):
                audit_pair(left, right, Path(tmp))


if __name__ == "__main__":
    unittest.main()
