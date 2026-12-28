"""NumPy regression tests. Set LF_DNNL_RUNNER to also exercise the CPU JIT."""

import csv
from hashlib import sha256
from importlib.util import find_spec
import json
import os
import struct
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import arc_capture
import arc_replay
import switch_records
import switch_site
import solo_replay
from certificate import prove, reconstruct, source
from threshold_test import ThresholdTests as ThresholdTests
from check import (DECODE_SHA, DOWN_SHA, LAYOUTS, PREFILL_SHA, Q_SHA, check_layout, compare,
                   execute, inspect_dispatch)
from reference import (MODEL_SHA, Projection, demo, domain_counts, oracle, pair_starts,
                       peak_weight)

if find_spec("onnx") and find_spec("onnxruntime"):
    from fold_test import FoldTests as FoldTests

EVIDENCE = Path(__file__).with_name("evidence")


def arrays(a, b, z=136):
    return dict(a=np.asarray(a, dtype=np.uint8), b=np.asarray(b, dtype=np.int8),
                a_zero=np.uint8(z), b_zero=np.int8(0))


def corners():
    w = np.arange(-128, 128, dtype=np.int8)
    b = np.vstack((np.repeat(w, 256), np.tile(w, 256)))
    a = [[255, 255], [255, 0], [0, 255], [0, 0],
         [136, 136], [128, 128], [129, 129], [1, 1]]
    return Projection.read(arrays(a, b, z=255))


def balanced():
    b = np.array([127, -127] * 518 + [7, -7])
    a = np.where(b > 0, 255, 0)
    return Projection.read(arrays([a, 255 - a], b[:, None], z=136))


class ArcCaptureTests(unittest.TestCase):
    def test_full_arc_archive(self):
        result = arc_replay.replay(EVIDENCE)
        self.assertEqual(result["all"], dict(forced=1607, unrestricted=2506, both=1520,
                                              answer_only=87, vocabulary_only=986, neither=955))
        info = json.loads((EVIDENCE / "q3arc.json").read_text())
        self.assertEqual((info["requests"], info["tokens"], info["lengths"]["distinct"]), (3548, 208360, 127))
        self.assertEqual(info["direct_control"]["vs_folded"], dict(rows=3548, words=539068897))
        self.assertEqual(info["widths"], {"3": 11, "4": 3530, "5": 7})
        self.assertTrue(info["same_primitive_sequence"])
        hashes = {"direct": "95b6975ac3464e6257e0e236d69d4738014e687d2a8acd3587b5939c9ca08678",
                  "exact": "658402f26d5bdb506fae52077a08eaa74fe25ba43a1fa69d5bcaf53620ecc5b8"}
        for key, run in info["runs"].items():
            self.assertEqual(run["final_logits_sha256"], hashes["direct" if key == "dnnl-direct" else "exact"])
            self.assertEqual(run["extraction"]["vocabulary_values"], 539068928)
        data = (EVIDENCE / "q3tokens.i32").read_bytes()
        self.assertEqual(sha256(data).hexdigest(), "c3415aef3921da4c874e58e4c0f2e42cd5f867188ac1d5c16d217a969cb2d3ac")
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path / "q3arc.json").write_text(json.dumps(info))
            (path / "q3tokens.i32").write_bytes(data[:-4])
            with self.assertRaisesRegex(ValueError, "token pairs"):
                arc_replay.replay(path)
            (path / "q3tokens.i32").write_bytes(data)
            self.assertIsNone(info["capture_sources_sha256"])
            for capture in ({}, dict(info["verification_sources_sha256"], unexpected="0"*64)):
                info["capture_sources_sha256"] = capture
                (path / "q3arc.json").write_text(json.dumps(info))
                with self.assertRaisesRegex(ValueError, "source hashes"):
                    arc_replay.replay(path)
            info["capture_sources_sha256"] = info["verification_sources_sha256"].copy()
            (path / "q3arc.json").write_text(json.dumps(info))
            self.assertEqual(arc_replay.replay(path), result)
            info["runs"]["ort-folded"]["final_logits_sha256"] = hashes["direct"]
            (path / "q3arc.json").write_text(json.dumps(info))
            with self.assertRaisesRegex(ValueError, "different repair"):
                arc_replay.replay(path)

    def test_solo_archive(self):
        results = solo_replay.replay(EVIDENCE)
        self.assertEqual([results[k]["avx2"]["baseline"] for k in ("10", "14")], ["B", "B"])
        self.assertEqual([results[k]["guest"] for k in ("10", "14")], ["A", "B"])
        self.assertEqual((results["14"]["adjacent"], results["14"]["perm"]), ("C", "D"))
        self.assertEqual(sum(len(r["zeros"]) for r in results.values()), 42)
        self.assertEqual(sum(r["guest_differences"] for r in results.values()), 8)
        info = json.loads((EVIDENCE / "solo.json").read_text())
        self.assertEqual(sum(r["guest_bytes"] for r in info["integers"].values()), 11769600)
        self.assertEqual(info["runs"]["avx2"]["dispatch"]["calls"], 109*168)
        self.assertEqual(info["runs"]["native"]["dispatch"]["implementations"],
                         {"brg_matmul:avx512_core_vnni": 109*168})
        data = (EVIDENCE / "solo.bin").read_bytes()
        rows = solo_replay.unpack(data, info["runs"])
        self.assertEqual(sha256(data).hexdigest(), "6a6fcbd2ff2573be4553e73d27cd01a008e938d0ee59db5b9cec8ce5b38c4c27")
        for question, position, expected, token in (("10", "44", 1, 425), ("14", "12", 2, 356),
                                                    ("14", "37", 2, 356)):
            tested = rows[question]["avx2"][position]
            self.assertEqual((tested["answer"], tested["top"]), (expected, token))
        for bad in (data[:-1], data+b"x", data[:-1]+bytes([data[-1] ^ 1])):
            with self.assertRaises(ValueError):
                solo_replay.analyze(info, bad)
        info["runs"]["native"]["cases"]["14"]["correction"] *= -1
        with self.assertRaisesRegex(ValueError, "wrong zero-row"):
            solo_replay.analyze(info, data)

    def test_paired_decisions(self):
        import paired_proof
        for key, expected in (("switch", (970, 462, 325, 116, 21)), ("solo", (84, 49, 20, 15, 14))):
            result = paired_proof.check(EVIDENCE, key, lean=False)
            self.assertEqual(tuple(result["totals"][k] for k in ("rows", "changed", "lost", "gained", "switched")),
                             expected)
            self.assertGreater(int(result["radius_units"]), 0)

    def test_switch_archive(self):
        records = switch_records.replay(EVIDENCE)
        info = json.loads((EVIDENCE / "q3switch.json").read_text())
        self.assertEqual(info["records_sha256"], "8c6d554ea73f351a3dd24f46e5afb4a534ec6532f42524166f17da72b5d2fef2")
        self.assertEqual((EVIDENCE / "q3switch.bin").stat().st_size, 970 * 36)
        for key, expected in zip(("3102-0", "3102-1", "3103-0", "3103-1"),
                                 ((331, 249, 211), (226, 105, 91), (222, 32, 32), (191, 76, 68)), strict=True):
            self.assertEqual(tuple(records[key][k] for k in ("cells", "changed", "changed_one_pair")), expected)
            run = info["sweeps"][key]
            self.assertTrue(run["vocabulary"]["accepted"])
            self.assertEqual(run["vocabulary"]["rows"], expected[0]+1)
            self.assertEqual(run["repeat"]["rows"], expected[0]+3)
            self.assertEqual(run["repeat"]["dispatch"]["calls"], (expected[0]+3)*196)
            self.assertEqual(run["repeat"]["untapped_sha256"], info["graph"]["untapped_sha256"])
        self.assertIn("declarations with no errors", info["proof"]["nanoda"])
        page = switch_site.PAGE.read_text()
        self.assertEqual(switch_site.rendered(page, EVIDENCE), page)

    def test_switch_rejections(self):
        good = [0, 0, 0, 1, 0, 1, struct.pack("<4f", -1, 2, 2, 1), 425]
        pack = switch_records.RECORD.pack

        def check(chunk):
            return switch_records.analyze(chunk, 0, 362, 1)

        row = pack(*good)
        self.assertEqual(check(row)["answers"], [0, 1, 0, 0])
        self.assertEqual(switch_records.radius(good[6]), 0)
        for bad in (b"", row[:-1], row + row):
            with self.assertRaises(ValueError):
                check(bad)
        for i, value in enumerate((196, 1, 2048, 0, -32512, 0, bytes.fromhex("0000807f")+bytes(12), 151936)):
            bad = good.copy()
            bad[i] = value
            with self.assertRaises(ValueError):
                check(pack(*bad))

    def test_dot_capture(self):
        info = json.loads((EVIDENCE / "q3dots.json").read_text())
        self.assertTrue(info["compared_full_rows"])
        self.assertEqual(info["dispatch"]["calls"], 1176)
        for name, rows in info["runs"].items():
            self.assertEqual(sum(r["cells"] for r in rows.values()), 47136768)
            direct = name == "dnnl-direct"
            for scope, count in (("potential", 4566), ("clipped", 492), ("changed", 417)):
                self.assertEqual(sum(r[scope] for r in rows.values()), count if direct else 0)

    def test_projection_diagnostic(self):
        cancel = Projection.read(arrays([[255, 255, 255, 128]], [[127], [2], [-128], [-2]]))
        for case in (cancel, corners()):
            ref = oracle(case)
            observed = ref.paired.astype("<i4")
            stats, event = arc_capture.projection(case.a, case.z, case.b, observed)
            self.assertEqual(stats["potential"], ref.unsafe)
            self.assertEqual(stats["clipped"], ref.saturated)
            self.assertEqual(stats["changed"], int(np.count_nonzero(ref.paired != ref.exact)))
            if case is cancel:
                self.assertIsNone(event)
            else:
                self.assertEqual(event["raw"], sum(x*y for x, y in zip(event["a"], event["b"], strict=True)))
                self.assertEqual(event["observed"] - event["exact"], event["clipped"] - event["raw"])
            observed[0, -1] += 1
            with self.assertRaisesRegex(RuntimeError, "outside adjacent-pair"):
                arc_capture.projection(case.a, case.z, case.b, observed)

    def test_binary32_units(self):
        for word, expected in ((0, 0), (0x80000000, 0), (1, 1), (0x80000001, -1),
                               (0x7fffff, 0x7fffff), (0x800000, 0x800000),
                               (0x3f800000, 2**149), (0xbf800000, -2**149),
                               (0x7f7fffff, 0xffffff << 253)):
            self.assertEqual(arc_replay.units(word), expected)
        for word in (0x7fc12345, 0x7f800000, 0xff800000):
            with self.assertRaises(ValueError):
                arc_replay.units(word)

    def test_compare_full_rows(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            a = np.zeros((33, 7), "<f4")
            b = a.copy()
            b[0, 0] = -0.0
            b[32, 6] = 1.0
            a.tofile(root / "a")
            b.tofile(root / "b")
            observed = arc_capture.words(root / "b", 33, 7)
            source = arc_capture.words(root / "a", 33, 7)
            self.assertEqual(arc_capture.differences(source, observed), {"rows": 2, "words": 2})
            self.assertEqual(arc_capture.differences(source, source), {"rows": 0, "words": 0})
            for rows in (32, 34):
                with self.assertRaises(RuntimeError):
                    arc_capture.words(root / "a", rows, 7)
            b[0, 6] = np.inf
            with self.assertRaises(RuntimeError):
                arc_capture.differences(source, b.view("<u4"))

    def test_dispatch_by_question(self):
        header = sorted(arc_capture.BUILD)
        calls = [arc_capture.KERNEL + f"{m}x{k}:{k}x5,0.22" for m in (7, 8) for k in (2, 3, 3)]

        def check(lines):
            return arc_capture.dispatch(lines, [7, 8], {(2, 5): 1, (3, 5): 2})

        result = check(header + calls)
        self.assertEqual(result["calls"], 6)
        self.assertEqual(result["by_weight"], {"2x5": 2, "3x5": 4})
        for altered in (calls[:-1], calls + [calls[0]], calls[3:] + calls[:3],
                        [s.replace("gemm:jit", "ref") for s in calls],
                        [s.replace("src0:0:s32", "src0:0:f32") for s in calls]):
            with self.assertRaises(RuntimeError):
                check(header + altered)
        with self.assertRaises(RuntimeError):
            check(header[:-1] + calls)

    def test_answer_order_and_vocabulary_order(self):
        codes = [3, 4, 1, 0, 2]
        low = np.finfo("<f4").min
        first = np.asarray([5, 4, 5, low, low], "<f4").tobytes()
        second = np.asarray([5, 6, 1, low, low], "<f4").tobytes()
        changed = bytes([2, 0, 0, 1]) + first + second
        steady = bytes([2, 0, 0, 0]) + first + first
        rows = changed*2 + steady*2
        ids = np.array([[1, 7], [6, 6], [6, 7], [1, 1]], "<i4")
        stats = arc_capture.choice_scope(rows, ids, codes, 8)
        self.assertEqual(stats["changes"], dict(both=1, neither=1, vocabulary_only=1, answer_only=1))
        self.assertEqual(stats["folded"], dict(outside=2, earlier_tie=2, agreed=0))
        self.assertEqual(stats["direct"], dict(outside=3, earlier_tie=1, agreed=0))
        for wrong in (4, 8, -1):
            ids[0, 0] = wrong
            with self.assertRaises(RuntimeError):
                arc_capture.choice_scope(rows, ids, codes, 8)

    def test_recode_binding(self):
        rows = [(None, 0, 3, 2, None)]
        scores = np.asarray([[4.0, 3.0, 1.0, -1.0, -1.0]], "<f4")
        raw = bytes([2, 2, 0, 1]) + scores.tobytes() + bytes(20)
        match = arc_capture.recode(raw, rows, np.array([0]), scores)
        self.assertEqual(match, {"changed_scores": 0, "changed_winners": 0})
        scores[0, 1] = 5
        diff = arc_capture.recode(raw, rows, np.array([1]), scores)
        self.assertEqual(diff, {"changed_scores": 1, "changed_winners": 1})
        for bad in (raw[:-1], bytes([3]) + raw[1:]):
            with self.assertRaises(RuntimeError):
                arc_capture.recode(bad, rows, np.array([0]), scores)


class ReferenceTests(unittest.TestCase):
    def test_tight_binary32_range(self):
        case = balanced()
        self.assertEqual(255 * peak_weight(case.b), 2**24 - 1)
        self.assertGreater(255 * np.abs(case.b.astype(int)).sum(), 2**24)
        np.testing.assert_array_equal(oracle(case).exact, [[2**24 - 1], [1 - 2**24]])
        for i, change in ((-1, -1), (-2, 1)):
            b = case.b.copy()
            b[i] += change
            with self.assertRaisesRegex(ValueError, "accumulator"):
                Projection.read(arrays(case.a, b))

    def test_all_weights(self):
        case = corners()
        ref = oracle(case)
        unsafe, low, high = domain_counts()
        self.assertEqual((unsafe, low, high), (16257, 78847501, 74715870))
        domain = json.loads((EVIDENCE / "domain.json").read_text())
        self.assertEqual(domain["totals"], dict(quadruples=2**32, a_zero=136, unsafe=unsafe,
                                                below_i16=low, above_i16=high))
        self.assertEqual(domain["backends"]["avx2"]["direct_changes"], low + high)
        self.assertEqual(domain["backends"]["native"]["direct_changes"], 0)
        for backend in domain["backends"].values():
            self.assertEqual(backend["sparse_errors"], 0)
        self.assertEqual((ref.unsafe, ref.saturated), (16257, 16501))
        left, right = case.b.astype(np.int32)
        total = left + right
        residual = total - np.clip(total, -128, 128)
        self.assertTrue(np.all(np.abs(total - residual) <= 128))
        for v in (right - residual, residual):
            self.assertTrue(np.all((-128 <= v) & (v <= 127)))
        self.assertTrue(np.all(ref.exact[0] == 0))
        np.testing.assert_array_equal(ref.paired[0] != 0, residual != 0)
        np.testing.assert_array_equal(ref.primary, (case.a.astype(np.int64) - 255)
                                      @ np.vstack([left, right - residual]))

    def test_against_dense_pair_sums(self):
        rng = np.random.default_rng(1984)
        for k, z in ((2, 0), (6, 1), (36, 127), (130, 128), (384, 255),
                     (258, 136), (514, 140), (766, 0), (768, 97), (770, 13)):
            a = rng.integers(256, size=(13, k), dtype=np.uint8)
            b = rng.integers(-128, 128, size=(k, 23), dtype=np.int8)
            ref = oracle(Projection.read(arrays(a, b, z)))
            # Pad each tile separately, keeping singleton products unchanged.
            products = a[:, :, None].astype(np.int64) * b
            width = k if k <= 256 else (k + 1) // 2 if k < 768 else 384
            tiles = np.split(products, range(width, k, width), axis=1)
            padded = [np.pad(t, ((0, 0), (0, t.shape[1] % 2), (0, 0))) for t in tiles]
            raw = np.concatenate(padded, axis=1).reshape(13, -1, 2, 23).sum(axis=2)
            clipped = np.clip(raw, -32768, 32767)
            self.assertEqual(ref.saturated, np.count_nonzero(raw != clipped))
            np.testing.assert_array_equal(ref.paired, clipped.sum(axis=1) - z * b.sum(axis=0))

    def test_odd_restart(self):
        a = np.full((1, 258), 255)
        b = np.zeros((258, 2))
        b[129:131, 0] = 127  # the first pair of tile 2
        b[128:130, 1] = 127  # a singleton followed by a new tile
        ref = oracle(Projection.read(arrays(a, b)))
        self.assertEqual((ref.unsafe, ref.saturated), (1, 1))
        np.testing.assert_array_equal(ref.exact, [[30226, 30226]])
        np.testing.assert_array_equal(ref.paired, [[-1777, 30226]])
        np.testing.assert_array_equal(ref.primary, [[15232, 30226]])

    def test_cancellation_and_permutation(self):
        # Two opposite clipping errors cancel in the final i32.
        case = Projection.read(arrays([[255, 255, 255, 128]], [[127], [2], [-128], [-2]]))
        ref = oracle(case)
        self.assertEqual(ref.saturated, 2)
        np.testing.assert_array_equal(ref.exact, ref.paired)
        # Jointly permuting K preserves the exact dot but can remove saturation.
        case = Projection.read(arrays([[255, 255, 112, 78]], [[127], [127], [-64], [-64]]))
        perm = [0, 2, 1, 3]
        other = Projection.read(arrays(case.a[:, perm], case.b[perm]))
        np.testing.assert_array_equal(oracle(case).exact, oracle(other).exact)
        self.assertNotEqual(oracle(case).paired.item(), oracle(other).paired.item())

    def test_profile(self):
        data = arrays([[0, 255]], [[127], [-128]])
        for key, value in [
            ("a", np.array([[0, 255]])), ("a", np.ones((2, 3), dtype=np.uint8)),
            ("b", np.ones((2, 1), dtype=np.uint8)), ("b_zero", np.int8(1)),
            ("b_zero", np.zeros(2, dtype=np.int8)), ("a_zero", np.int32(1)),
            ("a_zero", np.array([136], dtype=np.uint8)),
            ("expected", np.zeros((1, 1), dtype=np.int64)),
            ("attention_mask", np.array([2])),
        ]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                Projection.read({**data, key: value})
        with self.assertRaisesRegex(ValueError, "accumulator"):
            Projection.read(arrays(np.zeros((1, 516)), np.full((516, 1), -128)))
        with self.assertRaisesRegex(AssertionError, "recorded"):
            oracle(Projection.read(dict(data, expected=np.zeros((1, 1), dtype=np.int32))))

    def test_reject_changed_outputs(self):
        case = demo()
        ref = oracle(case)
        values = np.stack([ref.paired, ref.paired + case.z * case.b.sum(axis=0),
                           ref.primary, ref.exact, ref.exact])
        self.assertEqual(compare(values, case, ref, "avx2"), 11)
        for i in range(5):
            changed = values.copy()
            changed[i, 0, 0] += 1
            with self.subTest(i=i), self.assertRaises(AssertionError):
                compare(changed, case, ref, "avx2")

    def test_reject_unexpected_dispatch(self):
        for mode, isa, impl in [("native", "avx512_core_amx", "brg_matmul:avx512_core_amx"),
                                ("vnni", "avx2", "gemm:jit"),
                                ("avx2", "avx2", "ref:any")]:
            log = f"probe 3.15.0 cpu_isa_{isa} {impl} 1"
            with self.subTest(mode=mode), self.assertRaisesRegex(RuntimeError, "VNNI|AVX2"):
                inspect_dispatch(log, None, mode, 1, (8, 64, 32))


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        self.report = json.loads((EVIDENCE / "minilm.json").read_text())

    def test_layout_counts(self):
        report = json.loads((EVIDENCE / "layout.json").read_text())
        self.assertEqual(report["groups"], json.loads(json.dumps(LAYOUTS)))
        for mode, backend in report["backends"].items():
            for group, shapes in LAYOUTS.items():
                total = direct = misses = 0
                for m, k, n in shapes:
                    ranges = backend["observed_starts"][str(k)]
                    actual = [i for first, last in ranges for i in range(first, last + 1, 2)]
                    expected = pair_starts(k).tolist() if mode == "avx2" else []
                    self.assertEqual(actual, expected)
                    self.assertIn(f"{m}x{k}:{k}x{n}", backend["execution"][f"{m}x{k}x{n}"])
                    total += m * (k - 1)
                    direct += m * len(actual)
                    misses += m * sum(i % 2 for i in actual)
                self.assertEqual(backend["counts"][group], dict(
                    shapes=len(shapes), observations=total, direct_changes=direct,
                    global_errors=misses, blocked_errors=0))

    def test_qwen_trace_and_totals(self):
        table = EVIDENCE / "qwen.projections.tsv"
        qwen = json.loads((EVIDENCE / "qwen.json").read_text())
        self.assertEqual(sha256(table.read_bytes()).hexdigest(), qwen["projections_tsv_sha256"])
        with table.open(newline="") as f:
            observations = list(csv.DictReader(f, delimiter="\t"))
        self.assertEqual(len(observations), 336)
        for phase, info in qwen["phases"].items():
            rows = [r for r in observations if r["phase"] == phase]
            totals = info["totals"]
            self.assertEqual(len(rows), 168)
            self.assertEqual(sum(int(r["n"]) for r in rows), qwen["bounds"]["columns"])
            self.assertEqual(sum(int(r["m"])*int(r["n"]) for r in rows), totals["outputs"])
            self.assertEqual(sum(int(r["clipped"]) for r in rows), totals["modeled_clipped_words"])
            for mode in ("avx2", "native"):
                self.assertEqual(sum(int(r[mode]) for r in rows), totals["direct_changes"][mode])
            probes = [(info["first_clipped"], DECODE_SHA if phase == "decode" else PREFILL_SHA)]
            if phase == "prefill":
                probes.append((info["down_projection"], DOWN_SHA))
            for site, digest in probes:
                row = rows[site["index"]]
                self.assertEqual(row["input_sha256"], digest)
                a, b = (site["live_lanes"][s] for s in ("avx2", "native"))
                products = np.array(a["a_u8"]) * np.array(a["b_s8"])
                np.testing.assert_array_equal(a["words"],
                                              np.clip(products.reshape(2, 2).sum(1), -32768, 32767))
                self.assertEqual(a["after"] - a["before"], sum(a["words"]))
                self.assertEqual(b["after"] - b["before"], products.sum())
                self.assertEqual(a["direct"] - b["direct"], sum(a["words"]) - products.sum())
                for lane in (a, b):
                    self.assertEqual(lane["direct"], lane["raw"] - int(row["a_zero"]) * lane["column_sum"])
                    self.assertEqual(lane["corrected"], b["direct"])
                if digest == DOWN_SHA:
                    self.assertEqual(a["store"]["destination_byte_offset"], 4*(25*896+62))
                    self.assertEqual([a["store"]["prior"], *a["store"]["changes"]], [6, 1140])
                    self.assertEqual(b["store"]["matrix_sha256"], row["exact_sha256"])
                    self.assertEqual(b["store"]["changes"], [-58184, -40727, 6])

    def test_totals(self):
        rows, totals = self.report["projections"], self.report["totals"]
        self.assertEqual(self.report["model_sha256"], MODEL_SHA)
        self.assertEqual(rows[0]["input_sha256"], Q_SHA)
        self.assertEqual(len({r["node"] for r in rows}), 36)
        self.assertEqual(len(rows), totals["projections"])
        for key in ("unsafe", "modeled_clipped_words", "active_outputs", "active_paired_changes"):
            self.assertEqual(sum(r[key] for r in rows), totals[key])
        for key, axis in (("outputs", 0), ("weights", 1)):
            self.assertEqual(sum(r["mkn"][axis] * r["mkn"][2] for r in rows), totals[key])
        self.assertEqual(max(r["max_abs_pair_error"] for r in rows), totals["max_abs_pair_error"])
        for mode in ("avx2", "native"):
            changes = [r["direct_changes"][mode] for r in rows]
            self.assertEqual(sum(changes), totals["direct_changes"][mode])
            self.assertEqual(np.count_nonzero(changes), totals["affected_projections"][mode])
        self.assertEqual(totals["direct_changes"], {"avx2": 36920, "native": 0})
        for key in ("compensation_errors", "primary_errors", "sparse_errors", "split_errors"):
            self.assertEqual(totals[key], 0)

    def test_registers_and_compensation(self):
        z = self.report["projections"][0]["a_zero"]
        avx, vnni = (self.report["backends"][mode]["live_lane"] for mode in ("avx2", "native"))
        for key in ("a_u8", "b_s8", "before", "column_sum", "corrected"):
            self.assertEqual(avx[key], vnni[key])
        x0, x1, x2, x3 = avx["a_u8"]
        b0, b1, b2, b3 = avx["b_s8"]
        pairs = [x0 * b0 + x1 * b1, x2 * b2 + x3 * b3]
        np.testing.assert_array_equal(avx["words"], np.clip(pairs, -32768, 32767))
        self.assertEqual(avx["widened"], sum(avx["words"]))
        self.assertEqual(avx["after"], avx["before"] + avx["widened"])
        self.assertEqual(vnni["after"], vnni["before"] + sum(pairs))
        for lane in (avx, vnni):
            self.assertEqual(lane["direct"], lane["raw"] - z * lane["column_sum"])
        difference = avx["after"] - vnni["after"]
        self.assertEqual(difference, avx["direct"] - avx["corrected"])
        self.assertEqual((difference, vnni["direct"]), (3153, -16966))
        self.assertEqual(vnni["direct"], vnni["corrected"])
        columns = self.report["proof"]["changed_columns"]
        self.assertEqual(len(set(columns)), 20)
        self.assertIn(17, columns)

    def test_portable_replay_rejects_changed_inputs_and_trace(self):
        # Generate a stand-in projection locally. No model or debugger needed.
        case = Projection.read(dict(arrays(np.zeros((1, 384)), np.zeros((384, 384))),
                                    expected=np.zeros((1, 384), dtype=np.int32)))
        with self.assertRaisesRegex(ValueError, "input differs"):
            reconstruct(case, self.report)
        q = self.report["projections"][0]
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "input.bin"
            case.write(path)
            q["input_sha256"] = sha256(path.read_bytes()).hexdigest()
        with self.assertRaisesRegex(ValueError, "reference differs"):
            reconstruct(case, self.report)
        q["exact_sha256"] = sha256(case.expected.astype("<i4")).hexdigest()
        avx, vnni = reconstruct(case, self.report)
        digest = sha256(source(case, avx, vnni).encode()).hexdigest()
        avx[1]["code"][0] ^= 1
        with patch("subprocess.run") as run, self.assertRaisesRegex(ValueError, "Lean source"):
            prove(case, avx, vnni, None, expected_digest=digest)
        run.assert_not_called()


class DeploymentEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.data = json.loads((EVIDENCE / "deployment.json").read_text())

    def timing(self, run, *, pairs=40):
        self.assertEqual((run["threads"], run["rounds"], run["pairs"]), (1, 2, pairs))
        for phase in ("prefill", "decode"):
            t = run[phase]
            times = np.asarray(t["samples_ns"])
            self.assertEqual(times.shape, (run["pairs"], 2))
            self.assertTrue(np.all(times > 0))
            paired = 100 * (times[:, 1] / times[:, 0] - 1)
            self.assertEqual(t["faster_pairs"], np.count_nonzero(paired < 0))
            np.testing.assert_allclose(t["medians_ms"], np.median(times, axis=0) / 1e6)
            np.testing.assert_allclose(t["paired_percentiles"], np.percentile(paired, [10, 50, 90]))

    def test_certified_layouts(self):
        graph, proof = self.data["graph"], self.data["proof"]
        self.assertEqual(proof["source_sha256"], sha256((EVIDENCE.parent / "Fold.lean").read_bytes()).hexdigest())
        self.assertIn("OneDNN.Fold.fused", proof["roots"])
        self.assertEqual((graph["layout_gathers"], graph["graph_nodes"]), ([96, 72], [3360, 3336]))
        tables = proof["rows"]["tables"]
        self.assertEqual(sum(t["sites"] for t in tables), graph["projections"])
        self.assertEqual(sum(t["k"]*t["n"] for t in tables), graph["weights"])
        for t in tables:
            plan = EVIDENCE.parents[1] / "qwen" / f"order-{t['k']}.txt"
            ids = np.fromstring(plan.read_text(), dtype="<i8", sep=" ")
            np.testing.assert_array_equal(np.sort(ids), np.arange(t["k"]))
            self.assertEqual(np.count_nonzero(ids != np.arange(t["k"])), t["moved"])
            self.assertEqual(sha256(ids).hexdigest(), t["table_sha256"])
            self.assertTrue(t["accepted"] and t["moved"] == t["lower_bound"] and not t["remaining"])
        cols = proof["columns"]
        self.assertTrue(cols["accepted"])
        self.assertEqual(cols["bytes"], graph["ordered_producers"] * 896 * 4864)
        self.assertEqual(cols["rejected_flip_offset"], cols["bytes"] - cols["width"])
        self.assertEqual(cols["table_sha256"], graph["order_sha256"])
        self.assertEqual(cols["table_sha256"], tables[1]["table_sha256"])

    def test_cpu_graphs(self):
        stock, graph = self.data["stock"], self.data["graph"]
        self.assertEqual((stock["requests"], stock["decisions"]), (128, 1760))
        for mode in ("avx2", "native"):
            backend = self.data["backends"][mode]
            self.timing(backend["timings"])
            calls = backend["dispatch"]
            self.assertEqual(sum(calls["implementations"].values()), 2*2*168)
            self.assertEqual(sum(calls["shapes"].values()), 2*2*168)
            generated, profile = backend["generations"], backend["profile"]
            self.assertEqual(generated["transcript_sha256"], stock["transcript_sha256"])
            self.assertEqual(generated["unequal_prompts"], 0)
            self.assertEqual(generated["generated_tokens"], stock["decisions"])
            self.assertEqual(profile, self.data["backends"]["avx2"]["profile"])
            for n, phase in ((1, "decode"), (26, "prefill")):
                a, b = (profile[name][str(n)] for name in ("explicit", "folded"))
                self.assertEqual(a["bytes"] - b["bytes"], graph["removed_u8_per_token"] * n)
                self.assertEqual((a["width_4864"], b["width_4864"]), (24, 0))
                self.assertEqual(profile[phase]["tensors"], 7*24)
                self.assertEqual(profile[phase]["elements"], 24*(n*(4*4864 + 896) + 2))

    def test_standard_optimizer(self):
        report = json.loads((EVIDENCE / "portable.json").read_text())
        graph = report["graph"]
        self.assertEqual(report["proof"], self.data["proof"])
        self.assertEqual(graph["custom_model_sha256"], self.data["graph"]["model_sha256"])
        self.assertEqual(graph["model_sha256"]["explicit"], report["proof"]["rows"]["rewritten_sha256"])
        opt = report["optimizer"]
        control = json.loads((EVIDENCE.parents[1] / "mlas/qwen.json").read_text())["fusion"]
        for key, old in (("stock", "stock"), ("explicit", "perm")):
            self.assertEqual(opt[key]["projection_inputs_sha256"], control[old]["projection_inputs_sha256"])
        for key in ("stock", "explicit", "folded"):
            self.assertEqual(opt[key]["projection_execs"], 2*168)
            self.assertEqual(opt[key]["down_execs"], 2*24)
        a, b = opt["explicit"], opt["folded"]
        self.assertEqual(a["down_op"], "MatMulIntegerToFloat")
        self.assertEqual(b["down_op"], "DynamicQuantizeMatMul")
        self.assertEqual(a["graph_nodes"] - b["graph_nodes"], 2*24)
        for key in ("Gather", "DynamicQuantizeLinear", "MatMulIntegerToFloat"):
            self.assertEqual(a["ops"][key] - b["ops"][key], 24)
        self.assertEqual(b["ops"]["DynamicQuantizeMatMul"] - a["ops"]["DynamicQuantizeMatMul"], 24)
        generations = report["generations"]
        self.assertEqual(generations["disabled"]["transcript_sha256"], self.data["stock"]["transcript_sha256"])
        for level in ("all", "disabled"):
            self.assertEqual(generations[level]["prompts"], 128)
            for name in ("explicit", "folded"):
                self.assertEqual(generations[level][name], dict(tokens=0, logits_sha256=0, kv_sha256=0))
        self.assertEqual(generations["between_levels"], dict(tokens=117, logits_sha256=128, kv_sha256=128))
        self.assertEqual(generations["all"]["generated_tokens"], 1785)
        self.timing(report["timings"])

    def test_qwen3_proof(self):
        report = json.loads((EVIDENCE / "q3fold.json").read_text())
        graph, proof = report["graph"], report["proof"]
        prior = json.loads((EVIDENCE.parents[1] / "deploy/evidence/qwen3.json").read_text())["models"]["perm"]
        self.assertEqual(graph["checkpoint_sha256"], prior["source"]["model_int8.onnx"]["sha256"])
        self.assertEqual(graph["explicit_sha256"], prior["candidate"]["model.onnx"]["sha256"])
        self.assertEqual(graph["plan_sha256"], prior["transform"]["plan_sha256"])
        self.assertEqual((graph["layout_gathers"], graph["graph_nodes"]), ([112, 84], [1424, 1396]))
        for key in ("roots", "source_sha256"):
            self.assertEqual(proof[key], self.data["proof"][key])
        self.assertEqual(proof["rows"], [dict(t, sites=len(t["sites"])) for t in prior["proof"]["tables"]])
        self.assertEqual(sum(t["sites"] for t in proof["rows"]), 196)
        self.assertEqual(sum(t["k"] * t["n"] for t in proof["rows"]), 440401920)
        down, = (t for t in proof["rows"] if t["k"] == 3072)
        cols = proof["columns"]
        self.assertTrue(cols["accepted"])
        self.assertEqual((cols["width"], cols["rows"], cols["bytes"]), (3072, 56*1024, 56*1024*3072))
        self.assertEqual(cols["rejected_flip_offset"], cols["bytes"] - cols["width"])
        self.assertEqual(cols["table_sha256"], graph["order_sha256"])
        self.assertEqual(cols["table_sha256"], down["table"])
        self.assertEqual(graph["removed_u8_per_token"], 28*3072)

    def test_qwen3_execution(self):
        report = json.loads((EVIDENCE / "q3fold.json").read_text())
        pins = json.loads((EVIDENCE.parents[1] / "mlas/qwen3.json").read_text())
        opt = report["optimizer"]
        for name, label in (("stock", "stock"), ("explicit", "perm")):
            self.assertEqual(opt[name]["projection_inputs_sha256"], pins["fusion"][label]["projection_inputs_sha256"])
        for name in ("stock", "explicit", "folded"):
            self.assertEqual((opt[name]["projection_execs"], opt[name]["down_execs"]), (392, 56))
        self.assertEqual([opt[k]["ops"]["DynamicQuantizeMatMul"] for k in ("explicit", "folded")], [0, 28])
        self.assertEqual([opt[k]["graph_nodes"] for k in ("explicit", "folded")], [806, 750])
        self.assertIn("avx512vnni=0", report["guest"]["flags"])
        for name in ("native", "native-optimized", "guest", "guest-optimized", "dnnl-avx2", "dnnl-native"):
            result = report["backends"][name]
            ref = pins["outputs"]["perm" if name.startswith("guest") else "native-stock"]
            self.assertEqual(result["tokens"], ref["tokens"])
            for key in ("logits_sha256", "kv_sha256"):
                self.assertEqual(result[key], ref[key])
                self.assertEqual(result["wiki"][key], ref["wiki"][key])
            self.assertTrue(result["greedy"]["accepted"] and result["wiki"]["greedy"]["accepted"])
            self.assertEqual((result["greedy"]["rows"], result["wiki"]["greedy"]["rows"]), (8, 128))
            if name.startswith("dnnl-"):
                calls = result["dispatch"]
                impl = "gemm:jit" if name.endswith("avx2") else "brg_matmul:avx512_core_vnni"
                self.assertEqual(calls["implementations"], {impl: 9*196})
                self.assertEqual(sum(calls["shapes"].values()), 9*196)
        self.assertEqual(report["plugin"]["weights"], 440401920)
        self.assertEqual(report["plugin"]["unsafe"], 0)
        self.assertLessEqual(report["plugin"]["peak_magnitude"], 2**24)
        self.timing(report["timings"], pairs=80)

    def test_export_on_emulated_avx2(self):
        guest = json.loads((EVIDENCE / "guest.json").read_text())
        graph = json.loads((EVIDENCE / "portable.json").read_text())["graph"]
        self.assertEqual(guest["model_sha256"], graph["model_sha256"]["folded"])
        self.assertIn("avx512vnni=0", guest["guest"])
        self.assertIn("avx2=1", guest["guest"])
        pins = json.loads((EVIDENCE.parents[1] / "mlas/qwen.json").read_text())["outputs"]
        for name, control in (("all", "optimized-perm"), ("disabled", "perm")):
            level = guest["levels"][name]
            self.assertEqual(level["control"], control)
            self.assertEqual(level["tokens"], pins[control]["tokens"])
            for key in ("logits_sha256", "kv_sha256"):
                self.assertEqual(level[key], pins[control][key])
                self.assertEqual(level["wiki"][key], pins[control]["wiki"][key])
            self.assertTrue(level["greedy"]["accepted"] and level["wiki"]["greedy"]["accepted"])
            self.assertEqual(level["greedy"]["rows"], 8)
            self.assertEqual(level["wiki"]["greedy"]["rows"], 128)


@unittest.skipUnless("LF_DNNL_RUNNER" in os.environ, "requires the optional oneDNN build")
class BackendTests(unittest.TestCase):
    def setUp(self):
        self.args = SimpleNamespace(runner=Path(os.environ["LF_DNNL_RUNNER"]).resolve(),
                                    trace=False, artifacts=None, domain=False)

    def test_actual_avx2(self):
        rng = np.random.default_rng(456)
        tail = Projection.read(arrays(rng.integers(256, size=(3, 18)),
                                      rng.integers(-128, 128, size=(18, 37)), z=0))
        odd = Projection.read(arrays(rng.integers(256, size=(5, 514)),
                                     rng.integers(-128, 128, size=(514, 37))))
        for case in (demo(), corners(), tail, odd, balanced()):
            ref = oracle(case)
            changes, *_ = execute(self.args, "avx2", 0, case, ref, {})
            self.assertEqual(changes, np.count_nonzero(ref.paired != ref.exact))

    def test_shifted_edges(self):
        for k, total, missed in [(256, 128, 0), (258, 128, 64), (514, 256, 128),
                                  (766, 382, 191), (768, 384, 0), (770, 385, 0)]:
            _, edges, misses = check_layout(self.args, "avx2", 0, (1, k, k - 1))
            self.assertEqual((edges.count("1"), misses.count("1")), (total, missed))

    def test_bad_binary(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "input.bin"
            demo().write(path)
            good = path.read_bytes()
            for invalid in [good[:-1], good + b"!", bytes(16)]:
                path.write_bytes(invalid)
                proc = subprocess.run([self.args.runner], cwd=tmp, capture_output=True)
                self.assertEqual(proc.returncode, 1)
                self.assertFalse((Path(tmp) / "output.bin").exists())


if __name__ == "__main__":
    unittest.main()
