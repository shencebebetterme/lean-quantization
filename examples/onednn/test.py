"""NumPy regression tests. Set LF_DNNL_RUNNER to also exercise the CPU JIT."""

from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from certificate import prove, reconstruct, source
from check import Q_SHA, compare, execute, inspect_dispatch
from reference import MODEL_SHA, Projection, demo, domain_counts, oracle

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


class ReferenceTests(unittest.TestCase):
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
        for k, z in ((2, 0), (6, 1), (36, 127), (130, 128), (384, 255)):
            a = rng.integers(256, size=(13, k), dtype=np.uint8)
            b = rng.integers(-128, 128, size=(k, 23), dtype=np.int8)
            ref = oracle(Projection.read(arrays(a, b, z)))
            raw = (a[:, :, None].astype(np.int64) * b).reshape(13, -1, 2, 23).sum(axis=2)
            clipped = np.clip(raw, -32768, 32767)
            self.assertEqual(ref.saturated, np.count_nonzero(raw != clipped))
            np.testing.assert_array_equal(ref.paired, clipped.sum(axis=1) - z * b.sum(axis=0))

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


@unittest.skipUnless("LF_DNNL_RUNNER" in os.environ, "requires the optional oneDNN build")
class BackendTests(unittest.TestCase):
    def setUp(self):
        self.args = SimpleNamespace(runner=Path(os.environ["LF_DNNL_RUNNER"]).resolve(),
                                    trace=False, artifacts=None, domain=False)

    def test_actual_avx2(self):
        rng = np.random.default_rng(456)
        tail = Projection.read(arrays(rng.integers(256, size=(3, 18)),
                                      rng.integers(-128, 128, size=(18, 37)), z=0))
        for case in (demo(), corners(), tail):
            ref = oracle(case)
            changes, *_ = execute(self.args, "avx2", 0, case, ref, {})
            self.assertEqual(changes, np.count_nonzero(ref.paired != ref.exact))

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
