"""Offline regressions for the labeled classifier and its generated kernel certificate."""
from pathlib import Path
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "examples/digits"))
from dataset import archive, fit
from certificate import counts
from records import check_arrays, labeled_codes
from run import experiment
sys.path.insert(0, str(ROOT / "examples/pipeline"))
from batch_inputs import batch_source
from prediction_inputs import arrow_source, decisions_source
from check_alignment import swap


class ClassifierTest(unittest.TestCase):
    def test_prediction_certificate_inputs(self):
        reference = np.arange(1797, dtype=np.int64) % 10
        direct = (reference + 1) % 10
        source = decisions_source(reference, direct)
        self.assertEqual(source.count(".map predict = result"), 113)
        self.assertIn("(6, 7)]", source)
        for a, b in ((reference[:-1], direct), (reference, direct[:-1]),
                     (reference-1, direct), (reference, direct+1)):
            with self.assertRaises(ValueError):
                decisions_source(a, b)
        with self.assertRaises(TypeError):
            decisions_source(reference.astype(np.float64), direct)
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            for side in ("direct", "corrected"):
                dest = path/(side+"-proof")
                dest.mkdir()
                cert = dest/"Proof.lean"
                cert.write_text("import Arrow\nnamespace ArrowCase\nend ArrowCase\n")
            joined = arrow_source(path)
            self.assertIn("namespace DigitAudit.Direct", joined)
            self.assertIn("namespace DigitAudit.Corrected", joined)
            cert.write_text("import Arrow\n")
            with self.assertRaisesRegex(ValueError, "generated Arrow module"):
                arrow_source(path)

    def test_alignment_control(self):
        data = bytearray(300)
        data[76], data[282] = 8, 7
        chunks = [{"type": "int8", "offset": 0, "length": len(piece), "validity": None,
                   "data": piece.hex()} for piece in (data[:127], data[127:254], data[254:])]
        swap(chunks, 7)
        data[76], data[282] = 7, 8
        self.assertEqual("".join(chunk["data"] for chunk in chunks), data.hex())
        with self.assertRaisesRegex(ValueError, "unexpected prediction"):
            swap(chunks, 7)

    def test_complete_batch_literals(self):
        features = np.zeros((1797, 64), dtype=np.int32)
        labels = np.arange(1797) % 10
        features[-1, -1] = 16
        # Layout validation is separate. The generator receives an already
        # checked prefix and a little-endian payload in bias, weight order.
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"parameters"
            params = [-4194304]*10 + [8192]*640
            def write():
                path.write_bytes(b"\0"*8 + struct.pack("<650i", *params))
            write()
            source = batch_source(path, features, labels)
            self.assertEqual(source.count(".map (run params) = Optdigits.block"), 113)
            self.assertEqual(source.count("_valid : valid part"), 113)
            self.assertIn("16], 6)]", source)
            self.assertIn("theorem coeff9 : MatchesAt", source)
            with self.assertRaisesRegex(ValueError, "complete"):
                batch_source(path, features[:-1], labels[:-1])
            labels[0] = 10
            with self.assertRaisesRegex(ValueError, "out-of-profile"):
                batch_source(path, features, labels)
            labels[0] = 0
            features[0, 0] = 17
            with self.assertRaisesRegex(ValueError, "out-of-profile"):
                batch_source(path, features, labels)
            features[0, 0] = 0
            with self.assertRaises(TypeError):
                batch_source(path, features.astype(np.float32), labels)
            params[-1] = -1
            write()
            with self.assertRaisesRegex(ValueError, "coefficients"):
                batch_source(path, features, labels)
            params[0] = 1
            write()
            with self.assertRaisesRegex(ValueError, "biases"):
                batch_source(path, features, labels)
            path.write_bytes(path.read_bytes()[:-1])
            with self.assertRaisesRegex(ValueError, "650"):
                batch_source(path, features, labels)

    def test_digest_before_zip(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "wrong.zip"
            path.write_bytes(b"not the published dataset")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                archive(path)

    def test_fit(self):
        labels = np.arange(10, dtype=np.int64)
        x = np.zeros((10, 64), dtype=np.int64)
        x[:, 0] = labels
        w, b, step = fit(x, labels)
        np.testing.assert_array_equal(w[:, 0], labels * 512)
        np.testing.assert_array_equal(b, -(labels * 16) ** 2)
        peak = int(np.abs(x @ w.T + b).max())
        self.assertLessEqual(peak, 127 * step)
        self.assertGreater(peak, 127 * (step // 2))
        with self.assertRaisesRegex(ValueError, "missing training class"):
            fit(x[1:], labels[1:])

    def test_graphs_and_kernel(self):
        rng = np.random.default_rng(927)
        # Exercise multiple certificate blocks and a final block of size 1.
        train = (rng.integers(0, 17, (40, 64)), np.tile(np.arange(10), 4))
        test = (rng.integers(0, 17, (17, 64)), rng.integers(0, 10, 17))
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            report = experiment(path, train, test, uci=False)
            self.assertEqual(report["rows"], 17)
            self.assertGreater(report["changed_codes"], 0)
            self.assertEqual(report["corrected_changed_codes"], 0)
            self.assertEqual(report["corrected_changed_decisions"], 0)
            # Replace a later wrong prediction with a third wrong digit.
            # Both the first mismatch and all eight totals stay the same.
            with np.load(path / "io.npz", allow_pickle=False) as data:
                arrays = dict(data)
            rows = labeled_codes(path / "Cohort.lean")
            check_arrays(arrays, rows)
            labels, a, b, robust = (arrays[k] for k in ("labels", "onnx", "direct", "robust"))
            old = counts(labels, a, b, robust)
            i = int(np.flatnonzero((a != b) & (a != labels) & (b != labels))[-1])
            self.assertGreater(i, np.flatnonzero(a != b)[0])
            b[i] = min(set(range(10)) - {labels[i], a[i], b[i]})
            self.assertEqual(counts(labels, a, b, robust), old)
            with self.assertRaisesRegex(ValueError, rf"direct\({i},\)"):
                check_arrays(arrays, rows)
            # Alter only the final aggregate. Both block lemmas still hold.
            cohort = path / "Cohort.lean"
            source = cohort.read_text(encoding="utf-8")
            self.assertEqual(source.count("⟨17,"), 1)
            cohort.write_text(source.replace("⟨17,", "⟨18,"), encoding="utf-8")
            proc = subprocess.run(["lake", "env", "lean", cohort], cwd=ROOT,
                                  capture_output=True, text=True, timeout=90)
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("decide", proc.stdout)


if __name__ == "__main__":
    unittest.main()
