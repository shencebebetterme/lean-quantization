"""Offline regressions for the labeled classifier and its generated kernel certificate."""
from pathlib import Path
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


class ClassifierTest(unittest.TestCase):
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
