"""Recheck the board CLI, including failures, without model packages or network access."""

import argparse
import base64
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

import board
from refresh import HERE


class Board(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)
        self.report = json.loads(board.REPORT.read_text(encoding="utf-8"))
        self.crop = self.report["cases"]["crop"]["source"]
        self.logits = self.path / "173.bin"
        self.scores = self.path / "176.bin"
        self.logits.write_bytes(base64.b64decode(self.crop["logits_b64"]))
        self.scores.write_bytes(base64.b64decode(self.crop["scores_b64"]))

    def command(self, *args):
        return subprocess.run([sys.executable, "-S", HERE / "board.py", *args],
                              text=True, capture_output=True)

    def test_reference_and_real_probe(self):
        inputs = self.path / "input"
        subprocess.run([sys.executable, "-S", HERE / "refresh.py", "--extract-crop", inputs],
                       check=True, capture_output=True)
        result = self.command("--input", inputs / "crop.i8", "--logits", self.logits,
                              "--scores", self.scores)
        self.assertEqual(result.returncode, 0, result.stderr)
        record = json.loads(result.stdout)
        self.assertEqual(record["input_tensor"], 109)
        self.assertEqual(record["logits"]["observed_first_max"], 653)
        self.assertTrue(record["matches_reference"])

        # Recover all 1,001 real scores from the sparse proof literals.
        evidence = (HERE / "Proof.lean").read_text(encoding="utf-8")
        block = evidence.split("def probeCodes : Row := [")[1].split("]")[0]
        row = bytearray(1001)
        for index, value in re.findall(r"\((\d+), (\d+)\)", block):
            row[int(index)] = int(value)
        self.scores.write_bytes(row)
        result = self.command("--input", inputs / "crop.rgb", "--scores", self.scores)
        self.assertEqual(result.returncode, 1, result.stderr)
        record = json.loads(result.stdout)
        self.assertEqual(record["input_tensor"], 0)
        self.assertEqual(record["scores"]["changed"], 6)
        self.assertEqual(record["scores"]["observed_first_max"], 668)
        self.assertEqual(record["matching_controls"], ["probe"])

        row = bytearray(base64.b64decode(self.crop["scores_b64"]))
        row[0] = 1
        self.scores.write_bytes(row)
        result = self.command("--input", inputs / "crop.rgb", "--scores", self.scores)
        self.assertEqual(result.returncode, 1, result.stderr)
        record = json.loads(result.stdout)
        self.assertEqual(record["scores"]["observed_first_max"], 653)
        self.assertEqual(record["matching_controls"], [])

    def test_reject_bad_files(self):
        wrong = self.path / "bad"
        wrong.write_bytes(bytes(224 * 224 * 3))
        result = self.command("--input", wrong, "--scores", self.scores)
        self.assertEqual(result.returncode, 2)
        self.assertIn("input differs", result.stderr)
        with self.assertRaisesRegex(ValueError, "raw bytes"):
            board.tensor(self.scores, board.RGB)
        with self.assertRaisesRegex(ValueError, "exactly one"):
            board.body(self.report, self.crop, self.path)
        self.crop["logits_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "inconsistent logits"):
            board.compare(self.crop, "logits", self.logits.read_bytes())

    def test_localize_corruption(self):
        # Synthetic trace with the real tensor layout tests the hashing protocol.
        # Full graph runs independently check all real outputs against the reference.
        hashes = []
        aggregate = hashlib.sha256()
        for slot, (_, h, w, c) in enumerate(self.report["body"]["layout"], 110):
            payload = bytes(h*w*c) if slot != 173 else self.logits.read_bytes()
            (self.path / f"{slot}.bin").write_bytes(payload)
            hashes.append(board.digest(payload))
            aggregate.update(payload)
        self.crop["layer_sha256"] = hashes
        _, actual, result = board.body(self.report, self.crop, self.path)
        self.assertEqual(actual, aggregate.hexdigest())
        self.assertEqual(result["changed_layers"], 0)
        for slot in (119, 136):
            with (self.path / f"{slot}.bin").open("r+b") as stream:
                stream.write(b"\x01")
        _, _, result = board.body(self.report, self.crop, self.path)
        self.assertEqual(result["changed_layers"], 2)
        self.assertEqual(result["first_difference"]["operator"], 10)
        self.assertEqual(result["first_difference"]["tensor"], 119)
        self.assertEqual(result["first_difference"]["kind"], "ADD")


def compiled(directory):
    """Optional integration test on all 640 returned host tensors in an existing export."""
    report = json.loads(board.REPORT.read_text(encoding="utf-8"))
    if report != json.loads((directory / "results.json").read_text(encoding="utf-8")):
        raise ValueError("export from a different experiment")
    for mode in ("probe", "first", "single", "double", "portable"):
        for name, case in report["cases"].items():
            with tempfile.TemporaryDirectory() as tmp:
                folder = Path(tmp)
                module = directory / f"{mode}-taps" / "model.vmfb"
                feed = directory / f"{name}.npy"
                outputs = [f"--output=@{folder / f'{i}.npy'}" for i in range(110, 174)]
                subprocess.run(["iree-run-module", "--device=local-sync", f"--module={module}",
                                "--function=main", f"--input=@{feed}", *outputs], check=True)
                result = board.audit(report, feed, trace=folder,
                                     scores=directory / mode / f"{name}.scores")
                row = case[mode]
                changes = row.get("changed_per_layer", [0] * 64)
                body = result["body"]
                if (result["matches_reference"] != (not any(changes))
                        or body["changed_layers"] != sum(c != 0 for c in changes)
                        or result["logits"]["changed"] != row["changed_logits"]
                        or result["scores"]["changed"] != row["changed_scores"]):
                    raise ValueError(f"{name}/{mode} dump disagrees with the published experiment")
                if any(changes):
                    first = next(i for i, c in enumerate(changes, 110) if c)
                    if (body["first_difference"]["tensor"] != first
                            or mode not in result["matching_controls"]):
                        raise ValueError(f"{name}/{mode} control did not localize")
    print("Checked 640 compiled body tensors and 10 score rows.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--from-run", type=Path)
    args, rest = parser.parse_known_args()
    if args.from_run:
        compiled(args.from_run)
    unittest.main(argv=[sys.argv[0], *rest])
