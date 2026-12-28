"""Offline proof and corruption tests, with no inference or Python packages required."""
import io
import json
import os
from pathlib import Path
import re
import struct
import subprocess
import tempfile
import unittest

import binding
import policy
import prove

HERE = Path(__file__).resolve().parent
EVIDENCE = HERE/"evidence"


class Tests(unittest.TestCase):
    def test_optimizer_policies(self):
        src = EVIDENCE / "passes-1.24.4"
        data, scored = policy.load(src)
        self.assertEqual(len(scored), 6)
        tags = ("on", "norm", "scale", "norm-scale", "div", "norm-div", "scale-div", "norm-scale-div")
        self.assertEqual([data["transitions"]["stock-"+tag]["overall"]["changed"] for tag in tags],
                         [1860, 1746, 1628, 1161, 1725, 1725, 0, 0])
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for item in src.glob("*.bin"):
                (folder / item.name).symlink_to(item)
            (folder / "proofs.json").symlink_to(src / "proofs.json")
            data["runs"]["stock-div"]["disabled"] = ["MatMulScaleFusion"]
            (folder / "policies.json").write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "compiler matrix mismatch"):
                policy.load(folder)

    def test_example(self):
        raw = (HERE/"Example.lean").read_text(encoding="utf-8")
        records = [bytes.fromhex(h)[::-1] for h in re.findall(r"0x([0-9a-f]{88})", raw)]
        self.assertEqual(records, prove.read(EVIDENCE/"q3.bin", 3102, 3104))
        self.assertEqual(prove.summary(records, 3102), (2, 1, 1, [3102, 3103], [3102], [3103], []))
        self.assertGreater(min(prove.bound(r)[0] for r in records), 3*prove.UNIT//8)

    def test_edges(self):
        # −0, +0 and the most negative subnormal on three real choices.
        single = struct.pack("<5I", 0x80000000, 0, 0x80000001, 0xff7fffff, 0xff7fffff)
        row = bytes([2, 0, 0, 0])+single*2
        self.assertEqual(prove.bound(row)[0], 0)
        # One step above a lower-index neighbor is insufficient for radius one.
        self.assertEqual(prove.units(struct.unpack("<f", bytes([1, 0, 0, 0]))[0]), 1)
        self.assertEqual(prove.units(-0.0), 0)
        for pos, value in [(0, 5), (1, 3), (2, 1), (3, 1), (7, 0xff), (23, 0)]:
            corrupt = bytearray(row)
            corrupt[pos] = value
            if pos == 7:
                corrupt[6] = 0x80  # Negative infinity.
            with self.assertRaises(ValueError):
                prove.bound(corrupt)

    def test_published_counts(self):
        expected = {
            "qwen": (3548, 1200, 870, 2631, 904, 574, 1153),
            "q3": (3548, 1264, 1262, 1607, 493, 491, 623),
            "he": (3548, 1586, 1543, 1042, 339, 296, 407),
            "ibm": (3548, 2022, 2022, 0, 0, 0, 0),
        }
        for key, counts in expected.items():
            path = EVIDENCE/(key+".bin")
            rows = prove.read(path)
            self.assertEqual(prove.counts(prove.summary(rows)), counts)
            result = prove.emit(rows)[1]
            if key == "he":
                self.assertEqual(result["radius_units"], "0")
                self.assertEqual(result["first_limit"]["sample_id"], 246)
            elif key == "ibm":
                self.assertEqual(result["first_limit"]["sample_id"], 1487)
                self.assertEqual(result["radius"], 0.00020647048950195312)
                self.assertTrue(all(row[4:24] == row[24:] for row in rows))
            else:
                self.assertGreater(result["radius"], 0.0002 if key == "q3" else 0.00002)

    def test_statement_binding(self):
        # A 4+3 split exercises both leaf checks and the merge theorem.
        start = 3100
        rows = prove.read(EVIDENCE/"q3.bin", start, start+7)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            result = prove.replay(rows, start, path, block=4)
            self.assertTrue(result["proof"]["exported_bytes_and_positions"])
            run = subprocess.run(["lake", "env", "leanexport", "ArcPacked", "--", "ArcTrial.result"],
                                 cwd=prove.ROOT, env=dict(os.environ, LEAN_PATH=str(path)),
                                 check=True, capture_output=True)
        s = prove.summary(rows, start)
        data = b"".join(rows)
        params = [data, int(result["radius_units"]), start, prove.counts(s), s]
        bad_sets = (*s[:3], s[3][::-1], *s[4:])
        for index, bad in enumerate([data[:-1]+bytes([data[-1]^1]), params[1]+1, start+1,
                                     (0,)*7, bad_sets]):
            malformed = list(params)
            malformed[index] = bad
            with self.assertRaises(ValueError):
                binding.confirm(io.BytesIO(run.stdout), *malformed)


if __name__ == "__main__":
    unittest.main()
