"""Offline panel and raw device I/O checks. No photos or ML packages are needed."""

from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import sparse_core
from device import EVIDENCE, PIXELS, Record, compare, inputs, load, records, references
from protocol import WIDTH


class Device(unittest.TestCase):
    def test_complete_selection_and_directions(self):
        panel = records("all", None)
        self.assertEqual(len(panel), 171)
        self.assertEqual(len({case.digest for case in panel}), 128)
        control = [panel[0], panel[74], panel[129]]
        self.assertEqual([(x.split, x.index) for x in control],
                         [("matched", 0), ("threshold", 1), ("top", 1)])
        self.assertEqual((panel[1].index, panel[75].index, panel[130].index), (2676, 1676, 696))
        self.assertEqual(panel[1].digest, panel[75].digest)
        target = references(panel, "default")
        output = references(panel, "single")
        report = compare(panel, target, BytesIO(b"".join(output)))
        self.assertEqual(report["codes"], 171 * WIDTH)
        self.assertEqual([report["top1"][k] for k in ("changed_set", "changed_untied",
                                                       "lost", "gained")], [168, 80, 45, 32])
        self.assertEqual(report["errors"]["changed"], 1682)
        self.assertEqual(report["first_winner_change"]["winner"], [677, 152])
        self.assertEqual(report["first_winner_change"]["row"], 2676)
        repaired = references(panel, "integer")
        exact = compare(panel, target, BytesIO(b"".join(repaired)))
        self.assertEqual(exact["errors"]["changed"], 0)
        self.assertIsNone(exact["first_difference"])

    def test_guest_outputs_against_score_rows(self):
        panel = records("all", None)
        baseline = references(panel, "default")
        guest = load(EVIDENCE / "aarch64.json")
        self.assertEqual(guest["count"], len(panel))
        self.assertEqual(guest["input_bytes"], len(panel) * PIXELS)
        self.assertEqual(guest["stem_codes_per_module"], len(panel) * 112 * 112 * 32)
        self.assertEqual(set(guest["modules"]), {"mixed", "single", "signed", "integer", "sparse"})
        for name, module in guest["modules"].items():
            if name == "sparse":
                self.assertEqual(module["tosa_sha256"], sparse_core.TOSA)
                self.assertEqual(module["executable_sha256"], sparse_core.GUEST)
                self.assertEqual(module["stem_sha256"], guest["modules"]["mixed"]["stem_sha256"])
                self.assertEqual(module["stem_changes"], 0)
            expected = baseline if name == "sparse" else references(panel, name)
            actual = compare(panel, baseline, BytesIO(b"".join(expected)))
            self.assertEqual(module["against_default"], actual)
            self.assertEqual(sum(row["runs"] for row in module["site_counts"]), len(panel))
            self.assertTrue(all(row["smlal"] + row["smlal2"] for row in module["site_counts"]))

    def test_bad_selection(self):
        for split, limit in (("other", None), ("top", False), ("all", 0), ("matched", -1)):
            with self.assertRaises(ValueError):
                records(split, limit)

    def test_truncated_swapped_and_extra_inputs(self):
        a, b = bytes(PIXELS), bytes([4]) * PIXELS
        panel = [Record("matched", i, sha256(data).hexdigest()) for i, data in enumerate((a, b))]
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            file = folder / "rgb.u8"
            file.write_bytes(a + b)
            self.assertEqual(list(inputs(folder, panel)), [a, b])
            for broken in (a + b[:-1], b + a, a + b + b"1"):
                file.write_bytes(broken)
                with self.assertRaises(ValueError):
                    list(inputs(folder, panel))

    def test_unchanged_winner_can_hide_a_bad_score(self):
        item = Record("matched", 0, "")
        score = bytes([0, 210, 20]) + bytes(WIDTH - 3)
        altered = bytes([0, 210, 19]) + bytes(WIDTH - 3)
        report = compare([item], [score], BytesIO(altered))
        self.assertEqual(report["errors"]["changed"], 1)
        self.assertEqual(report["first_difference"]["first_mismatch"], {"index": 2, "bytes": [20, 19]})
        self.assertIsNone(report["first_winner_change"])
        for broken in (score[:-1], score + b"!"):
            with self.assertRaises(ValueError):
                compare([item], [score], BytesIO(broken))


if __name__ == "__main__":
    unittest.main()
