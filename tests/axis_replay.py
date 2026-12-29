"""Offline checks for QDQ transpose, including wrong proof pairings and malformed records."""

import copy
import hashlib
from itertools import permutations, product
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from axis_record import RUNNERS, RUNS, SIDES, graph, validate
from qdq_axis import verdict

SAMPLES = ROOT / "examples/axis"
RECORDS = [SAMPLES / f"{name}.json" for name in ("nchw", "nhwc", "omitted")]


def invoke(path, *flags, status=0):
    result = subprocess.run([sys.executable, "-S", "scripts/qdq_axis.py", path, *flags],
                            cwd=ROOT, capture_output=True, text=True, timeout=150)
    if result.returncode != status:
        raise AssertionError((result.returncode, result.stdout, result.stderr))
    if status == 2:
        return json.loads(result.stderr)["error"]
    reply = json.loads(result.stdout)
    if reply["kernel_replay"] is not True or reply["accepted"] != (status == 0):
        raise AssertionError(reply)
    return reply


class Axis(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.out = Path(folder.name)
        self.path = self.out / "moved.json"
        self.good = json.loads(RECORDS[0].read_bytes())

    def test_records(self):
        proofs = {}
        for path in RECORDS:
            status = int(path == RECORDS[2])
            proof = self.out / f"{path.stem}.lean"
            proofs[path] = proof
            report = invoke(path, "--write", proof, status=status)
            self.assertEqual(invoke(path, "--verify", proof, status=status), report)
            self.assertEqual(report["runtime_mismatches"], 0)
            self.assertEqual(report["positions"], 24 if path == RECORDS[1] else 18)
            self.assertIn(hashlib.sha256(path.read_bytes()).hexdigest(), proof.read_text())
            self.assertIn("theorem counts", proof.read_text())
            if status:
                self.assertIn("theorem rejected", proof.read_text())
                self.assertIn("theorem separation", proof.read_text())
                self.assertEqual(invoke(path, status=1), report)
                self.assertEqual(report["error"], "axis_mismatch")
                self.assertEqual(report["misrouted"], 12)
                self.assertEqual(report["calibration_q_differences"], 12)
                self.assertEqual(report["calibration_dq_differences"], 0)
                self.assertEqual(report["probe_dq_differences"], 7)
                self.assertEqual(report["first_dq_difference"], dict(
                    run="probe", index=1, input_index=6, input=2, source_channel=1,
                    target_channel=0, source=0, target=2))
            else:
                self.assertIn("Trace.sound checked", proof.read_text())
                self.assertEqual(report["misrouted"], 0)
                self.assertEqual(report["target_axis"], report["expected_axis"])
            self.path.write_bytes(path.read_bytes())
            self.assertEqual(invoke(self.path, "--verify", proof, status=status), report)
            self.path.write_bytes(path.read_bytes() + b"\n")
            other = self.out / f"{path.stem}-lf.lean"
            self.assertIn("certificate mismatch", invoke(self.path, "--verify", proof, status=2))
            self.assertEqual(invoke(self.path, "--write", other, status=status), report)
            self.assertNotEqual(proof.read_bytes(), other.read_bytes())
            self.assertIn("certificate mismatch", invoke(path, "--verify", other, status=2))
        for x, y in permutations(RECORDS, 2):
            self.assertIn("certificate mismatch", invoke(x, "--verify", proofs[y], status=2))

    def test_controlled_omission(self):
        fault = json.loads(RECORDS[2].read_bytes())
        plan = copy.deepcopy(self.good["plan"])
        plan["target"]["axis"] = None
        self.assertEqual(fault["plan"], plan)
        self.assertEqual(fault["versions"], self.good["versions"])
        self.assertEqual(fault["graphs"]["source"], self.good["graphs"]["source"])
        self.assertEqual(fault["graphs"]["target"],
                         self.good["graphs"]["target"].replace("<axis = -1>", ""))
        for name in RUNS:
            self.assertEqual(fault[name]["input"], self.good[name]["input"])
            self.assertEqual(fault[name]["source"], self.good[name]["source"])
            for mode in RUNNERS:
                before = self.good[name]["target"][mode]
                after = fault[name]["target"][mode]
                for field, count in (("q", 12), ("dq", 0 if name == "calibration" else 7)):
                    pairs = zip(before[field], after[field], strict=True)
                    self.assertEqual(sum(a != b for a, b in pairs), count)

    def test_inert_source(self):
        file = self.out / "Proof.lean"
        marker = self.out / "executed"
        self.assertIn("certificate mismatch", invoke(RECORDS[0], "--verify", file, status=2))
        self.assertFalse(file.exists())
        invoke(RECORDS[0], "--write", file)
        raw = file.read_bytes()
        for changed in (raw[:-1], raw + f'#eval IO.FS.writeFile "{marker}" "executed"\n'.encode()):
            file.write_bytes(changed)
            self.assertIn("certificate mismatch", invoke(RECORDS[0], "--verify", file, status=2))
            self.assertEqual(file.read_bytes(), changed)
            self.assertFalse(marker.exists())
        # Editing only a digest cannot substitute the old sample for the new one.
        self.good["probe"]["input"][0] += 1
        self.path.write_text(json.dumps(self.good))

        def digest(path):
            return hashlib.sha256(path.read_bytes()).hexdigest().encode()

        file.write_bytes(raw.replace(digest(RECORDS[0]), digest(self.path)))
        self.assertIn("certificate mismatch", invoke(self.path, "--verify", file, status=2))

    def test_each_observation(self):
        for run, side, mode, field in product(RUNS, SIDES, RUNNERS, ("q", "dq")):
            data = copy.deepcopy(self.good)
            data[run][side][mode][field][-1] += 1
            validate(data)
            report = verdict(data)
            self.assertEqual(report["error"], "runtime_mismatch")
            self.assertEqual(report["runtime_mismatches"], 1)
            first = report["first_runtime_mismatch"]
            self.assertEqual([first[k] for k in ("run", "side", "mode", "index")], [run, side, mode, 17])
        self.path.write_text(json.dumps(data))
        proof = self.out / "Runtime.lean"
        failure = invoke(self.path, "--write", proof, status=1)
        self.assertEqual(failure["error"], "runtime_mismatch")
        self.assertIn("theorem discrepancy", proof.read_text())
        self.assertEqual(invoke(self.path, "--verify", proof, status=1), failure)

    def test_equal_size_dimensions(self):
        # Keep the output shape, the QDQ axis rule and the two reference
        # outputs unchanged. The new address map now reads different inputs.
        plan = self.good["plan"]
        plan["perm"] = [0, 1, 3, 2]
        plan["source"]["axis"] = 2
        self.good["graphs"] = {side: graph(plan, side) for side in SIDES}
        self.path.write_text(json.dumps(self.good))
        report = invoke(self.path, status=1)
        self.assertEqual(report["misrouted"], 0)
        self.assertEqual(report["probe_q_differences"], 0)
        self.assertEqual(report["error"], "runtime_mismatch")
        self.assertEqual(report["first_runtime_mismatch"]["index"], 1)

    def test_strict_input(self):
        plan = self.good["plan"]
        source = plan["source"]
        malformed = [
            dict(extra=0), dict(format="qdq"), dict(versions={"onnx": "1"}),
            dict(graphs=dict(self.good["graphs"], source=self.good["graphs"]["target"])),
            dict(probe=dict(self.good["probe"], input=[1] * 17)),
            dict(calibration=dict(self.good["calibration"], input=[32768] * 18)),
        ]
        plans = [
            dict(shape=[]), dict(shape=[2] * 7), dict(shape=[1, 3, 3, 0]), dict(shape=[1, 3, 3, 8]),
            dict(perm=[0, 2, 2, 1]), dict(perm=[0, 2, 3, -1]), dict(perm=[True, 2, 3, 1]),
            dict(source=dict(source, axis=-5)), dict(source=dict(source, axis=4)),
            dict(source=dict(source, steps=[1, 3, 4])), dict(source=dict(source, steps=[0, 2, 4])),
            dict(source=dict(source, zeros=[-129, 0, 0])), dict(source=dict(source, zeros=[])),
        ]
        malformed.extend(dict(plan=dict(plan, **p)) for p in plans)
        for patch in malformed:
            self.path.write_text(json.dumps(dict(self.good, **patch)))
            invoke(self.path, status=2)
        for payload in (b'{"plan":0,"plan":1}', b'{"x":NaN}', b"1.0", b"\xff", b" " * 65537):
            self.path.write_bytes(payload)
            invoke(self.path, status=2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
