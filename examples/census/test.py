"""No Python packages or weights required. Check published bindings and replay the blind spot."""
from hashlib import sha256
import json
from pathlib import Path
import struct
import tempfile
import unittest

import proof

HERE = Path(__file__).resolve().parent
DATA = HERE/"evidence"


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


class Evidence(unittest.TestCase):
    def test_model_bindings(self):
        chains = load(HERE.parent/"deploy/evidence/chains.json")
        reports = load(DATA/"observations.json")
        self.assertEqual(len(reports), 11)
        total = [0]*5
        for key, report in reports.items():
            if key == "fixture":
                continue
            model, mode = key.split(".")
            by_model = {"qwen":"qwen25","q3":"qwen3","ibm":"granite","he":"helium"}
            record = chains[by_model[model]][mode if mode != "stock" else "recode"]
            side = "source" if mode == "stock" else "candidate"
            self.assertEqual(report["sources"], record[side])
            self.assertEqual(report["projections"], record["checked"])
            self.assertEqual(report["weights"], record["proof"]["weights"])
            if mode == "stock":
                for i,k in enumerate(["projections","weights","columns","values","physical_unsafe"]):
                    total[i] += report[k]
            else:
                self.assertEqual(report["physical_unsafe"], 0)
            for name, arm in report["runs"].items():
                expected = "wide" if name.startswith("host") else "paired"
                self.assertEqual(arm["sha256"], report["predicted"][expected])
                self.assertIn(expected, arm["matches"])
            if mode != "auto":
                self.assertEqual(report["runs"]["dnnl"]["oneDNN"]["calls"], report["projections"])
        self.assertEqual(total, [813, 5280563200, 2283392, 16894976, 3524])

    def test_retained_words(self):
        records = load(DATA/"proofs.json")
        reports = load(DATA/"observations.json")
        for key, info in records.items():
            data = (DATA/(key+".bin")).read_bytes()
            self.assertEqual(sha256(data).hexdigest(), info["exported_records_sha256"])
            self.assertEqual(sha256(data).hexdigest(), reports[key]["observed"])
            rows = proof.parse(data)
            self.assertEqual(sha256(proof.source(rows).encode()).hexdigest(), info["lean_sha256"])
            self.assertEqual(proof.totals(rows), tuple(info[k] for k in
                             ["columns","clips","nonzero","peak","max_per_column"]))
            self.assertEqual(info["clips"], reports[key]["physical_unsafe"])

    def test_blind_spot(self):
        data = (DATA/"fixture.bin").read_bytes()
        self.assertEqual(struct.unpack_from("<4i", data, 11), (32895, 0, 32768, 127))
        self.assertEqual(proof.parse(data)[0][1:], (255,0))
        for offset in [8, 9, 11, 15, 19, 23]:
            bad = bytearray(data)
            bad[offset] ^= 1
            with self.assertRaises((ValueError, struct.error)):
                proof.parse(bad)
        with tempfile.TemporaryDirectory() as directory:
            result = proof.check(data, Path(directory))
        self.assertEqual(result, load(DATA/"proofs.json")["fixture"])


if __name__ == "__main__":
    unittest.main()
