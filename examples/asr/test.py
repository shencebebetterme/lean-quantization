"""Model-free regression and falsification checks for the ASR evidence path."""
import copy
from hashlib import sha256
from itertools import product
from pathlib import Path
import subprocess
import tempfile
import unittest

from evidence import (BUDGET, EOS, HASHES, ROOT, anonymize, distance, dump, load, read,
                      save, summarize)
from proof import prove


def exhaustive(a, b):
    if not a or not b:
        return len(a) + len(b)
    return min(1 + exhaustive(a[1:], b), 1 + exhaustive(a, b[1:]),
               (a[0] != b[0]) + exhaustive(a[1:], b[1:]))


def fixture():
    def stream(label, ids, words):
        return dict(words=words, tokens=ids,
                    hashes={k: sha256((k + label).encode()).hexdigest() for k in HASHES})
    u = stream("u", [12, 43, EOS], ["alpha", "beta"])
    v = stream("v", [12, 17, 43, EOS], ["alpha", "extra", "beta"])
    event = dict(step=1, common_steps=2, different_cells=1, scores=[[7, 6], [4, 6]])
    return dict(uid="1-2-3", reference=u["words"], samples=320, features="0"*64,
                observed=dict(recode=u, split=u, raw=v), versus_recode={"raw": event})


class TestEdits(unittest.TestCase):
    def test_exhaustive(self):
        terms = [x for n in range(4) for x in product(range(2), repeat=n)]
        for a, b in product(terms, repeat=2):
            self.assertEqual(distance(a, b), exhaustive(a, b))

    def test_aliases(self):
        r = anonymize(fixture())
        self.assertNotIn("alpha", repr(r))
        self.assertEqual(r["streams"][0]["tokens"], [1, 2, 0])
        self.assertEqual(r["streams"][1]["words"], [1, 3, 2])
        stats = summarize([r])
        self.assertEqual(stats["systems"]["recode"]["minimum_edits"], 0)
        self.assertEqual(stats["systems"]["raw"]["wer_percent"], 50)
        self.assertEqual(stats["identical_captures"]["recode=split"], 1)
        with self.assertRaises(ValueError):
            summarize([r, r])

    def test_invalid(self):
        row = anonymize(fixture())
        for mutate in (lambda t: t.update(tokens=[]),
                       lambda t: t.update(tokens=[0]),
                       lambda t: t.update(tokens=[1, 0, 2, 0]),
                       lambda t: t.update(tokens=[1]*BUDGET+[0]),
                       lambda t: t.update(tokens=[1, 2]),
                       lambda t: t.update(tokens=[1, 2, 0]),
                       lambda t: t.update(words=[-1]),
                       lambda t: t["hashes"].update(masked=""),
                       lambda t: t["versus_recode"].update(step=0),
                       lambda t: t["versus_recode"].update(different_cells=0),
                       lambda t: t["versus_recode"].update(scores=[[5, 6], [4, 6]])):
            changed = copy.deepcopy(row)
            mutate(changed["streams"][1])
            with self.assertRaises(ValueError):
                summarize([changed])

    def test_kernel(self):
        with tempfile.TemporaryDirectory() as temp:
            d = Path(temp)
            a = fixture()
            b = fixture()
            b.update(uid="2-3-4", reference=[])
            c = fixture()
            c.update(uid="2-3-5", reference=["alpha", "beta", "gamma"])
            for t in c["observed"].values():
                t["words"] = []
            save(d, [a, b, c], {})
            verify = prove(d, d / "proof", False)
            self.assertTrue(verify["root"].endswith(".checked"))
            # Changing a claimed edit count without changing the rows fails inside Lean.
            module = d / "proof/WhisperCapture.lean"
            source = module.read_text()
            original = "Verified run0 128 3 5 9 5"
            self.assertIn(original, source)
            module.write_text(source.replace(original, "Verified run0 128 3 5 9 4"))
            proc = subprocess.run(["lake", "env", "lean", module], cwd=ROOT,
                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("decide", proc.stdout)
            info = read(d / "result.json")
            info["summary"]["reference_words"] += 1
            dump(d / "result.json", info)
            with self.assertRaises(ValueError):
                load(d)
            (d / "utterances.jsonl").write_text("")
            with self.assertRaises(ValueError):
                load(d)


if __name__ == "__main__":
    unittest.main()
