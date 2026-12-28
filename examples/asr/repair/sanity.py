"""No model or external Python dependencies. Exercise both policy and kernel failure paths."""
from plan import HERE, choose_anchors, read
from cert import ROOT, check_graphs, validate
from policy import PLAN, blocked, find_first, order, payload, valid
from collections import Counter
from copy import deepcopy
from pathlib import Path
import subprocess
import tempfile
import unittest


class TestPlan(unittest.TestCase):
    def test_disjoint(self):
        anchors, prior = choose_anchors()
        ids = PLAN["held_out"]
        self.assertEqual(anchors, PLAN["anchors"])
        self.assertFalse(set(ids) & set(prior))
        self.assertEqual(len(set(ids)), 160)
        self.assertEqual(Counter(x.split("-")[0] for x in ids),
                         Counter({x.split("-")[0]: 4 for x in prior}))

    def test_policy(self):
        pairs = order()
        self.assertEqual(len(set(pairs)), 2016)
        self.assertEqual(pairs, sorted(pairs, key=lambda p: (payload(p), p)))
        self.assertTrue(all(valid(p) for p in pairs))
        for bad in ((True,), (1, 1), (2, 1), (-1,), (64,)):
            self.assertFalse(valid(bad))
        self.assertEqual(blocked([0, 1, 2], [[0, 1], [1, 2]]), [0, 2])
        self.assertEqual(blocked([0, 1, 2], [[0, 1], [1, 2], [0, 2]]), [0, 1, 2])
        self.assertIsNone(blocked([0, 1], [[0, 1, 2]]))
        self.assertEqual(find_first(lambda p: [3] if p in ((0,), (2,)) else []), ([2], [3]))
        self.assertEqual(find_first(lambda p: [3] if p == pairs[1] else []), (list(pairs[1]), [3]))
        with self.assertRaises(ValueError):
            find_first(lambda p: [])

    def test_capture(self):
        root = HERE / "decision"
        r = read(root / "search.json")
        graphs = read(root / "graphs.json")
        validate(r)
        check_graphs(r["summary"], graphs)
        for edit in (lambda d: d["trials"].pop(1),
                     lambda d: d["trials"].append(d["trials"][0]),
                     lambda d: d["trials"][0]["traces"][0]["words"].clear(),
                     lambda d: d["trials"][-1]["traces"][-1].update(tokens=[0, 0]),
                     lambda d: d["trials"][-1].update(restored=[]),
                     lambda d: d["summary"].update(payload=0),
                     lambda d: d["summary"]["onednn"].update(calls=0)):
            changed = deepcopy(r)
            edit(changed)
            with self.assertRaises(ValueError):
                validate(changed)
        next(g["proof"] for g in graphs["parts"].values() if "proof" in g)["weights"] += 1
        with self.assertRaises(ValueError):
            check_graphs(r["summary"], graphs)

    def test_held_out(self):
        from transfer import check_data, label, report

        for triple, key in [((1, 1, 1), "kept"), ((1, 2, 1), "restored"),
                            ((1, 1, 2), "lost"), ((1, 2, 2), "stuck"), ((1, 2, 3), "redirected")]:
            self.assertEqual(label(*triple), key)
        table = HERE / "holdout"
        rows, counts = check_data(table)
        metrics = report(rows)
        for field, name in (("words", "texts"), ("tokens", "token_sequences")):
            ledger = metrics[field]
            remaining = ledger["stuck"] + ledger["redirected"]
            self.assertEqual(sum(ledger.values()), len(rows))
            for key, part in (("dnnl", "restored"), ("repair", "lost")):
                self.assertEqual(counts["systems"][key]["versus_recode"][name], ledger[part] + remaining)
        with tempfile.TemporaryDirectory() as tmp:
            from plan import dump

            altered = read(table / "result.json")
            altered["metadata"]["onednn"]["calls"] -= 1
            dump(Path(tmp) / "result.json", altered)
            (Path(tmp) / "utterances.jsonl").write_bytes((table / "utterances.jsonl").read_bytes())
            with self.assertRaisesRegex(ValueError, "inventory"):
                check_data(Path(tmp))

    def test_cheaper_pair(self):
        # The selected [0,2] costs 5. The cheaper [0,1] costs 4 and must be accounted for.
        fixture = """
namespace WhisperRepair.Test
def rows : List Trial := [
  ⟨[0,2], [[7]]⟩, ⟨[], [[4]]⟩, ⟨[0], [[]]⟩, ⟨[1], [[6]]⟩, ⟨[2], [[7,8]]⟩]
def make (extra : List Trial) : Sheet :=
  ⟨[⟨1,1,1⟩,⟨1,1,1⟩,⟨2,1,1⟩], [[7]], extra ++ rows, [0,2]⟩
def good := make [⟨[0,1], [[6]]⟩]
example : Optimal good := sound (by decide +kernel)
example : (make []).check = false := by decide +kernel
example : (make [⟨[0,1], [[7]]⟩]).check = false := by decide +kernel
example : (make [⟨[0,1], [[6]]⟩, ⟨[0,1], [[7]]⟩]).check = false := by decide +kernel
example : ({good with chosen := [2,0]}).check = false := by decide +kernel
example : ({good with trials := good.trials.drop 1}).check = false := by decide +kernel
example : ({good with target := [[6]]}).check = false := by decide +kernel
end WhisperRepair.Test
"""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "Sanity.lean"
            path.write_text((HERE / "Optimal.lean").read_text() + fixture)
            subprocess.run(["lake", "env", "lean", "-DwarningAsError=true", path],
                           cwd=ROOT, check=True)


if __name__ == "__main__":
    unittest.main()
