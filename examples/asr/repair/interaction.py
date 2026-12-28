"""Additional descriptive findings on the six anchors, with no effect on patch selection."""
from plan import ASR, HERE, read, require
from cert import nums, source
from evidence import WORK
from kernel import check
from locked import LOCK, frozen
from pathlib import Path
import argparse

MODULE = "WhisperInteraction"
THEOREM = "WhisperRepair.Interaction.checked"


def build():
    frozen()
    record = read(HERE / "decision/search.json")
    trials = record["trials"]
    require(record["summary"]["ids"] == [2, 3] and record["summary"]["target"] == [4] and
            trials[4]["ids"] == [3] and trials[4]["restored"] == [0, 2, 5], "wrong observations")
    # Reuse the same theorem on a separate diagnostic question. No change to the frozen target.
    extra, token_exact = source(dict(record, summary=dict(ids=[3], target=[0, 2, 5])))
    require(token_exact, "missing full token equality on the three single-projection recoveries")
    body = [extra.replace("WhisperRepair.Case", "WhisperRepair.Singleton"),
            (ASR / "Edit.lean").read_text().removeprefix("import Std"),
            "namespace WhisperRepair.Interaction", "set_option maxRecDepth 16384",
            "set_option maxHeartbeats 20000000",
            "structure Trace where\n  words : List Nat\n  tokens : List Nat\n  deriving DecidableEq"]
    seen = {}

    def trace(t):
        value = tuple(t["words"]), tuple(t["tokens"])
        if value not in seen:
            name = f"t{len(seen)}"
            body.append(f"def {name} : Trace := ⟨{nums(value[0])},{nums(value[1])}⟩")
            seen[value] = name
        return seen[value]

    def batch(name, traces):
        terms = ",".join(trace(t) for t in traces)
        body.append(f"def {name} : List Trace := [{terms}]")

    batch("target", record["inputs"])
    batch("direct", trials[0]["traces"])
    batch("both", trials[-1]["traces"])
    for i, t in enumerate(trials[1:-1]):
        require(t["ids"] == [i], "missing singleton")
        batch(f"s{i}", t["traces"])
    body.append("def singles := [" + ",".join(f"s{i}" for i in range(64)) + "]")
    body.append("""
def hits (run : List Trace) :=
  (run.zip target).countP fun (x,y) => decide (x.words = y.words)
def leaders := (List.range singles.length).filter fun i => hits (singles[i]?.getD []) == 3
def original := target[4].tokens
def changed := both[4].tokens

theorem extraToken : ASR.Optimal original changed 1 := by
  have h := ASR.errors_ok original changed
  rwa [show ASR.errors original changed = 1 by decide +kernel] at h

theorem regression : ASR.Optimal target[3].words both[3].words 2 := by
  have h := ASR.errors_ok target[3].words both[3].words
  rwa [show ASR.errors target[3].words both[3].words = 2 by decide +kernel] at h

theorem checked : (type_of% WhisperRepair.Singleton.checked) ∧
    ASR.Optimal original changed 1 ∧ ASR.Optimal target[3].words both[3].words 2 ∧
    singles.length = 64 ∧ target.length = 6 ∧ direct.length = 6 ∧ both.length = 6 ∧
    singles.all (fun run => decide (run.length = 6 ∧ hits run ≤ 3 ∧ run[4]? = direct[4]?)) = true ∧
    leaders = [3] ∧ hits direct = 0 ∧ hits both = 4 ∧
    s2[3] = target[3] ∧ both[3].words ≠ target[3].words ∧
    direct[4].words ≠ target[4].words ∧ both[4].words = target[4].words ∧
    original.length = 17 ∧ changed.length = 18 ∧
    ASR.divergence original changed = some 3 ∧
    changed.take 3 ++ changed.drop 4 = original ∧
    (Singleton.words.prices.sum = 24823296) :=
  ⟨WhisperRepair.Singleton.checked, extraToken, regression, by decide +kernel⟩

#print axioms checked
end WhisperRepair.Interaction
""")
    return "\n".join(body)


def prove(out, nanoda):
    receipt = dict(search_sha256=LOCK["decision/search.json"])
    result = check(MODULE, THEOREM, build(), out, receipt, HERE / "interaction.json", nanoda)
    print(THEOREM, "projection 3 recovers three full token sequences")
    print("no single changes anchor 4 tokens, the pair restores words with one extra token")
    if nanoda:
        print("Nanoda", result["independent"]["declarations"], "declarations")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=WORK / "interaction-replay")
    p.add_argument("--nanoda", action="store_true")
    a = p.parse_args()
    prove(a.out.resolve(), a.nanoda)
