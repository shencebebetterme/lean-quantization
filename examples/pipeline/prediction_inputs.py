"""Build proof inputs binding two checked Arrow views to all model decisions."""
from operator import index


def decisions_source(reference, direct):
    """Only validated digits become literals. Recompute decisions in 16-row blocks."""
    if len(reference) != 1797 or len(direct) != 1797:
        raise ValueError("expected 1,797 rows in each prediction column")
    rows = [(index(a), index(b)) for a, b in zip(reference, direct, strict=True)]
    if not all(0 <= a < 10 and 0 <= b < 10 for a, b in rows):
        raise ValueError("prediction is not a digit")
    lines = [
        "import Cohort", "", "-- UCI Optdigits predictions. See ../NOTICE.txt.",
        "open Quantization ArgMax", "namespace DigitAudit.Output", "",
        "set_option maxRecDepth 8192", "set_option maxHeartbeats 8000000", "",
        "def predict (r : Sample 9) : Nat × Nat :=",
        "  let d := audit (half 0 0) r.1.get", "  (d.reference.val, d.direct.val)", "",
    ]
    names = []
    for i in range(0, len(rows), 16):
        name = f"result{i}"
        names.append(name)
        lines += [f"def {name} : List (Nat × Nat) := {rows[i:i+16]}",
                  f"theorem {name}_ok : Optdigits.block{i}.map predict = {name} := by decide +kernel", ""]
    lines += ["def outputs : List (Nat × Nat) :=", "  " + " ++\n  ".join(names), "",
              "theorem predictions : Optdigits.cohort.map predict = outputs := by",
              "  simp only [Optdigits.cohort, outputs, List.map_append,",
              "    " + ",\n    ".join(name+"_ok" for name in names) + "]",
              "", "end DigitAudit.Output", ""]
    return "\n".join(lines)


def arrow_source(folder):
    """Import the two just-replayed proofs together, changing only their namespaces."""
    lines = ["import Arrow", ""]
    for key in ("direct", "corrected"):
        code = (folder / (key+"-proof") / "Proof.lean").read_text(encoding="utf-8")
        if (not code.startswith("import Arrow\n") or code.count("ArrowCase") != 2 or
                "namespace ArrowCase\n" not in code or not code.endswith("end ArrowCase\n")):
            raise ValueError("unexpected generated Arrow module")
        lines.append(code.removeprefix("import Arrow\n").replace("ArrowCase", "DigitAudit."+key.title()))
    return "\n".join(lines)
