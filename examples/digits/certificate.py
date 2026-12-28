"""Generate small kernel-reducible blocks of labeled scores and combine their proofs."""
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
KEYS = ("rows", "reference_correct", "direct_correct", "changes",
        "improvements", "regressions", "wrong_switches", "robust")


def counts(labels, a, b, robust):
    changed, r, d = a != b, a == labels, b == labels
    values = [len(a), r.sum(), d.sum(), changed.sum(), (~r & d).sum(), (r & ~d).sum(),
              (changed & ~r & ~d).sum(), robust.sum()]
    return dict(zip(KEYS, map(int, values), strict=True))


def literal(labels, a, b, robust):
    return "⟨" + ", ".join(map(str, counts(labels, a, b, robust).values())) + "⟩"


def certificate(folder, codes, labels, a, b, robust, block_size=16, *, independent=False):
    """Witnesses are int8 score rows after the first Q, paired with digit labels."""
    lines = [
        "import Quantization", "", "open Quantization ArgMax", "namespace Optdigits", "",
        "-- See NOTICE.txt for dataset attribution. Rows are (ten input codes, label).",
        "-- Scope begins at these codes. Each block is checked by the Lean kernel.",
        "set_option maxRecDepth 4096", "set_option maxHeartbeats 2000000", "",
    ]
    blocks, lemmas = [], []
    for start in range(0, len(codes), block_size):
        key = f"block{start}"
        blocks.append(key)
        lemmas.append(key + "_checked")
        block = slice(start, start + block_size)
        rows = [f"  (#v{row.tolist()}, {int(label)})"
                for row, label in zip(codes[block], labels[block], strict=True)]
        totals = literal(labels[block], a[block], b[block], robust[block])
        lines += [f"def {key} : List (Sample 9) := [", ",\n".join(rows) + "]",
                  f"theorem {key}_checked : tally (half 0 0) {key} =",
                  f"    {totals} := by decide +kernel", ""]
    lines += ["def cohort : List (Sample 9) :=", "  " + " ++\n  ".join(blocks), "",
              "theorem checked : tally (half 0 0) cohort =",
              f"    {literal(labels, a, b, robust)} := by"]
    rules = ["cohort"] + (["tally_append"] if len(blocks) > 1 else []) + lemmas
    lines.append("  simp only [" + ",\n    ".join(rules) + "]")
    if len(blocks) > 1:
        lines.append("  decide +kernel")
    lines += ["", "#print axioms checked", "end Optdigits", ""]
    path = folder / "Cohort.lean"
    path.write_text("\n".join(lines), encoding="utf-8")
    if independent:
        from replay_cohort import replay_cohort
        replay_cohort(path)
    else:
        subprocess.run(["lake", "env", "lean", "-DwarningAsError=true", path.resolve()],
                       cwd=ROOT, check=True, timeout=900)
