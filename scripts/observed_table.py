"""Fit one measured signed-byte table and generate a Lean certificate."""

import json
import subprocess
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOMAIN = range(-128, 128)


def ideal_outputs(ratio, iz, oz):
    """Round once after exact multiplication by the ratio of the stored scales."""
    return [max(-128, min(127, round((x - iz) * ratio) + oz)) for x in DOMAIN]


def conflict_inputs(table, iz, oz):
    """Pick the rows giving the strongest lower and upper bounds on m/2^s.

    For interior output y, y-oz-1/2 <= (x-iz)*m/2^s < y-oz+1/2.
    Clipping removes one side at the endpoints. Division by a negative
    centered input swaps the sides. Prefer strict bounds on equal endpoints.
    The kernel independently checks the selected rows over all legal shifts.
    """
    lo, hi = [], []
    for x, y in zip(DOMAIN, table, strict=True):
        v = x - iz
        if not v:
            if y != oz:
                return [x]
            continue
        if y != -128:
            (lo if v > 0 else hi).append((Fraction(2 * (y - oz) - 1, 2 * v), False, x))
        if y != 127:
            (hi if v > 0 else lo).append((Fraction(2 * (y - oz) + 1, 2 * v), True, x))
    rows = set()
    if lo:
        rows.add(max(lo, key=lambda r: (r[0], r[1], -abs(r[2])))[2])
    if hi:
        rows.add(min(hi, key=lambda r: (r[0], not r[1], abs(r[2])))[2])
    return sorted(rows)


def certificate(table, iz, oz, ratio, differences, candidate, conflict):
    """Only literal integers enter Lean. No graph names or runtime claims."""
    values = ",\n  ".join(", ".join(map(str, table[i:i + 16])) for i in range(0, 256, 16))
    lines = [
        "import Quantization.Measured", "open Quantization", "namespace Observed", "",
        "-- Literal measurements in input order -128,...,127. The source runtimes,",
        "-- floating-point behavior and serialized graphs are outside the proof.",
        "set_option maxRecDepth 4096", "set_option maxHeartbeats 2000000", "",
        f"def outputs : Vector Int 256 := #v[\n  {values}]", "",
    ]
    src = f"Fit.ratio {ratio.numerator} {ratio.denominator} ({iz}) ({oz})"
    lines += [f"theorem ratio_differences : Measured.differences outputs ({src}) =",
              f"    {differences} := by decide +kernel", ""]
    if candidate is not None:
        m, s = candidate["multiplier"], candidate["shift"]
        lines += [
            f"def profile : Params := ⟨{m}, {s}, {iz}, {oz}⟩",
            f"theorem checked : Fit.Solution (Measured.lookup outputs) ({iz}) ({oz}) {m} {s} :=",
            "  Measured.solution_of_table (p := profile) (by decide +kernel) (by decide +kernel)",
            "",
            "theorem checked_word (x : Int) (hx : Int8Value x) :",
            "    clip (-128) 127 ((wordScale32 (x - profile.iz) profile.m profile.s).toInt + profile.oz)",
            "      = Measured.lookup outputs x :=",
            "  Measured.word_matches checked hx",
        ]
    else:
        lines += [
            f"theorem checked : ¬∃ s m, Fit.Solution (Measured.lookup outputs) ({iz}) ({oz}) m s :=",
            f"  Measured.conflict_sound (xs := {conflict}) (by decide +kernel)",
        ]
    return "\n".join(lines + ["", "#print axioms checked", "end Observed", ""])


def solve(table, iz, oz):
    body = " ".join(map(str, table)) + "\n"
    proc = subprocess.run([ROOT / ".lake/build/bin/qfit", "table", str(iz), str(oz)],
                          input=body, text=True, capture_output=True, timeout=30)
    if proc.returncode not in (0, 1):
        raise ValueError(proc.stderr.strip() or "qfit failed")
    result = json.loads(proc.stdout)
    candidate = result["candidate"]
    if (candidate is None) != (proc.returncode == 1):
        raise ValueError("inconsistent qfit result")
    if candidate is not None:
        candidate = {k: int(candidate[k]) for k in ("multiplier", "shift")}
    conflict = conflict_inputs(table, iz, oz) if candidate is None else []
    return result, candidate, conflict


def fit(folder, table, iz, oz, ratio, differences):
    """Recheck the proposed solution or conflict independently of the solver."""
    (folder / "table.txt").write_text(" ".join(map(str, table)) + "\n")
    result, candidate, conflict = solve(table, iz, oz)
    proof = folder / "Proof.lean"
    text = certificate(table, iz, oz, ratio, differences, candidate, conflict)
    proof.write_text(text, encoding="utf-8")
    checked = subprocess.run(["lake", "env", "lean", "-DwarningAsError=true", proof.resolve()],
                             cwd=ROOT, capture_output=True, text=True, timeout=120)
    if checked.returncode or "'Observed.checked' depends on axioms" not in checked.stdout:
        raise ValueError("Lean replay failed: " + (checked.stdout + checked.stderr)[:1200])
    (folder / "lean.log").write_text(checked.stdout, encoding="utf-8")
    (folder / "fit.json").write_text(json.dumps(result, indent=2) + "\n")
    return candidate, [{"x": x, "y": table[x + 128]} for x in conflict]
