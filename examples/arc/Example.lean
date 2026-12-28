import Quantization.Choice

/-!
# Same accuracy and answer frequencies, both answers change

Qwen3-0.6B, ARC-Easy test rows 1930 and 1931, in source order.
The recorded label is B for Mercury_400752 and Mercury_7233345.
These are the 88 bytes in records 3102 and 3103 of evidence/q3.bin.
Each literal is written most significant digit first, with the header
in its low four bytes. See README.md for provenance and attribution.
-/

namespace AnswerSwap
open Quantization.Choice
open Quantization.Score (Summary summarize)

def mercury400752 : Nat :=
  0xff7fffff4199a4c04193dcc341b4485f41bbf6e3ff7fffff415fa01f41808c0341a29cae419477a200010103

def mercury7233345 : Nat :=
  0xff7fffff418d5cf24190823d4196ce5c418a436eff7fffff417cc0f0418226314188edc9419cff2b01000103

def rows := [mercury400752, mercury7233345]
def outcome : Summary := ⟨2, 1, 1, [3102, 3103], [3102], [3103], []⟩
def radius : Nat := 280871107350744133373450181221826072345051136

theorem result : Report radius 3102 rows outcome ⟨2,1,1,2,1,1,0⟩ := by
  apply Sharp.report
  · apply Checked.sharp
    · apply verify_iff.mp
      decide +kernel
    · decide +kernel
  · decide

theorem answer_swap :
    (rows.map recompute).map (·.recode) = [1, 0] ∧
    (rows.map recompute).map (·.raw) = [0, 1] ∧
    rows.map label = [1, 1] := by decide +kernel

/-- Even independent perturbations of ±3/8 on every legal answer score
leave both transition IDs, all counts and the two errors unchanged. -/
theorem away_from_ties {ys} (h : AllowedRows (3 * 2^146) rows ys) :
    summarize 3102 ys = outcome := by
  have robust : Checked (3 * 2^146) 3102 rows outcome := verify_iff.mp (by decide +kernel)
  exact robust.robust h

end AnswerSwap
