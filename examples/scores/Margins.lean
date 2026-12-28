import Quantization.ScoreStability

open Quantization.Score Quantization.Score.Margin

/-!
Both triples have a winning gap of two least-subnormal units.
At error one the first path can lose to an earlier rival on a tie.
The second path retains its winner under every such perturbation.
-/

namespace ScoreEdges

private def triple := 1 + (3 <<< 64)
private def rows : List Row := [⟨triple, 3 + (1 <<< 64), 1, 0, 1⟩]
private def a : Limits := ⟨2, true, 1⟩
private def b : Limits := ⟨2, false, 2⟩
-- The final direction uses guards 1 and 3. The other three
-- directions are empty or have a large enough integer gap.
private def cert : Nat := triple <<< 416

private theorem valid : Checked 3 0 rows ⟨1,1,0,[0],[0],[],[]⟩ :=
  verify_iff.mp (by decide +kernel)

private theorem covered : Bands 3 a b rows :=
  check_sound (certs := [cert]) (by decide +kernel)

private theorem left : Sharp 2 rows .recode a ⟨0,1,0⟩ ⟨0,1,0⟩ 2 2 :=
  covered.recode.sharp valid (by decide +kernel) (by decide +kernel)

private theorem right : Sharp 2 rows .raw b ⟨0,0,1⟩ ⟨0,0,1⟩ 1 2 :=
  covered.raw.sharp valid (by decide +kernel) (by decide +kernel)

example : ¬Stable 2 rows .recode 1 1 := by
  rw [left.rounded 1 (by decide)]
  decide +kernel
example : Stable 2 rows .raw 1 1 := (right.rounded 1 (by decide) 1).mpr (by decide +kernel)
-- Refining the grid by 3 allows error 2/3 on the first path.
example : Stable 2 rows .recode 3 2 := (left.rational 3 (by decide) 2).mpr (by decide +kernel)
-- A rational perturbation of 3/2 can change the second winner.
-- No binary64 score in that same box can make it change.
example : ¬Stable 2 rows .raw 2 3 ∧ Scaled64 2 rows .raw 2 3 := by
  rw [right.rational 2 (by decide), right.binaryScaled 2 (by decide)]
  decide +kernel
example : ¬Stable64 2 rows .raw 2 := by
  rw [right.binary64]
  decide +kernel

-- Missing guard, overstated gap, ignored early tie, false failure witness.
example : check 3 a b rows [0] = false ∧
    check 3 ⟨3,true,1⟩ b rows [cert] = false ∧
    check 3 ⟨2,false,1⟩ b rows [cert] = false ∧
    ¬Breaks 3 rows .raw b ⟨0,0,1⟩ 2 2 := by decide +kernel

#print axioms Covered.sharp
#print axioms Bands.preservesTo

end ScoreEdges
