import BatchInputs
import Regression

/-!
# The whole test set, starting from features and I32 file bytes

The 1,797 input vectors, labels and parameter bytes are literal data.
This theorem uses the same pre-transformation StableHLO operand order
as the row-154 witness. The arithmetic is exact integer arithmetic.
-/

open Quantization ArgMax
namespace DigitAudit.Batch
open DigitAudit.Example

theorem file_scores :
    examples.map (fromFile weights biases) = Optdigits.cohort := by
  rw [← run_eq coefficients_ok sizes.1 sizes.2]
  exact verified

theorem count : examples.length = 1797 := by
  have h := tally_rows Optdigits.cohort
  rw [Optdigits.checked, ← file_scores, List.length_map] at h
  exact h.symm

/-- All 17,970 first-quantizer codes and 1,797 labels, in order. -/
theorem original_scores :
    original examples count weights biases = Optdigits.cohort := by
  rw [original_eq examples count sizes.1 sizes.2, file_scores]

/-- Exact impact after folding the dot, loading the I32 rows and lowering
the final half-scale operation with a single round. -/
theorem measured :
    tally (half 0 0) (examples.map (fromFile weights biases)) =
      ⟨1797, 1589, 1601, 40, 24, 12, 4, 1587⟩ := by
  rw [file_scores]
  exact Optdigits.checked

theorem before_rewrite :
    tally (half 0 0) (original examples count weights biases) =
      ⟨1797, 1589, 1601, 40, 24, 12, 4, 1587⟩ := by
  rw [original_scores]
  exact Optdigits.checked

abbrev testImages : Images := images examples count

/-- Each product, every partial sum up to 64 terms and the biased total fit
in i32. This includes prefixes of arbitrary reduction orders. -/
theorem accumulators (r : Fin 1797) (j : Fin 10) (ks : List (Fin 64)) (hk : ks.length ≤ 64) :
    let s := partialSum (testImages r) weights j ks
    0 ≤ s ∧ s ≤ 8388608 ∧ Fits s ∧ Fits (s + i32 biases j.val) :=
  partial_bound _ count valid_inputs coefficients_ok bounded r j ks hk

theorem scores_fit (r : Fin 1797) (j : Fin 10) :
    Fits (fileLogit (testImages r) weights biases j) := by
  have h := (accumulators r j (List.finRange 64) (by simp)).2.2.2
  rw [partial_all] at h
  rw [← read_eq _ _ _ sizes.1 sizes.2]
  exact h

/-- The correction restores every final score. -/
theorem restored (r : Fin 1797) (j : Fin 10) :
    (half 0 0).repaired (codes (fileLogit (testImages r) weights biases) j) =
      (half 0 0).onnx (onnxCodes testImages weights biases r j) := by
  rw [codes_eq, ← read_eq _ _ _ sizes.1 sizes.2]
  exact Params.repaired_eq (half_legal (by decide) (by decide)) _

theorem winners (r : Fin 1797) :
    (audit (half 0 0) (codes (fileLogit (testImages r) weights biases))).corrected =
      first (fun j => (half 0 0).onnx (onnxCodes testImages weights biases r j)) :=
  deploy_from_file testImages weights biases r sizes.1 sizes.2

/-- The earlier example occurs in this very batch at the stated index. -/
theorem row154 : testImages 154 = DigitAudit.Example.pixels ∧
    (examples[154]'(by rw [count]; decide)).2 = 4 := by decide +kernel

#print axioms original_scores
#print axioms measured
#print axioms accumulators
#print axioms winners
end DigitAudit.Batch
