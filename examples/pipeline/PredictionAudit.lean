import AllRows
import Predictions
import PredictionViews

/-!
# From every test image and model byte to the saved Arrow columns

The two Arrow comparison certificates contain the buffers obtained after
reading the Parquet columns. This file binds the *values* of those buffers
to the model, including all rows whose predictions agree. File parsing and
the transfer from memory to the literal views remain outside this theorem.
-/

open Arrow Quantization ArgMax
namespace DigitAudit.Output
open DigitAudit.Batch DigitAudit.Example

set_option maxRecDepth 8192
set_option maxHeartbeats 20000000

abbrev before := original examples count weights biases
abbrev folded := examples.map (fromFile weights biases)

def left (p : Nat × Nat) : Cell := .integer p.1
def right (p : Nat × Nat) : Cell := .integer p.2

def repair (r : Sample 9) : Cell :=
  .integer (audit (half 0 0) r.1.get).corrected.val

theorem repair_eq (r : Sample 9) : repair r = left (predict r) := by
  have h := (audit_spec (half_legal (by decide) (by decide) : (half 0 0).Legal) r.1.get).2.2.1
  unfold repair
  rw [h]
  rfl

/-- The original predictions occupy the 1,797 selected slots of the
    15-chunk padded source, in the exact order of the labeled cohort. -/
theorem reference_column :
    Direct.steps.logical Direct.source.logical = before.map (left ∘ predict) := by
  rw [← List.map_map, before, original_scores, predictions, ← Direct.slice.2, ← Replay.cells_eq]
  exact (Cell.equalList_iff _ _).mp (by decide +kernel)

/-- The 8-chunk direct result is the uncorrected model output, row for row. -/
theorem direct_column :
    Direct.candidate.logical = folded.map (right ∘ predict) := by
  rw [← List.map_map, folded, file_scores, predictions,
      ← Direct.candidate.decode_eq_logical, ← Replay.cells_eq]
  exact (Cell.equalList_iff _ _).mp (by decide +kernel)

/-- Both comparisons use definitionally identical source buffers and slice plans. -/
theorem corrected_matches :
    Corrected.candidate.logical = before.map (left ∘ predict) :=
  Corrected.decision.symm.trans reference_column

theorem corrected_column :
    Corrected.candidate.logical = folded.map repair := by
  rw [corrected_matches, before, original_scores, folded, file_scores]
  exact congrArg (fun f => Optdigits.cohort.map f) (funext fun r => (repair_eq r).symm)

/-- The physical comparison identifies exactly the changed model decisions.
    `DigitAudit.Direct.checked` gives the complete ordered list. -/
theorem differences :
    mismatchRows (before.map (left ∘ predict)) (folded.map (right ∘ predict)) =
      Direct.source.changedRows Direct.steps Direct.candidate := by
  rw [← reference_column, ← direct_column, Chunked.changedRows_eq]

theorem changed_count :
    (mismatchRows (before.map (left ∘ predict)) (folded.map (right ∘ predict))).length = 40 := by
  rw [differences, Direct.checked]
  decide

#print axioms reference_column
#print axioms direct_column
#print axioms corrected_column
#print axioms differences
end DigitAudit.Output
