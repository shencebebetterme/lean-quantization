import Observed

/-!
A concrete regression on row 154 of UCI Optdigits. See the Optdigits NOTICE.txt.
Observed.lean contains the input and the 2,600 actual parameter bytes.
Each class is reduced separately to bound kernel work per proof.
-/

open Quantization
namespace DigitAudit.Example

set_option maxRecDepth 4096
set_option maxHeartbeats 2000000

def logits : Vector Int 10 := #v[403385, 862231, 367144, 510580, 881269, 540287, 528805, 610238, 656675, 555833]
def inputs : Vector Int 10 := #v[25, 53, 22, 31, 54, 33, 32, 37, 40, 34]

theorem sizes : biases.size = 40 ∧ ∀ k : Fin 10, (weights k).size = 256 := by
  decide +kernel

theorem logit0 : logit pixels weights biases 0 = 403385 := by decide +kernel
theorem logit1 : logit pixels weights biases 1 = 862231 := by decide +kernel
theorem logit2 : logit pixels weights biases 2 = 367144 := by decide +kernel
theorem logit3 : logit pixels weights biases 3 = 510580 := by decide +kernel
theorem logit4 : logit pixels weights biases 4 = 881269 := by decide +kernel
theorem logit5 : logit pixels weights biases 5 = 540287 := by decide +kernel
theorem logit6 : logit pixels weights biases 6 = 528805 := by decide +kernel
theorem logit7 : logit pixels weights biases 7 = 610238 := by decide +kernel
theorem logit8 : logit pixels weights biases 8 = 656675 := by decide +kernel
theorem logit9 : logit pixels weights biases 9 = 555833 := by decide +kernel

theorem logits_eq : logit pixels weights biases = logits.get := by
  funext i
  match i with
  | ⟨0,_⟩ => exact logit0
  | ⟨1,_⟩ => exact logit1
  | ⟨2,_⟩ => exact logit2
  | ⟨3,_⟩ => exact logit3
  | ⟨4,_⟩ => exact logit4
  | ⟨5,_⟩ => exact logit5
  | ⟨6,_⟩ => exact logit6
  | ⟨7,_⟩ => exact logit7
  | ⟨8,_⟩ => exact logit8
  | ⟨9,_⟩ => exact logit9
  | ⟨_+10, h⟩ => omega

theorem codes_eq : codes (logit pixels weights biases) = inputs.get := by
  rw [logits_eq]
  exact funext (by decide +kernel)

def test := decision pixels weights biases

theorem regression :
    test.reference.val = 4 ∧ test.direct.val = 1 ∧ test.corrected.val = 4 ∧
      test.robust = false := by
  unfold test decision
  rw [codes_eq]
  decide +kernel

/-- Connect this specific row to the original dot for an arbitrary batch
matching the observation at row 154. The other 1,796 rows are unconstrained. -/
theorem deployed_case (x : Images) (hx : x 154 = pixels) :
    let source := ArgMax.first (fun i => (half 0 0).onnx (onnxCodes x weights biases 154 i))
    source.val = 4 ∧ test.direct.val = 1 ∧ test.corrected = source := by
  have h := deploy_from_file x weights biases 154 sizes.1 sizes.2
  rw [hx, ← read_eq _ _ _ sizes.1 sizes.2] at h
  exact ⟨(congrArg Fin.val h.symm).trans regression.2.2.1, regression.2.1, h⟩

#print axioms regression
#print axioms deployed_case
end DigitAudit.Example
