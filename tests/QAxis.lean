import Quantization.QAxis

/-! With repeated coefficients every numerical test can pass even on a wrong
    channel assignment. The strict contract also checks the channel number. -/
namespace AxisTests
open Quantization.QAxis

def repeated : Plan :=
  let q : Quantizer := ⟨some 0, [2, 2], [-5, -5]⟩
  ⟨⟨[2, 2], [1, 0]⟩, q, q⟩

theorem numeric (x : Nat → Int) (j : Nat) (hj : j < repeated.layout.output.prod) :
    repeated.before x j = repeated.after x j := by
  change j < 4 at hj
  have cases : j = 0 ∨ j = 1 ∨ j = 2 ∨ j = 3 := by omega
  rcases cases with rfl | rfl | rfl | rfl <;> rfl

theorem refused :
    repeated.legal = true ∧ repeated.aligned = false ∧ repeated.misrouted = 2 ∧
    repeated.sourceLane 1 = 1 ∧ repeated.targetLane 1 = 0 := by decide +kernel

def fixedAxis : Plan := { repeated with target := { repeated.target with axis := none } }

theorem repaired :
    (∀ j, j < fixedAxis.layout.output.prod → fixedAxis.sourceLane j = fixedAxis.targetLane j) ∧
    (∀ x j, j < fixedAxis.layout.output.prod → fixedAxis.before x j = fixedAxis.after x j) :=
  (Plan.aligned_iff (p := fixedAxis) (by decide +kernel)).mp (by decide +kernel)

end AxisTests
