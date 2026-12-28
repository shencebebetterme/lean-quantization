import Quantization

open Quantization

-- Signed ties and a benign tie on the opposite parity.
example : (half 0 0).onnx (-3) = -2 ∧ (half 0 0).tosa (-3) = -1 := by decide
example : (half 0 0).onnx (-1) = 0 ∧ (half 0 0).tosa (-1) = 0 := by decide

-- Zero points must be applied on the correct side of rounding.
example : (half 0 1).onnx 1 = 1 ∧ nearestEven (1 + 2) 2 = 2 := by decide
example : (half 1 0).onnx 2 = 0 ∧ (half 1 0).tosa 2 = 1 := by decide

-- Subtracting one *after* saturation is unsound at the high boundary.
example : (half 0 127).repaired 1 = 127 ∧ (half 0 127).tosa 1 - 1 = 126 := by decide

-- The same shift can be legal or illegal for the full signed-byte domain.
example : (Params.mk 1 8 0 0).valid = true := by decide
example : (Params.mk 1 8 1 0).valid = false := by decide

-- Full int32 endpoints are allowed at this high shift. Test both signs.
example : Valid32 (-2147483648) 2147483647 62 := by decide
example : Valid32 2147483647 2147483647 62 := by decide
example : ¬ Valid32 1073741824 1 31 := by decide
example : (wordScale32 (-2147483648) 2147483647 62).toInt = -1 := by decide
example : (wordScale32 2147483647 2147483647 62).toInt = 1 := by decide

-- The kernel checks a useful downstream corollary from the executable gate.
example (x : Int) (hx : Int8Value x) :
    (Params.mk 1073741824 30 0 0).onnx x = (Params.mk 1073741824 30 0 0).tosa x := by
  exact ((Params.accept_iff _).mp (by decide +kernel)).2 x hx

-- Small input-side masks remain sufficient when the raw product has 62 shifted bits.
example : MaskPlan.fromRatio 1 1 0 = ⟨2, 1⟩ := by decide
example : MaskPlan.fromRatio 3 2 13 = ⟨3, 3⟩ := by decide
example : MaskPlan.fromRatio 1 8 127 = ⟨9, 255⟩ := by decide
example : MaskPlan.fromRatio 1 32 0 = ⟨0, 1⟩ := by decide
example : ((MaskPlan.mk 2 1).lower (half 0 (-128)) 1).toInt = -128 := by decide

-- Two observed rows suffice to exclude every shift, but a bad index can
-- never serve as a contradiction and either row alone is feasible.
example : ¬∃ s m, Fit.Solution (Fit.ratio 1 10 0 0) 0 0 m s :=
  Measured.conflict_sound (xs := [-15, 5]) (by decide +kernel)
example : Measured.conflict (Fit.ratio 1 10 0 0) 0 0 [-15] = false := by decide +kernel
example : Measured.conflict (Fit.ratio 1 10 0 0) 0 0 [5] = false := by decide +kernel
example : Measured.conflict (fun _ => 100) 0 0 [-129, 0] = false := by decide +kernel
