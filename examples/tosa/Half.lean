import Quantization

open Quantization

-- Arithmetic of extracted profiles only. Check graph extraction separately.

def edge0_channel0 : Params := ⟨1073741824, 31, 0, 0⟩
theorem edge0_channel0_legal : edge0_channel0.Legal :=
  (edge0_channel0.valid_iff).mp (by decide +kernel)
theorem edge0_channel0_ratio (x : Int) :
    edge0_channel0.onnx x = quantize (dequantize x 1 (0)) 2 (0) := by
  exact edge0_channel0.onnx_of_ratio x 1 (b := 2) (by decide) (by decide +kernel)
theorem edge0_channel0_mask : (2 : Nat) ^ 2 - 1 = 3 := by decide
theorem edge0_channel0_graph (x : Int) (hx : Int8Value x) :
    ((MaskPlan.mk 2 1).lower edge0_channel0 x).toInt = edge0_channel0.onnx x := by
  have h : MaskPlan.mk 2 1 = MaskPlan.fromRatio 1 1 (0) := by
    decide +kernel
  rw [h]
  exact MaskPlan.lower_eq (a := 1) (e := 1) edge0_channel0_legal hx
    (by decide +kernel) (by decide +kernel)
theorem edge0_channel0_witness :
    Int8Value (-127) ∧ edge0_channel0.onnx (-127) ≠ edge0_channel0.tosa (-127) := by
  decide +kernel
theorem edge0_channel0_fix (x : Int) : edge0_channel0.repaired x = edge0_channel0.onnx x :=
  Params.repaired_eq edge0_channel0_legal x
