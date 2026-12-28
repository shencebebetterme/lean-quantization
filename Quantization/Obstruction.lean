import Quantization.Half

/-!
A three-point impossibility proof. Retuning the multiplier, shift and
zero points cannot always remove a mismatch. The obstruction holds for
any affine numerator followed by floor division and clipping.
-/

namespace Quantization

/-- Three equally spaced numerators. If the first two outputs coincide at
    an interior value, the third can increase by at most one. -/
theorem affine_step_bound {a b c d lo hi y : Int} (z : Int)
    (hd : 0 < d) (habc : a + c = 2 * b) (hl : lo < y) (hu : y < hi)
    (ha : clip lo hi (a / d + z) = y) (hb : clip lo hi (b / d + z) = y) :
    clip lo hi (c / d + z) ≤ y + 1 := by
  unfold clip at *
  have hlo := (Int.le_ediv_iff_mul_le hd).mp (by omega : y - z ≤ a / d)
  have hhi := (Int.ediv_le_iff_le_mul hd).mp (by omega : b / d ≤ y - z)
  have hc : c / d ≤ y - z + 1 := by
    rw [Int.ediv_le_iff_le_mul hd, Int.add_mul, Int.one_mul]
    omega
  omega

/-- The source maps -1, 1, 3 to 0, 0, 2. No choice of multiplier,
    shift, input zero point or output zero point can reproduce those
    three values with one signed-byte single-round RESCALE. -/
theorem half_obstruction (p : Params) :
    (half 0 0).onnx (-1) ≠ p.tosa (-1) ∨
    (half 0 0).onnx 1 ≠ p.tosa 1 ∨
    (half 0 0).onnx 3 ≠ p.tosa 3 := by
  have h₀ : (half 0 0).onnx (-1) = 0 := by decide
  have h₁ : (half 0 0).onnx 1 = 0 := by decide
  have h₂ : (half 0 0).onnx 3 = 2 := by decide
  rw [h₀, h₁, h₂]
  simp only [Params.tosa, applyScale32, shift_as_ediv]
  apply Decidable.byContradiction
  intro h
  have hb := affine_step_bound
    (a := (-1 - p.iz) * p.m + 2 ^ (p.s - 1))
    (b := (1 - p.iz) * p.m + 2 ^ (p.s - 1))
    (c := (3 - p.iz) * p.m + 2 ^ (p.s - 1))
    (lo := -128) (hi := 127) (y := 0)
    p.oz (pow2_pos p.s)
    (by simp only [Int.sub_mul]; omega)
    (by decide) (by decide) (by omega) (by omega)
  omega

theorem no_single_rescale (p : Params) :
    ∃ x, Int8Value x ∧ (half 0 0).onnx x ≠ p.tosa x := by
  rcases half_obstruction p with h | h | h
  · exact ⟨-1, by decide, h⟩
  · exact ⟨1, by decide, h⟩
  · exact ⟨3, by decide, h⟩

end Quantization
