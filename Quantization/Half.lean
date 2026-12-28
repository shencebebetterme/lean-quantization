import Quantization.Audit

/-! The motivating half-scale example, including shifted input and output zeros. -/

namespace Quantization

def half (iz oz : Int) : Params := ⟨1073741824, 31, iz, oz⟩

theorem half_legal {iz oz : Int} (hi : Int8Value iz) (ho : Int8Value oz) :
    (half iz oz).Legal := by
  refine ⟨(by decide : (0 : Int) < 1073741824), hi, ho, ?_⟩
  intro x hx
  simp only [half, Valid32]
  unfold Int8Value at hi hx
  omega

theorem half_source (x iz oz : Int) : (half iz oz).onnx x =
    clip (-128) 127 (nearestEven (x - iz) 2 + oz) := by
  rw [Params.onnx_of_ratio _ x 1 (b := 2) (by decide) (by decide : (2 : Int) * 1073741824 = 2 ^ 31 * 1)]
  simp [quantize, dequantize, half]

theorem half_target (x iz oz : Int) : (half iz oz).tosa x =
    clip (-128) 127 (nearestUp (x - iz) 2 + oz) := by
  simp only [Params.tosa, half]
  rw [applyScale32_eq _ _ (by decide)]
  unfold nearestUp
  congr 2
  omega

/-- Mathematical rule before clipping for all integers. -/
theorem half_mismatch_iff (x : Int) :
    nearestEven x 2 ≠ applyScale32 x 1073741824 31 ↔ x % 4 = 1 := by
  rw [applyScale32_eq _ _ (by decide)]
  unfold nearestEven nearestUp
  dsimp
  split <;> omega

/-- Precise condition even when output saturation hides a mismatch. -/
theorem half_shifted (x iz oz : Int) :
    (half iz oz).onnx x ≠ (half iz oz).tosa x ↔ (x - iz) % 4 = 1 ∧
    -128 ≤ (x - iz) / 2 + oz ∧ (x - iz) / 2 + oz < 127 := by
  rw [half_source, half_target, clipped_mismatch_iff _ _ _ _ (by decide)]
  unfold evenTie
  omega

theorem half_int8_shifted {x iz : Int} (hx : Int8Value x) (hi : Int8Value iz) :
    (half iz 0).onnx x ≠ (half iz 0).tosa x ↔ (x - iz) % 4 = 1 := by
  rw [half_shifted]
  unfold Int8Value at hx hi
  omega

theorem half_int8 {x : Int} (hx : Int8Value x) :
    (half 0 0).onnx x ≠ (half 0 0).tosa x ↔ x % 4 = 1 := by
  simpa using half_int8_shifted hx (iz := 0) (by decide)

/-- The 256 valid inputs contain 64 occurrences of each residue.
    The kernel only needs to count four small filtered lists. -/
private theorem residue_count {r : Int} (hl : 0 ≤ r) (hu : r < 4) :
    (bytes.filter fun x => decide (x % 4 = r)).length = 64 := by
  have h : r = 0 ∨ r = 1 ∨ r = 2 ∨ r = 3 := by omega
  rcases h with rfl | rfl | rfl | rfl <;> decide +kernel

/-- Zero output offset gives exactly 64 counterexamples for *every*
    signed-byte input zero point. -/
theorem half_count_shifted {iz : Int} (hi : Int8Value iz) :
    (half iz 0).mismatches.length = 64 := by
  have h : (half iz 0).mismatches =
      bytes.filter (fun x => decide (x % 4 = (iz + 1) % 4)) := by
    apply List.filter_congr
    intro x hx
    have hiff := half_int8_shifted (mem_bytes.mp hx) hi
    have hrem : (x - iz) % 4 = 1 ↔ x % 4 = (iz + 1) % 4 := by omega
    simp only [hiff, hrem]
  rw [h]
  exact residue_count (by omega) (by omega)

theorem half_count : (half 0 0).mismatches.length = 64 :=
  half_count_shifted (by decide)

end Quantization
