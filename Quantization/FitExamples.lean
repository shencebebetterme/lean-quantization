import Quantization.Fit
import Quantization.Obstruction

/-! Two compiler decisions and an exact output realization of a non-dyadic ratio. -/

namespace Quantization.Fit

/-- No retuning is possible for the motivating half-scale problem. -/
theorem half_impossible (iz oz : Int) : solve (half 0 0).onnx iz oz = [] := by
  rw [solve_empty_iff]
  rintro ⟨s, m, _, h⟩
  obtain ⟨x, hx, hn⟩ := no_single_rescale (Params.mk m s iz oz)
  exact hn (h x hx).symm

/-- The direct 3/256 ratio disagrees on -128. -/
theorem retune_needed :
    ratio 3 256 0 0 (-128) = -2 ∧
    (Params.mk 1610612736 37 0 0).tosa (-128) = -1 := by decide

/-- Increasing the multiplier by one preserves all source output bytes.
    Only the proposed pair is replayed, so a downstream compiler need not
    trust the search procedure or re-enumerate all possible shifts. -/
theorem retune_exact : Solution (ratio 3 256 0 0) 0 0 1610612737 37 :=
  (verifies_iff _ _ _ _ _).mp (by decide +kernel)

/-- Even an exact rational source not representable by a fixed-point
    multiplier can have an equivalent rescale on the signed-byte domain. -/
theorem thirds_exact : Solution (ratio 1 3 0 0) 0 0 1431655765 32 :=
  (verifies_iff _ _ _ _ _).mp (by decide +kernel)

end Quantization.Fit
