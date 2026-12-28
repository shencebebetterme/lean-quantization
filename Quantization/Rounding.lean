import Std

/-!
Exact quantization of a fraction `n / d`. Euclidean division over `Int`
gives a nonnegative remainder even when the numerator is negative.
-/

namespace Quantization

/-- Saturate to an inclusive interval. -/
def clip (lo hi x : Int) : Int := max lo (min hi x)

theorem clip_bounds {lo hi : Int} (h : lo ≤ hi) (x : Int) :
    lo ≤ clip lo hi x ∧ clip lo hi x ≤ hi := by
  unfold clip
  omega

theorem clip_eq_self {lo hi x : Int} (l : lo ≤ x) (u : x ≤ hi) :
    clip lo hi x = x := by
  unfold clip
  omega

theorem clip_idempotent (lo hi x : Int) : clip lo hi (clip lo hi x) = clip lo hi x := by
  unfold clip
  omega

/-- Round the quotient before adding the output zero point (ONNX integer output). -/
def nearestEven (n d : Int) : Int :=
  let q := n / d
  let r := n % d
  if d < 2 * r ∨ (d = 2 * r ∧ q % 2 ≠ 0) then q + 1 else q

/-- Add half then floor. A tie is resolved toward positive infinity. -/
def nearestUp (n d : Int) : Int := (n + d / 2) / d

/-- This is the only tie class for which the two rounding rules disagree. -/
def evenTie (n d : Int) : Prop := d = 2 * (n % d) ∧ n / d % 2 = 0

instance (n d : Int) : Decidable (evenTie n d) := by
  unfold evenTie
  infer_instance

/-- Characterization by distance and parity, independent of the implementation.
    Both inequalities are in twice-numerator units, avoiding real arithmetic. -/
theorem nearestEven_spec (n : Int) {d : Int} (hd : 0 < d) :
    let err := 2 * (nearestEven n d * d - n)
    (-d ≤ err ∧ err ≤ d ∧ (err = -d ∨ err = d → nearestEven n d % 2 = 0)) := by
  have h₀ := Int.emod_nonneg n (by omega : d ≠ 0)
  have h₁ := Int.emod_lt_of_pos n hd
  have h₂ := Int.ediv_mul_add_emod n d
  unfold nearestEven
  dsimp
  split
  · rw [Int.add_mul, Int.one_mul]
    omega
  · omega

/-- A signed multiply-add is equivalent to inspecting the discarded fraction. -/
theorem nearestUp_eq (n : Int) {d : Int} (hd : 0 < d) :
    nearestUp n d = if d ≤ 2 * (n % d) then n / d + 1 else n / d := by
  unfold nearestUp
  have h₀ : 0 ≤ d / 2 := by omega
  have h₁ : d / 2 < d := by omega
  rw [Int.add_ediv_of_pos hd, Int.ediv_eq_zero_of_lt h₀ h₁, Int.emod_eq_of_lt h₀ h₁]
  split <;> split <;> omega

/-- Exact signed, pre-clipping error. The TOSA-style result is never smaller. -/
theorem delta (n : Int) {d : Int} (hd : 0 < d) :
    nearestUp n d - nearestEven n d = if evenTie n d then 1 else 0 := by
  rw [nearestUp_eq n hd]
  unfold nearestEven evenTie
  dsimp
  split <;> split <;> split <;> omega

theorem mismatch_iff (n : Int) {d : Int} (hd : 0 < d) :
    nearestEven n d ≠ nearestUp n d ↔ evenTie n d := by
  have h := delta n hd
  by_cases ht : evenTie n d <;> simp [ht] at h ⊢ <;> omega

/-- The rounded integer must also be in the *half-open* output interval.
    If lower saturation or upper saturation hides a tie, it is harmless. -/
theorem clipped_mismatch_iff (n z lo hi : Int) {d : Int} (hd : 0 < d) :
    clip lo hi (nearestEven n d + z) ≠ clip lo hi (nearestUp n d + z) ↔
      evenTie n d ∧ lo ≤ n / d + z ∧ n / d + z < hi := by
  have h := delta n hd
  unfold clip
  by_cases htie : evenTie n d
  · simp only [htie, ite_true, true_and] at h ⊢
    have he : nearestEven n d = n / d := by
      unfold evenTie at htie
      unfold nearestEven
      dsimp
      split <;> omega
    omega
  · simp [htie] at h ⊢
    omega

theorem clipped_error (n z lo hi : Int) {d : Int} (hd : 0 < d) :
    let diff := clip lo hi (nearestUp n d + z) - clip lo hi (nearestEven n d + z)
    0 ≤ diff ∧ diff ≤ 1 := by
  have h := delta n hd
  unfold clip
  dsimp
  split at h <;> omega

/-- Correction in a wide lane, *before* saturation. -/
def corrected (n d : Int) : Int :=
  nearestUp n d - if evenTie n d then 1 else 0

theorem corrected_eq (n : Int) {d : Int} (hd : 0 < d) :
    corrected n d = nearestEven n d := by
  unfold corrected
  have h := delta n hd
  omega

/-- A second implementation for even denominators. Reduce the additive bias
    by one when the retained bit is zero. No comparison to a tie is needed. -/
def parityBias (n d : Int) : Int := (n + (d / 2 - 1 + (n / d % 2))) / d

theorem parityBias_eq (n : Int) {d : Int} (hd : 0 < d) (he : d % 2 = 0) :
    parityBias n d = nearestEven n d := by
  let b := d / 2 - 1 + (n / d % 2)
  have h₀ : 0 ≤ b := by unfold b; omega
  have h₁ : b < d := by unfold b; omega
  change (n + b) / d = _
  rw [Int.add_ediv_of_pos hd, Int.ediv_eq_zero_of_lt h₀ h₁, Int.emod_eq_of_lt h₀ h₁]
  unfold nearestEven b
  dsimp
  split <;> split <;> omega

/-- Common scaling of numerator and denominator preserves the source model.
    This justifies normalized TOSA multipliers for an exact input/output ratio. -/
theorem nearestEven_scale (n d : Int) {k : Int} (hk : 0 < k) :
    nearestEven (k * n) (k * d) = nearestEven n d := by
  unfold nearestEven
  rw [Int.mul_ediv_mul_of_pos _ _ hk, Int.mul_emod_mul_of_pos _ _ hk]
  dsimp
  rw [Int.mul_left_comm 2 k]
  simp only [Int.mul_lt_mul_left hk, Int.mul_eq_mul_left_iff (by omega : k ≠ 0)]

end Quantization
