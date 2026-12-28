import Quantization.LitePortable

/-!
Observed optimized-builtin contract. Predicates about a LiteRT kernel's
choice of contract are measured externally. The integer statements concern
all inputs to the two proposed TOSA rescalings and the fixed mean here.
-/

namespace MobileNet.ImageNetV2.CPU

open Quantization Quantization.Lite

/-- Keep the original signed high multiply. On the second right shift,
    add half and floor even when the intermediate is negative. -/
def upward (x m : Int) (r : Nat) :=
  (highMul x m + 2 ^ (r - 1)) / 2 ^ r

theorem upward_eq (x m : Int) {r : Nat} (hr : 0 < r) :
    splitRound x m r = upward x m r := by
  rw [splitRound, first_eq, second_eq _ hr, upward]

def negativeTie (h : Int) (r : Nat) : Prop := h < 0 ∧ h % 2 ^ r = 2 ^ (r - 1)

instance (h : Int) (r : Nat) : Decidable (negativeTie h r) := by
  unfold negativeTie
  infer_instance

theorem tie_delta (x m : Int) {r : Nat} (hr : 0 < r) (hu : r ≤ 31) :
    upward x m r = requantize x m r + if negativeTie (highMul x m) r then 1 else 0 := by
  rw [upward, requantize, divide_eq _ hr hu]
  have hpow := pow2_double hr
  have hd := pow2_pos r
  have hp := pow2_pos (r - 1)
  have lo : 0 ≤ (2 : Int) ^ (r - 1) := by omega
  have hi : (2 : Int) ^ (r - 1) < 2 ^ r := by omega
  have lo' : 0 ≤ (2 : Int) ^ (r - 1) - 1 := by omega
  have hi' : (2 : Int) ^ (r - 1) - 1 < 2 ^ r := by omega
  unfold negativeTie
  by_cases sign : highMul x m < 0
  · rw [ite_eq_left sign, Int.add_ediv_of_pos hd, Int.add_ediv_of_pos hd,
        Int.ediv_eq_zero_of_lt lo hi, Int.ediv_eq_zero_of_lt lo' hi',
        Int.emod_eq_of_lt lo hi, Int.emod_eq_of_lt lo' hi']
    split <;> split <;> split <;> omega
  · simp [sign]

/-- Exactly which second-stage ties change the observable integer output.
    The half-open condition is stated in terms of the upward-rounded value. -/
def visibleTie (x m z lo hi : Int) (r : Nat) : Prop :=
  negativeTie (highMul x m) r ∧ lo < upward x m r + z ∧ upward x m r + z ≤ hi

instance (x m z lo hi : Int) (r : Nat) : Decidable (visibleTie x m z lo hi r) := by
  unfold visibleTie
  infer_instance

theorem clipped_delta (x m z lo hi : Int) {r : Nat} (hr : 0 < r) (hu : r ≤ 31) :
    clip lo hi (splitRound x m r + z) = clip lo hi (requantize x m r + z) +
      if visibleTie x m z lo hi r then 1 else 0 := by
  have h := tie_delta x m hr hu
  rw [upward_eq _ _ hr]
  unfold visibleTie clip
  by_cases hn : negativeTie (highMul x m) r
  · simp only [hn, ite_true, true_and] at h ⊢
    by_cases hv : lo < upward x m r + z ∧ upward x m r + z ≤ hi <;>
      simp [hv] <;> omega
  · simp only [hn, false_and, ite_false, h, Int.add_zero]

/-- The extension and staged versions offer the same signed arithmetic
    for residual branches. Both upward-round helper calls are legal. -/
theorem legal_pair {x : Int} {q : Scale} (hv : InRange x) (hq : q.Valid) (hr : 0 < q.r)
    (z lo hi : Int) :
    Valid32 x q.m 31 ∧ Valid32 (applyScale32 x q.m 31) 1073741824 (30 + q.r) ∧
    splitRound x q.m q.r = upward x q.m q.r ∧
    q.lower .extension x z lo hi = q.lower .core x z lo hi := by
  have h := hq.legal hv
  exact ⟨h.first, h.second hr, upward_eq _ _ hr,
    (h.correct .extension z lo hi).trans (h.correct .core z lo hi).symm⟩

/-- Observed 7×7 pooling constants. The optimized kernel adds a separate
    bias of 30 after scaling an uncentered sum. -/
def builtinMean (s : Int) := clip (-128) 127 (upward s 1729680256 5 + 30)

def emittedMean (s : Int) := clip (-128) 127 (splitRound s 1729680256 5 + 30)

def referenceMean (s : Int) :=
  clip (-128) 127 (requantize (s + 49 * 128) 864840122 4 - 128)

theorem mean_eq (s : Int) : emittedMean s = builtinMean s := by
  rw [emittedMean, builtinMean, upward_eq _ _ (by decide : 0 < 5)]

theorem legal_mean (s : Int) (hl : -6272 ≤ s) (hu : s ≤ 6223) :
    Valid32 s 1729680256 31 ∧
    Valid32 (applyScale32 s 1729680256 31) 1073741824 35 ∧
    emittedMean s = builtinMean s := by
  have h : Valid32 s 1729680256 31 := by unfold Valid32; omega
  exact ⟨h, second_valid (r := 5) h (by decide) (by decide), mean_eq s⟩

/-- Offset-binary outputs for k = sum + 6272. Both formulas use the
    same denominator so the exact difference is visible before rounding. -/
def optimizedCode (k : Nat) := min 255 ((1729680256 * k + 44556238848) / 68719476736)

def referenceCode (k : Nat) := min 255 ((1729680244 * k + 36507222016) / 68719476736)

theorem optimized_code (k : Nat) :
    builtinMean ((k : Int) - 6272) + 128 = (optimizedCode k : Int) := by
  rw [builtinMean, upward, highMul_eq]
  unfold clip optimizedCode
  omega

theorem reference_code (k : Nat) :
    referenceMean ((k : Int) - 6272) + 128 = (referenceCode k : Int) := by
  rw [referenceMean, requantize, divide_eq _ (by decide : 0 < 4) (by decide), highMul_eq]
  have h : ¬(((k : Int) - 6272 + 49 * 128) * 864840122 + 1073741824) / 2147483648 < 0 := by
    omega
  rw [ite_eq_right h]
  unfold clip referenceCode
  omega

theorem mean_bound (s : Int) (hl : -6272 ≤ s) (hu : s ≤ 6223) :
    referenceMean s ≤ builtinMean s ∧ builtinMean s ≤ referenceMean s + 1 := by
  let k := (s + 6272).toNat
  have hk : (k : Int) - 6272 = s := by unfold k; omega
  have a := optimized_code k
  have b := reference_code k
  rw [hk] at a b
  unfold optimizedCode at a
  unfold referenceCode at b
  omega

def changed (k : Nat) := optimizedCode k != referenceCode k

theorem changed_iff (k : Nat) :
    changed k = true ↔ emittedMean ((k : Int) - 6272) ≠ referenceMean ((k : Int) - 6272) := by
  have a := optimized_code k
  have b := reference_code k
  rw [changed, bne_iff_ne, mean_eq]
  omega

set_option maxRecDepth 32768 in
set_option maxHeartbeats 8000000 in
theorem changed_count : (List.range 12496).countP changed = 1188 := by decide +kernel

end MobileNet.ImageNetV2.CPU
