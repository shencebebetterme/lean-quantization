import Quantization.Rounding

/-!
TOSA 1.0.2 §§2.13.2 and 4.5.5. This file treats scale32 = true,
SINGLE_ROUND. The helper's signed int32 input is already centered.
-/

namespace Quantization

/-- Signed single-round helper, as a wide multiply, positive bias and
    arithmetic shift. Expressions are total outside the TOSA domain. -/
def applyScale32 (v m : Int) (s : Nat) : Int :=
  (v * m + 2 ^ (s - 1)) >>> s

/-- Parameter and input requirements of the TOSA helper. -/
def Valid32 (v m : Int) (s : Nat) : Prop :=
  -2147483648 ≤ v ∧ v < 2147483648 ∧
  0 ≤ m ∧ m < 2147483648 ∧
  2 ≤ s ∧ s ≤ 62 ∧
  -(2 ^ (s - 1) : Int) ≤ v ∧ v < 2 ^ (s - 1)

instance (v m : Int) (s : Nat) : Decidable (Valid32 v m s) := by
  unfold Valid32
  infer_instance

theorem pow2_pos (s : Nat) : (0 : Int) < 2 ^ s := Int.pow_pos (by decide)

theorem pow2_double {s : Nat} (hs : 0 < s) :
    (2 : Int) ^ s = 2 ^ (s - 1) * 2 := by
  cases s with
  | zero => omega
  | succ k => exact Int.pow_succ 2 k

theorem pow2_even {s : Nat} (hs : 0 < s) : (2 : Int) ^ s % 2 = 0 := by
  rw [pow2_double hs]
  omega

theorem applyScale32_eq (v m : Int) {s : Nat} (hs : 0 < s) :
    applyScale32 v m s = nearestUp (v * m) (2 ^ s) := by
  have half : (2 : Int) ^ s / 2 = 2 ^ (s - 1) := by
    rw [pow2_double hs]
    omega
  unfold applyScale32 nearestUp
  rw [Int.shiftRight_eq_div_pow, half]
  rfl

/-- The product fits in signed 64 bits with headroom for the bias. -/
theorem product_bounds {v m : Int} {s : Nat} (h : Valid32 v m s) :
    -4611686018427387904 ≤ v * m ∧ v * m < 4611686018427387904 := by
  obtain ⟨hl, hu, hm, hm', _⟩ := h
  have a := Int.mul_le_mul_of_nonneg_right hl hm
  have b := Int.mul_le_mul_of_nonneg_right (by omega : v ≤ 2147483647) hm
  omega

theorem accumulator_bounds {v m : Int} {s : Nat} (h : Valid32 v m s) :
    -9223372036854775808 ≤ v * m + 2 ^ (s - 1) ∧
      v * m + 2 ^ (s - 1) < 9223372036854775808 := by
  have hp := product_bounds h
  have hlo := pow2_pos (s - 1)
  have hs := h.2.2.2.2.2.1
  have hhi := Int.pow_lt_pow_of_lt (by decide : (1 : Int) < 2)
    (by omega : s - 1 < 62)
  omega

/-- The special input bound buys one bit of headroom even after rounding.
    An int8 output zero point can therefore be added in signed int32. -/
theorem result_bounds {v m : Int} {s : Nat} (h : Valid32 v m s) :
    -1073741824 ≤ applyScale32 v m s ∧ applyScale32 v m s ≤ 1073741824 := by
  obtain ⟨_, _, hm, hm', hs, _, hl, hu⟩ := h
  have hb := pow2_pos (s - 1)
  have ha := Int.mul_le_mul_of_nonneg_right hl hm
  rw [Int.neg_mul] at ha
  have hc := Int.mul_le_mul_of_nonneg_right (Int.le_of_lt hu) hm
  have hd := Int.mul_le_mul_of_nonneg_left (by omega : m ≤ 2147483647) (Int.le_of_lt hb)
  rw [applyScale32_eq _ _ (by omega : 0 < s)]
  unfold nearestUp
  rw [Int.le_ediv_iff_mul_le (pow2_pos s), Int.ediv_le_iff_le_mul (pow2_pos s),
      pow2_double (by omega : 0 < s)]
  omega

/-- Executable fixed-width counterpart of the full multiply-add-shift.
    The signed result is observed before narrowing or adding a zero point. -/
def wordScale32 (v m : Int) (s : Nat) : BitVec 64 :=
  let p := BitVec.ofInt 64 v * BitVec.ofInt 64 m
  (p + BitVec.ofInt 64 (2 ^ (s - 1))).sshiftRight s

theorem wordScale32_exact {v m : Int} {s : Nat} (h : Valid32 v m s) :
    (wordScale32 v m s).toInt = applyScale32 v m s := by
  have bounds := accumulator_bounds h
  unfold wordScale32 applyScale32
  dsimp
  rw [← BitVec.ofInt_mul, ← BitVec.ofInt_add, BitVec.toInt_sshiftRight,
      BitVec.toInt_ofInt_eq_self (by decide) bounds.1 bounds.2]

end Quantization
