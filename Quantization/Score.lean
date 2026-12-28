import Std

/-!
# Exact order on finite IEEE-754 binary64 encodings

One integer unit is 2^(-1074), the least positive subnormal value.
No floating-point instruction or rounding is used for comparisons.
-/

namespace Quantization.Score

/-- Number of encodings in a single exponent bin. -/
abbrev bin : Nat := 2^52
abbrev sign : Nat := 2^63
abbrev limit : Nat := 2047 * bin

def magnitude (bits : Nat) : Nat := bits % sign
def exponent (bits : Nat) : Nat := magnitude bits / bin
def fraction (bits : Nat) : Nat := magnitude bits % bin

/-- Exclude widths beyond 64 bits, both infinities and all NaN encodings. -/
def finite (bits : Nat) : Prop := bits < 2^64 ∧ magnitude bits < limit

instance (bits : Nat) : Decidable (finite bits) := by
  unfold finite
  infer_instance

theorem finite_iff (bits : Nat) :
    finite bits ↔ bits < 2^64 ∧ exponent bits < 2047 := by
  unfold finite exponent limit bin
  omega

/-- Magnitudes with exponent zero lack the implicit leading 1. For an
exponent field e > 0 the significand is multiplied by 2^(e-1). -/
def units (m : Nat) : Nat :=
  if m < bin then m else (bin + m % bin) * 2^(m / bin - 1)

/-- Exact signed value scaled by 2^1074 for finite binary64 words. -/
def decode (bits : Nat) : Int :=
  if bits < sign then units (magnitude bits) else -(units (magnitude bits) : Int)

/-- Both zero encodings compare equal. Negative magnitudes reverse order. -/
def key (bits : Nat) : Int :=
  if bits < sign then magnitude bits else -(magnitude bits : Int)

theorem decode_eq (bits : Nat) :
    let m := if exponent bits = 0 then fraction bits
      else (bin + fraction bits) * 2^(exponent bits - 1)
    decode bits = if bits < sign then (m : Int) else -(m : Int) := by
  have h : units (magnitude bits) =
      if exponent bits = 0 then fraction bits
      else (bin + fraction bits) * 2^(exponent bits - 1) := by
    unfold units exponent fraction
    by_cases small : magnitude bits < bin
    · rw [ite_eq_left small, Nat.div_eq_of_lt small, ite_eq_left rfl, Nat.mod_eq_of_lt small]
    · rw [ite_eq_right small, ite_eq_right (by unfold bin at *; omega)]
  simp only [decode, h]

theorem units_strict {a b : Nat} (hab : a < b) : units a < units b := by
  unfold units
  by_cases ha : a < bin
  · rw [ite_eq_left ha]
    split
    · exact hab
    · exact Nat.lt_of_lt_of_le (Nat.lt_of_lt_of_le ha (Nat.le_add_right _ _))
        (Nat.le_mul_of_pos_right _ (Nat.pow_pos (by decide)))
  have hb : ¬ b < bin := by omega
  rw [ite_eq_right ha, ite_eq_right hb]
  by_cases he : a / bin = b / bin
  · rw [he]
    exact Nat.mul_lt_mul_of_pos_right (by unfold bin at *; omega) (Nat.pow_pos (by decide))
  have hg : 0 < a / bin := by unfold bin at *; omega
  have hs : a / bin ≤ b / bin - 1 := by have := Nat.div_le_div_right (c := bin) (Nat.le_of_lt hab); omega
  calc
    _ < bin * 2 * 2^(a / bin - 1) :=
      Nat.mul_lt_mul_of_pos_right (by unfold bin; omega) (Nat.pow_pos (by decide))
    _ = bin * 2^(a / bin) := by
      rw [Nat.mul_assoc, ← Nat.pow_succ', show (a / bin - 1).succ = a / bin by omega]
    _ ≤ _ := Nat.mul_le_mul (Nat.le_add_right _ _) (Nat.pow_le_pow_right (by decide) hs)

theorem units_lt_iff (a b : Nat) : units a < units b ↔ a < b := by
  refine ⟨fun h => ?_, units_strict⟩
  by_cases h' : b < a
  · have := units_strict h'
    omega
  by_cases eq : a = b
  · rw [eq] at h
    omega
  omega

theorem units_zero (m : Nat) : units m = 0 ↔ m = 0 := by
  have h := units_lt_iff 0 m
  rw [show units 0 = 0 by rfl] at h
  omega

/-- Order by the small signed-magnitude key equals order by the exact
integer value. Callers check finiteness separately. -/
theorem decode_le_iff (a b : Nat) : decode a ≤ decode b ↔ key a ≤ key b := by
  have h₀ := units_zero (magnitude a)
  have h₁ := units_zero (magnitude b)
  have h₂ := units_lt_iff (magnitude a) (magnitude b)
  have h₃ := units_lt_iff (magnitude b) (magnitude a)
  unfold decode key
  split <;> split <;> omega

theorem decode_lt_iff (a b : Nat) : decode a < decode b ↔ key a < key b := by
  have := decode_le_iff b a
  omega

theorem signed_zeros : decode 0 = 0 ∧ decode sign = 0 := by decide +kernel

end Quantization.Score
