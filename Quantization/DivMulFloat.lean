import Quantization.Pair.Head

/-!
# A strict one-ulp counterexample to reassociation

For (1 / 3) * 5 versus 5 / 3, certify each intermediate by comparison
with **every** finite binary32 encoding, in units of 2⁻¹⁴⁹. All three
roundings have a unique nearest result, so no tie convention is needed.
-/

namespace Quantization.DivMul.Float

open Head

private abbrev bin : Nat := 2^23

private def units (m : Nat) :=
  if m < bin then m else (bin + m % bin) * 2^(m / bin - 1)

private theorem decode_pos {a : Nat} (ha : a < 2^31) : decode32 a = (units a : Int) := by
  simp only [decode32, units, ite_eq_left ha, Nat.mod_eq_of_lt ha, Nat.shiftLeft_eq]
  by_cases small : a < bin
  · simp [small, Nat.div_eq_of_lt small, Nat.mod_eq_of_lt small, bin] at *
    <;> omega
  · have h : a / 2^23 ≠ 0 := by unfold bin at small; omega
    simp [h, small, bin] at *
    <;> omega

-- Pad the 23-bit fraction to 52 bits. Score.units interprets the same
-- exponent field and shifts the integer significand by an extra 29 bits.
private theorem pad (a : Nat) : Score.units (a * 2^29) = units a * 2^29 := by
  have h : a * 2^29 / Score.bin = a / bin := by unfold bin Score.bin; omega
  have f : a * 2^29 % Score.bin = a % bin * 2^29 := by unfold bin Score.bin; omega
  have i : a * 2^29 < Score.bin ↔ a < bin := by unfold bin Score.bin; omega
  unfold Score.units units
  simp only [i, h, f]
  split
  · rfl
  · rw [show Score.bin = bin * 2^29 from rfl, ← Nat.add_mul, Nat.mul_right_comm]

private theorem strict {a b : Nat} (lt : a < b) : units a < units b := by
  have h := Score.units_strict (show a * 2^29 < b * 2^29 by omega)
  rw [pad, pad] at h
  omega

private theorem ordered {a b : Nat} (lt : a < b) (hb : b < 2^31) : decode32 a < decode32 b := by
  rw [decode_pos hb, decode_pos (show a < 2^31 by omega)]
  exact Int.ofNat_lt.mpr (strict lt)

private theorem ordered_le {a b : Nat} (le : a ≤ b) (hb : b < 2^31) : decode32 a ≤ decode32 b := by
  rcases Nat.eq_or_lt_of_le le with rfl | h
  · exact Int.le_refl _
  · exact Int.le_of_lt (ordered h hb)

def Nearest (n d : Int) (u : Nat) : Prop :=
  finite32 u ∧ 0 < d ∧ ∀ v, finite32 v → v ≠ u →
    (d * decode32 u - n).natAbs < (d * decode32 v - n).natAbs

/-- Check strict midpoint separation with two neighbors. -/
theorem neighbors {n d : Int} {u : Nat} (inside : 0 < u ∧ u+1 < 2^31)
    (fin : finite32 u) (hd : 0 < d)
    (lo : d * decode32 (u-1) + d * decode32 u < 2*n)
    (hi : 2*n < d * decode32 u + d * decode32 (u+1)) : Nearest n d u := by
  refine ⟨fin, hd, fun v _ ne => ?_⟩
  have a := Int.mul_lt_mul_of_pos_left (ordered (show u-1 < u by omega) (by omega)) hd
  have b := Int.mul_lt_mul_of_pos_left (ordered (show u < u+1 by omega) (by omega)) hd
  by_cases right : u < v ∧ v < 2^31
  · have := Int.mul_le_mul_of_nonneg_left (ordered_le
      (show u+1 ≤ v by omega) right.2) (Int.le_of_lt hd)
    omega
  · have left : decode32 v ≤ decode32 (u-1) := by
      by_cases neg : v < 2^31
      · exact ordered_le (by omega) (by omega)
      · rw [decode_pos (show u-1 < 2^31 by omega)]
        simp only [decode32, ite_eq_right neg]
        omega
    have := Int.mul_le_mul_of_nonneg_left left (Int.le_of_lt hd)
    omega

theorem one_ulp :
    Nearest (2^149) 3 0x3eaaaaab ∧
    Nearest (5 * decode32 0x3eaaaaab) 1 0x3fd55556 ∧
    Nearest (5 * 2^149) 3 0x3fd55555 ∧
    decode32 0x3fd55556 - decode32 0x3fd55555 = 2^126 := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · apply neighbors <;> decide +kernel
  · apply neighbors <;> decide +kernel
  · apply neighbors <;> decide +kernel
  · decide +kernel

end Quantization.DivMul.Float
