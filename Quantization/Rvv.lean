import Quantization.Tosa

/-!
RISC-V V 1.0 fixed-point rounding. One signed active lane at a time,
after any instruction-specific shift masking. Only RNU and RNE are used.
-/

namespace Quantization

/-- Split off the highest of the discarded bits using Euclidean division.
    This works for negative products too. -/
theorem emod_double (n : Int) {d : Int} (hd : 0 < d) :
    n % (d * 2) = n % d + d * (n / d % 2) := by
  have h₀ := Int.emod_nonneg n (by omega : d ≠ 0)
  have h₁ := Int.emod_lt_of_pos n hd
  apply ((Int.ediv_emod_unique (a := n) (b := d * 2)
    (q := n / d / 2) (r := n % d + d * (n / d % 2)) (by omega)).mpr ?_).2
  constructor
  · rw [Int.add_assoc, Int.mul_assoc, ← Int.mul_add, Int.emod_add_mul_ediv,
        Int.emod_add_mul_ediv]
  · rcases Int.emod_two_eq (n / d) with hz | ho
    · rw [hz, Int.mul_zero]
      omega
    · rw [ho, Int.mul_one]
      omega

/-- A single equality on the low s+1 bits detects ties rounded down to even. -/
theorem evenTie_lowBits (n : Int) {s : Nat} (hs : 0 < s) :
    evenTie n (2 ^ s) ↔ n % 2 ^ (s + 1) = 2 ^ (s - 1) := by
  have h₀ := Int.emod_nonneg n (Int.pow_ne_zero (m := s) (by decide : (2 : Int) ≠ 0))
  have hd := pow2_double hs
  have hp := pow2_pos s
  unfold evenTie
  rw [Int.pow_succ, emod_double n hp]
  rcases Int.emod_two_eq (n / 2 ^ s) with hz | ho
  · rw [hz, Int.mul_zero]
    omega
  · rw [ho, Int.mul_one]
    omega

/-- Inspect the low bits of an actual 64-bit two's complement product. -/
def maskedLow (p : BitVec 64) (k : Nat) : Int :=
  (p &&& BitVec.ofNat 64 (2 ^ k - 1)).toNat

theorem maskedLow_eq (n : Int) {k : Nat} (hk : k < 64) :
    maskedLow (BitVec.ofInt 64 n) k = n % 2 ^ k := by
  have h := Nat.pow_lt_pow_of_lt (by decide : 1 < 2) hk
  have hd : (2 : Int) ^ k ∣ 2 ^ 64 := by
    refine ⟨2 ^ (64 - k), ?_⟩
    rw [← Int.pow_add, Nat.add_sub_of_le (by omega : k ≤ 64)]
  unfold maskedLow
  rw [BitVec.toNat_and, BitVec.toNat_ofNat, Nat.mod_eq_of_lt (by omega : 2 ^ k - 1 < 2 ^ 64),
      Nat.and_two_pow_sub_one_eq_mod, BitVec.toNat_ofInt, Int.natCast_emod,
      Int.toNat_of_nonneg (Int.emod_nonneg _ (by decide)), Int.natCast_pow,
      Int.natCast_pow]
  exact Int.emod_emod_of_dvd n hd

/-- Equality to a power of two after masking the product. -/
theorem evenTie_mask (n : Int) {s : Nat} (hs : 0 < s) (hu : s ≤ 62) :
    evenTie n (2 ^ s) ↔ maskedLow (BitVec.ofInt 64 n) (s + 1) = 2 ^ (s - 1) := by
  rw [maskedLow_eq _ (by omega), evenTie_lowBits n hs]

inductive Mode
  | rnu
  | rne
  deriving DecidableEq, Repr

/-- Table 5, "vxrm encoding". Bit s-1 is the guard bit. For RNE also
    inspect the low s-1 bits and the retained bit at position s. -/
def roundoff (mode : Mode) (n : Int) (s : Nat) : Int :=
  if s = 0 then n else
  let q := n >>> s
  let guard := (n >>> (s - 1)) % 2 = 1
  let sticky := n % 2 ^ (s - 1) ≠ 0
  let retained := q % 2 ≠ 0
  if guard ∧ (mode = .rnu ∨ sticky ∨ retained) then q + 1 else q

theorem shift_as_ediv (n : Int) (s : Nat) : (n >>> s) = n / (2 ^ s) :=
  Int.shiftRight_eq_div_pow n s

theorem roundoff_eq (mode : Mode) (n : Int) (s : Nat) :
    roundoff mode n s = match mode with
      | .rnu => nearestUp n (2 ^ s)
      | .rne => nearestEven n (2 ^ s) := by
  by_cases hs : s = 0
  · subst s
    cases mode <;> simp [roundoff, nearestUp, nearestEven]
  have hh := pow2_pos (s - 1)
  have h₀ := Int.emod_nonneg n (by omega : (2 : Int) ^ (s - 1) ≠ 0)
  have h₁ := Int.emod_lt_of_pos n hh
  have hd := pow2_double (by omega : 0 < s)
  have hr : n % 2 ^ s = n % 2 ^ (s - 1) + 2 ^ (s - 1) * (n / 2 ^ (s - 1) % 2) := by
    rw [hd, emod_double n hh]
  unfold roundoff
  rw [ite_eq_right hs, shift_as_ediv, shift_as_ediv]
  rcases Int.emod_two_eq (n / 2 ^ (s - 1)) with hg | hg <;>
    simp only [hg, Int.mul_zero, Int.mul_one] at hr <;>
    cases mode <;> simp [hg, nearestUp_eq n (pow2_pos s), nearestEven] <;>
    repeat' first | split | omega

end Quantization
