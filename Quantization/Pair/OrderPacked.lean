import Quantization.Pair.OrderDual

/-!
# Parallel row compatibility checks for kernel replay

Each signed byte b occupies a ten-bit digit with value b + 128. Its
high two bits are ignored. A row fits in one Nat. Two guard-bit tests
simultaneously check all lower and upper bounds without a carry between
digits. The result refers to the original signed row-major ByteArray.
-/

namespace Quantization.Order.SIMD

open Assignment Pair

abbrev radix : Nat := 2^10
abbrev guard : Nat := 2^9

def digit (x i : Nat) := (x >>> (10*i)) % 256
def value (x i : Nat) := (digit x i : Int) - 128

theorem digit_lt (x i : Nat) : digit x i < 256 := Nat.mod_lt _ (by decide)

theorem digit_succ (x i : Nat) : digit x (i+1) = digit (x / radix) i := by
  rw [digit, Nat.mul_succ, Nat.add_comm, Nat.shiftRight_add, Nat.shiftRight_eq_div_pow x]
  rfl

private def stripe (n v : Nat) := ((1 <<< (10*n)) - 1) / (radix-1) * v

private def ones : Nat → Nat
  | 0 => 0
  | n+1 => 1 + radix * ones n

private theorem stripe_eq (n v : Nat) : stripe n v = ones n * v := by
  unfold stripe
  congr 1
  apply Nat.div_eq_of_eq_mul_left (by decide)
  rw [Nat.one_shiftLeft]
  induction n with
  | zero => rfl
  | succ n ih =>
    rw [Nat.mul_succ, Nat.pow_add, ones, Nat.add_mul, Nat.one_mul, Nat.mul_assoc, ← ih]
    have := Nat.pow_pos (n := 10*n) (by decide : 0 < 2)
    unfold radix
    omega

private theorem stripe_succ (n v : Nat) : stripe (n+1) v = v + radix * stripe n v := by
  rw [stripe_eq, ones, Nat.add_mul, Nat.one_mul, Nat.mul_assoc, ← stripe_eq]

private theorem stripe_lo (n : Nat) {v : Nat} (hv : v < radix) :
    stripe (n+1) v % radix = v := by
  rw [stripe_succ, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hv]

private theorem stripe_hi (n : Nat) {v : Nat} (hv : v < radix) :
    stripe (n+1) v / radix = stripe n v := by
  rw [stripe_succ, Nat.add_mul_div_left _ _ (by decide), Nat.div_eq_of_lt hv, Nat.zero_add]

private def mask (n x : Nat) := x &&& stripe n (2^8-1)

private theorem mask_succ (n x : Nat) :
    mask (n+1) x = digit x 0 + radix * mask n (x / radix) := by
  have lo : mask (n+1) x % radix = digit x 0 := by
    rw [mask, Nat.and_mod_two_pow, stripe_lo _ (by decide : 2^8-1 < radix),
      Nat.and_two_pow_sub_one_eq_mod]
    change x % 1024 % 256 = x % 256
    omega
  have hi : mask (n+1) x / radix = mask n (x / radix) := by
    rw [mask, Nat.and_div_two_pow, stripe_hi _ (by decide : 2^8-1 < radix)]
    rfl
  rw [← lo, ← hi, Nat.mod_add_div]

private theorem guard_eq {x : Nat} (h : x < radix) :
    x &&& guard = 512 * (x / guard) := by
  have lo : (x &&& guard) % guard = 0 := by
    rw [Nat.and_mod_two_pow, Nat.mod_self, Nat.and_zero]
  have hi : (x &&& guard) / guard = x / guard := by
    rw [Nat.and_div_two_pow, Nat.div_self (by decide), Nat.and_one_is_mod]
    exact Nat.mod_eq_of_lt (by unfold radix guard at *; omega)
  unfold guard at *
  omega

private theorem eq_digits (x y : Nat) :
    x = y ↔ x % radix = y % radix ∧ x / radix = y / radix := by
  unfold radix
  omega

private def flags (n x y z t : Nat) : Bool :=
  decide (((mask n x + mask n y + stripe n z) &&& stripe n guard) = stripe n t)

private theorem flags_step {n x y z t : Nat} (hz : z < guard) (ht : t ≤ guard) :
    flags (n+1) x y z t = true ↔
    512 * ((digit x 0 + digit y 0 + z) / guard) = t ∧
      flags n (x/radix) (y/radix) z t = true := by
  have parts : mask (n+1) x + mask (n+1) y + stripe (n+1) z =
      digit x 0 + digit y 0 + z + radix * (mask n (x/radix) + mask n (y/radix) + stripe n z) := by
    rw [mask_succ, mask_succ, stripe_succ]
    unfold radix
    omega
  have small : digit x 0 + digit y 0 + z < radix := by
    have := digit_lt x 0
    have := digit_lt y 0
    unfold guard radix at *
    omega
  have small' : t < radix := by unfold guard radix at *; omega
  simp only [flags, decide_eq_true_eq]
  rw [parts, eq_digits, Nat.and_mod_two_pow, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt small,
    stripe_lo _ (by decide : guard < radix), stripe_lo _ small', guard_eq small, Nat.and_div_two_pow,
    Nat.add_mul_div_left _ _ (by decide), Nat.div_eq_of_lt small, Nat.zero_add,
    stripe_hi _ (by decide : guard < radix), stripe_hi _ small']

/-- Encoded sums lie in [0,510]. Adding 384 sets the guard iff
the sum is ≥128. Adding 127 leaves it clear iff the sum is ≤384. -/
def compatible (n x y : Nat) : Bool :=
  flags n x y 384 guard && flags n x y 127 0

theorem compatible_iff {n x y : Nat} :
    compatible n x y = true ↔ ∀ j < n, Safe (value x j) (value y j) := by
  induction n generalizing x y with
  | zero => simp [compatible, flags, stripe]
  | succ n ih =>
    have step : compatible (n+1) x y = true ↔
        Safe (value x 0) (value y 0) ∧ compatible n (x/radix) (y/radix) = true := by
      simp only [compatible, Bool.and_eq_true, flags_step (by decide : 384 < guard) (Nat.le_refl _),
        flags_step (by decide : 127 < guard) (Nat.zero_le _), Safe, value]
      have := digit_lt x 0
      have := digit_lt y 0
      unfold guard
      constructor
      · rintro ⟨⟨lo, a⟩, hi, b⟩
        exact ⟨by omega, a, b⟩
      · rintro ⟨bounds, a, b⟩
        exact ⟨⟨by omega, a⟩, by omega, b⟩
    rw [step, ih]
    constructor
    · rintro ⟨h, hs⟩ (_|j) hj
      · exact h
      · simp only [value, digit_succ]
        exact hs _ (by omega)
    · intro h
      refine ⟨h 0 (by omega), fun j hj => ?_⟩
      simpa only [value, digit_succ] using h (j+1) (by omega)

/-! ## Recovering signed bytes -/

def unpack (m n : Nat) (rows : Nat → Nat) : ByteArray :=
  ⟨(Array.range (2*m*n)).map fun t =>
    (Int8.ofInt (value (rows (t/n)) (t%n))).toUInt8⟩

variable {m n i j : Nat} {rows : Nat → Nat}

theorem unpack_size : (unpack m n rows).size = 2*m*n := by
  simp [unpack, ByteArray.size]

theorem unpack_weight (hi : i < 2*m) (hj : j < n) :
    weight (unpack m n rows) n i j = value (rows i) j := by
  rw [weight_eq unpack_size hi hj, ByteArray.getElem_eq_getElem_data]
  have offset : (i*n+j)/n = i := by
    rw [Nat.add_comm, Nat.add_mul_div_right _ _ (by omega), Nat.div_eq_of_lt hj, Nat.zero_add]
  have rem : (i*n+j)%n = j := by
    rw [Nat.mul_comm i n, Nat.mul_add_mod, Nat.mod_eq_of_lt hj]
  simp only [unpack, Array.getElem_map, Array.getElem_range, offset, rem,
    Int8.toInt8_toUInt8, Int8.toInt_ofInt]
  have := digit_lt (rows i) j
  change (value (rows i) j).bmod 256 = _
  unfold value
  exact Int.bmod_eq_of_le (by omega) (by omega)

theorem packed_safe (hi : i < 2*m) (hj : j < 2*m) :
    compatible n (rows i) (rows j) = true ↔ SafeAt (unpack m n rows) n i j := by
  rw [compatible_iff, SafeAt]
  apply forall_congr'
  intro t
  apply forall_congr'
  intro ht
  rw [unpack_weight hi ht, unpack_weight hj ht]

end Quantization.Order.SIMD
