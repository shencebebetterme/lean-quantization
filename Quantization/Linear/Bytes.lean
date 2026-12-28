import Quantization.Linear.Radix

/-!
# Reading a literal in little-endian order

A balanced split avoids constructing a long chain of successively larger
naturals. The proof relates every decoded byte to its source index.
-/

namespace Quantization.Linear.Radix

def readLE (data : ByteArray) (base count : Nat) : Nat :=
  if zero : count = 0 then 0
  else if one : count = 1 then
    if h : base < data.size then data[base].toNat else 0
  else
    let left := count / 2
    readLE data base left + (readLE data (base + left) (count - left) <<< (8 * left))
termination_by count
decreasing_by all_goals omega

theorem slice (x low width : Nat) :
    (x >>> low) % 2^width = x % 2^(low+width) / 2^low := by
  rw [Nat.shiftRight_eq_div_pow, Nat.pow_add, Nat.mod_mul_right_div_self]

theorem take_slice (x : Nat) {low width bits : Nat} (h : low + width ≤ bits) :
    ((x % 2^bits) >>> low) % 2^width = (x >>> low) % 2^width := by
  rw [slice, Nat.mod_mod_of_dvd _ (Nat.pow_dvd_pow _ h), ← slice]

theorem take_lo {a b n i : Nat} (ha : a < 2^(8*n)) (hi : i < n) :
    byte (a + (b <<< (8*n))) i = byte a i := by
  rw [byte, show 256 = 2^8 by rfl, ← take_slice _ (bits := 8*n) (by omega),
      Nat.shiftLeft_eq, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt ha]
  rfl

theorem take_hi {a b n i : Nat} (ha : a < 2^(8*n)) (hi : n ≤ i) :
    byte (a + (b <<< (8*n))) i = byte b (i-n) := by
  rw [byte, show 8*i = 8*n + 8*(i-n) by omega, Nat.shiftRight_add,
      Nat.shiftRight_eq_div_pow _ (8*n), Nat.shiftLeft_eq, Nat.add_mul_div_right _ _ (Nat.pow_pos
      (by decide : 0 < 2)), Nat.div_eq_of_lt ha, Nat.zero_add]
  rfl

theorem join_lt {a b m n : Nat} (ha : a < 2^(8*m)) (hb : b < 2^(8*n)) :
    a + (b <<< (8*m)) < 2^(8*(m+n)) := by
  rw [Nat.shiftLeft_eq, Nat.mul_add, Nat.pow_add, Nat.mul_comm (2^(8*m))]
  have := Nat.mul_le_mul_right (2^(8*m)) (show b+1 ≤ 2^(8*n) from hb)
  rw [Nat.succ_mul] at this
  omega

theorem readLE_spec (data : ByteArray) (base count : Nat) (h : base + count ≤ data.size) :
    readLE data base count < 2^(8*count) ∧
    ∀ i, (hi : i < count) → byte (readLE data base count) i =
      (data.get (base+i) (by omega)).toNat := by
  induction count using Nat.strongRecOn generalizing base with
  | ind n ih =>
    rw [readLE]
    split
    · subst n
      simp
    · split
      · subst n
        have hb : base < data.size := by omega
        rw [dite_eq_left hb]
        refine ⟨UInt8.toNat_lt _, ?_⟩
        intro i hi
        have : i = 0 := by omega
        subst i
        rw [byte, Nat.mul_zero, Nat.shiftRight_zero, Nat.mod_eq_of_lt (UInt8.toNat_lt _)]
        rfl
      · dsimp only
        obtain ⟨ha, head⟩ := ih (n/2) (by omega) base (by omega)
        obtain ⟨hb, tail⟩ := ih (n - n/2) (by omega) (base + n/2) (by omega)
        refine ⟨?_, ?_⟩
        · simpa only [Nat.add_sub_of_le (show n/2 ≤ n by omega)] using join_lt ha hb
        · intro i hi
          by_cases small : i < n/2
          · exact (take_lo ha small).trans (head i small)
          · rw [take_hi ha (by omega), tail (i-n/2) (by omega)]
            congr 2
            omega

theorem byte_succ (x i : Nat) : byte x (i+1) = byte (x/256) i := by
  rw [byte, Nat.mul_succ, Nat.add_comm, Nat.shiftRight_add, Nat.shiftRight_eq_div_pow x]
  rfl

theorem eq_of_bytes {n x y : Nat} (hx : x < 2^(8*n)) (hy : y < 2^(8*n))
    (h : ∀ i < n, byte x i = byte y i) : x = y := by
  induction n generalizing x y with
  | zero => omega
  | succ n ih =>
    have head : x % 256 = y % 256 := by simpa [byte] using h 0 (by omega)
    rw [Nat.mul_succ, Nat.pow_add] at hx hy
    have tail : x / 256 = y / 256 := ih (by omega) (by omega) fun i hi => by
      rw [← byte_succ, ← byte_succ]
      exact h _ (by omega)
    omega

theorem readLE_slice (data : ByteArray) {i n : Nat} (hi : i + n ≤ data.size) :
    (readLE data 0 data.size >>> (8*i)) % 2^(8*n) = readLE data i n := by
  have ⟨small, bytes⟩ := readLE_spec data i n hi
  apply eq_of_bytes (Nat.mod_lt _ (Nat.pow_pos (by decide : 0 < 2))) small
  intro j hj
  rw [byte, show 256 = 2^8 by rfl, take_slice _ (by omega), ← Nat.shiftRight_add, ← Nat.mul_add,
      bytes j hj]
  have h := (readLE_spec data 0 data.size (by omega)).2 (i+j) (by omega)
  simpa only [byte, Nat.zero_add] using h

theorem readLE_digit (data : ByteArray) {j : Nat} (h : 4*j+4 ≤ data.size) :
    digit (readLE data 0 data.size) j = readLE data (4*j) 4 := by
  rw [digit, show 32*j = 8*(4*j) by omega]
  exact readLE_slice data h

end Quantization.Linear.Radix
