import Quantization.Score
import Quantization.ArgMax
import Quantization.Linear.Bytes

/-!
# First-index maximum of a packed row of binary64 scores

A sufficient packed test handles rows whose positive winner dominates all
magnitudes. Every other case uses the signed key, including all-negative
rows and ties between zeros of opposite sign. The disjunction is exact.
-/

namespace Quantization.Score

abbrev radix : Nat := 2^64

/-- The i-th 64-bit word in a little-endian buffer. -/
def word (x i : Nat) : Nat := (x >>> (64*i)) % radix

theorem word_lt (x i : Nat) : word x i < radix := Nat.mod_lt _ (by decide)

theorem word_bytes (data : ByteArray) {i : Nat} (hi : 8*i+8 ≤ data.size) :
    word (Linear.Radix.readLE data 0 data.size) i = Linear.Radix.readLE data (8*i) 8 := by
  rw [word, show 64*i = 8*(8*i) by omega]
  exact Linear.Radix.readLE_slice data hi

theorem word_succ (x i : Nat) : word x (i+1) = word (x/radix) i := by
  rw [word, Nat.mul_succ, Nat.add_comm, Nat.shiftRight_add, Nat.shiftRight_eq_div_pow x]
  rfl

/-- Pack n copies of one 64-bit constant. -/
private def stripe (n v : Nat) := ((1 <<< (64*n)) - 1) / (radix-1) * v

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
    have := Nat.pow_pos (n := 64*n) (by decide : 0 < 2)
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

private theorem and_hi (x y : Nat) : (x &&& y) / radix = x / radix &&& y / radix := by
  unfold radix
  rw [← Nat.shiftRight_eq_div_pow, Nat.shiftRight_and_distrib,
    Nat.shiftRight_eq_div_pow, Nat.shiftRight_eq_div_pow]

private def mask (n x : Nat) : Nat := x &&& stripe n (sign-1)

private theorem mask_succ (n x : Nat) :
    mask (n+1) x = magnitude (word x 0) + radix * mask n (x / radix) := by
  have lo : mask (n+1) x % radix = magnitude (word x 0) := by
    rw [mask, Nat.and_mod_two_pow, stripe_lo _ (by decide : sign-1 < radix),
      Nat.and_two_pow_sub_one_eq_mod]
    rfl
  have hi : mask (n+1) x / radix = mask n (x / radix) := by
    rw [mask, and_hi, stripe_hi _ (by decide : sign-1 < radix)]
    rfl
  rw [← lo, ← hi, Nat.mod_add_div]

/-- Every lane starts with a guard bit set. Subtracting a magnitude
cannot borrow from the next lane. The guard survives exactly when the
magnitude is no greater than the candidate threshold. -/
private def bounded (n x z : Nat) : Bool :=
  decide (((stripe n (sign+z) - mask n x) &&& stripe n sign) = stripe n sign)

private theorem bounded_sound {n x z : Nat} (hz : z < sign)
    (h : bounded n x z = true) {i : Nat} (hi : i < n) : magnitude (word x i) ≤ z := by
  unfold bounded at h
  replace h := of_decide_eq_true h
  induction n generalizing x i with
  | zero => omega
  | succ n ih =>
    have mx : magnitude (word x 0) < sign := Nat.mod_lt _ (by decide)
    have mt : mask n (x/radix) ≤ stripe n (sign+z) := by
      apply Nat.le_trans (Nat.and_le_right (n := x/radix))
      unfold stripe
      exact Nat.mul_le_mul_left _ (by omega)
    have parts : stripe (n+1) (sign+z) - mask (n+1) x =
        (sign+z - magnitude (word x 0)) + radix * (stripe n (sign+z) - mask n (x/radix)) := by
      rw [stripe_succ, mask_succ]
      unfold radix at mt ⊢
      omega
    have small : sign+z - magnitude (word x 0) < radix := by unfold radix sign at *; omega
    rw [parts] at h
    cases i with
    | zero =>
      have lo := congrArg (· % radix) h
      simp only [Nat.and_mod_two_pow, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt small,
        stripe_lo _ (by decide : sign < radix)] at lo
      have := Nat.and_le_left (n := sign+z - magnitude (word x 0)) (m := sign)
      omega
    | succ i =>
      have tail := congrArg (· / radix) h
      rw [and_hi, Nat.add_mul_div_left _ _ (by decide), Nat.div_eq_of_lt small, Nat.zero_add,
        stripe_hi _ (by decide : sign < radix)] at tail
      rw [word_succ]
      exact ih (by omega) tail

/-- First finite maximum on exactly n words. An earlier index must
be strictly smaller. Later ties are permitted. -/
def First (n x p : Nat) : Prop :=
  p < n ∧ ∀ i, i < n → finite (word x i) ∧
    decode (word x i) ≤ decode (word x p) ∧
    (i < p → decode (word x i) < decode (word x p))

/-- A positive winner and lower absolute magnitudes at all earlier
positions suffice. A later value may tie in magnitude. -/
def packed (n x p : Nat) : Bool :=
  let w := word x p
  decide (0 < w ∧ w < limit) && bounded n x w && bounded p x (w-1)

private theorem key_le (bits : Nat) : key bits ≤ (magnitude bits : Int) := by
  unfold key
  split <;> omega

theorem packed_sound {n x p : Nat} (hp : p < n) (h : packed n x p = true) : First n x p := by
  simp only [packed, Bool.and_eq_true, decide_eq_true_eq] at h
  obtain ⟨⟨⟨pos, small⟩, full⟩, early⟩ := h
  have low : word x p < sign := Nat.lt_trans small (by decide : limit < sign)
  have exactKey : key (word x p) = (word x p : Int) := by
    rw [key, ite_eq_left low, magnitude, Nat.mod_eq_of_lt low]
  refine ⟨hp, fun i hi => ?_⟩
  have mag := bounded_sound low full hi
  have hk := key_le (word x i)
  rw [decode_le_iff, decode_lt_iff, exactKey]
  refine ⟨⟨word_lt x i, by omega⟩, by omega, fun earlier => ?_⟩
  have pre := bounded_sound (by omega : word x p - 1 < sign) early earlier
  omega

/-- A complete signed-key comparison, including negative winners and both zeros. -/
def scalar (n x p : Nat) : Bool :=
  (List.range n).all fun i =>
    decide (finite (word x i) ∧ key (word x i) ≤ key (word x p) ∧
      (i < p → key (word x i) < key (word x p)))

def accept (n x p : Nat) : Bool :=
  decide (p < n) && (packed n x p || scalar n x p)

theorem accept_iff {n x p : Nat} : accept n x p = true ↔ First n x p := by
  simp only [accept, Bool.and_eq_true, Bool.or_eq_true, decide_eq_true_eq, scalar,
    List.all_eq_true, List.mem_range, ← decode_le_iff, ← decode_lt_iff]
  exact ⟨fun ⟨hp, h⟩ => h.elim (packed_sound hp) (fun hs => ⟨hp, hs⟩),
    fun ⟨hp, h⟩ => ⟨hp, .inr h⟩⟩

/-- The saved index is the result of the library's first-index ArgMax
on the exact decoded integers. -/
theorem First.argmax {n x p : Nat} (h : First (n+1) x p) :
    (ArgMax.first (fun i : Fin (n+1) => decode (word x i.val))).val = p := by
  let f (i : Fin (n+1)) := decode (word x i.val)
  let j : Fin (n+1) := ⟨p, h.1⟩
  let w := ArgMax.first f
  have hj : f j ≤ f w ∧ (j < w → f j < f w) := ArgMax.first_spec f j
  have hw : f w ≤ f j ∧ (w < j → f w < f j) := (h.2 w.val w.isLt).2
  change w.val = j.val
  omega

/-! ## Little-endian byte semantics for row literals -/

open Linear.Radix

/-- Expand a row literal to exactly 8n bytes, including leading zero bytes
in its most significant word. -/
def rowBytes (n x : Nat) : ByteArray :=
  ⟨Array.ofFn fun i : Fin (8*n) => UInt8.ofNat (byte x i.val)⟩

@[simp] theorem rowBytes_size (n x : Nat) : (rowBytes n x).size = 8*n := by
  simp [rowBytes, ByteArray.size]

theorem rowBytes_get (n x i : Nat) (hi : i < (rowBytes n x).size) :
    ((rowBytes n x).get i hi).toNat = byte x i := by
  change i < (Array.ofFn fun j : Fin (8*n) => UInt8.ofNat (byte x j.val)).size at hi
  change ((Array.ofFn fun j : Fin (8*n) => UInt8.ofNat (byte x j.val))[i]'hi).toNat = _
  rw [Array.getElem_ofFn]
  change byte x i % 256 = byte x i
  exact Nat.mod_mod _ _

theorem read_rowBytes {n x : Nat} (hx : x < 1 <<< (64*n)) :
    readLE (rowBytes n x) 0 (rowBytes n x).size = x := by
  have ⟨small, content⟩ := readLE_spec (rowBytes n x) 0 (rowBytes n x).size (by omega)
  apply eq_of_bytes small
  · rw [rowBytes_size, ← Nat.mul_assoc, ← Nat.one_shiftLeft]
    exact hx
  · intro i hi
    rw [content i hi, rowBytes_get, Nat.zero_add]

theorem word_of_bytes {n x i : Nat} (hx : x < 1 <<< (64*n)) (hi : i < n) :
    readLE (rowBytes n x) (8*i) 8 = word x i := by
  rw [← word_bytes (rowBytes n x) (by rw [rowBytes_size]; omega), read_rowBytes hx]

/-- Compare exact scaled integers obtained by decoding eight bytes at a time. -/
def byteWinner (n : Nat) (data : ByteArray) : Nat :=
  (ArgMax.first fun i : Fin (n+1) => decode (readLE data (8*i.val) 8)).val

theorem First.byteWinner_eq {n x p : Nat} (h : First (n+1) x p) (hx : x < 1 <<< (64*(n+1))) :
    byteWinner n (rowBytes (n+1) x) = p := by
  have hrow : (fun i : Fin (n+1) => decode (readLE (rowBytes (n+1) x) (8*i.val) 8)) =
      fun i => decode (word x i.val) := by
    funext i
    rw [word_of_bytes hx i.isLt]
  rw [byteWinner, hrow]
  exact h.argmax

end Quantization.Score
