import Quantization.Score
import Quantization.ArgMax
import Quantization.Linear.Bytes

/-!
# First-index maximum of a packed row of binary64 scores

Four packed comparisons cover every signed finite row, including
all-negative scores, subnormals and ties between signed zeros.
Each comparison checks many lanes at once using one guard bit per lane.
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

private def mask (n x : Nat) : Nat := x &&& stripe n (sign-1)

private theorem mask_succ (n x : Nat) :
    mask (n+1) x = magnitude (word x 0) + radix * mask n (x / radix) := by
  have lo : mask (n+1) x % radix = magnitude (word x 0) := by
    rw [mask, Nat.and_mod_two_pow, stripe_lo _ (by decide : sign-1 < radix),
      Nat.and_two_pow_sub_one_eq_mod]
    rfl
  have hi : mask (n+1) x / radix = mask n (x / radix) := by
    rw [mask, Nat.and_div_two_pow, stripe_hi _ (by decide : sign-1 < radix)]
    rfl
  rw [← lo, ← hi, Nat.mod_add_div]

/-- Every lane starts with a guard bit set. Subtracting a magnitude
cannot borrow from the next lane. The guard survives exactly when the
magnitude is no greater than the candidate threshold. -/
private def bounded (n x z : Nat) : Bool :=
  decide (((stripe n (sign+z) - mask n x) &&& stripe n sign) = stripe n sign)

private theorem guard_bit {x : Nat} (h : x < radix) :
    x &&& sign = sign ↔ sign ≤ x := by
  have lo : (x &&& sign) % sign = 0 := by
    rw [Nat.and_mod_two_pow, Nat.mod_self, Nat.and_zero]
  have hi : (x &&& sign) / sign = x / sign := by
    rw [Nat.and_div_two_pow, Nat.div_self (by decide), Nat.and_one_is_mod]
    exact Nat.mod_eq_of_lt (by unfold radix sign at *; omega)
  unfold radix sign at *
  omega

private theorem eq_digits (x y : Nat) :
    x = y ↔ x % radix = y % radix ∧ x / radix = y / radix := by
  unfold radix
  omega

private theorem bounded_step {n x z : Nat} (hz : z < sign) :
    bounded (n+1) x z = true ↔
      magnitude (word x 0) ≤ z ∧ bounded n (x/radix) z = true := by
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
  simp only [bounded, decide_eq_true_eq]
  rw [parts, eq_digits, Nat.and_mod_two_pow, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt small,
    stripe_lo _ (by decide : sign < radix), guard_bit small, Nat.and_div_two_pow,
    Nat.add_mul_div_left _ _ (by decide), Nat.div_eq_of_lt small, Nat.zero_add,
    stripe_hi _ (by decide : sign < radix)]
  omega

private theorem bounded_iff {n x z : Nat} (hz : z < sign) :
    bounded n x z = true ↔ ∀ i, i < n → magnitude (word x i) ≤ z := by
  induction n generalizing x with
  | zero =>
    simp [bounded, stripe]
  | succ n ih =>
    rw [bounded_step hz, ih]
    constructor
    · rintro ⟨h, hs⟩ (_|i) hi
      · exact h
      · rw [word_succ]
        exact hs _ (by omega)
    · intro h
      exact ⟨h 0 (by omega), fun i hi => by rw [← word_succ]; exact h _ (by omega)⟩

/-! ## Signed lanes

The 63 magnitude bits of a negative lane can be selected by expanding
its sign bit into a mask. For each signed key k we build two unsigned
ranks in [0, 2^63). They are max(k, 0) and (2^63 - 1) + min(k, 0).
Each rank can therefore use bit 63 as a guard for lane-wise comparisons.
-/

private def negative (bits : Nat) : Nat :=
  if bits < sign then 0 else magnitude bits

private def selector (n x : Nat) := ((x >>> 63) &&& stripe n 1) * (sign - 1)
private def negatives (n x : Nat) := x &&& selector n x

private theorem selector_succ (n x : Nat) :
    selector (n+1) x =
      word x 0 / sign * (sign-1) + radix * selector n (x/radix) := by
  have lo : ((x >>> 63) &&& stripe (n+1) 1) % radix = word x 0 / sign := by
    rw [Nat.and_mod_two_pow, stripe_lo _ (by decide : 1 < radix),
      Nat.and_one_is_mod, Nat.shiftRight_eq_div_pow, word]
    unfold radix sign
    simp only [Nat.mul_zero, Nat.shiftRight_zero]
    omega
  have hi : ((x >>> 63) &&& stripe (n+1) 1) / radix =
      ((x/radix) >>> 63) &&& stripe n 1 := by
    rw [Nat.and_div_two_pow, stripe_hi _ (by decide : 1 < radix),
      Nat.shiftRight_eq_div_pow, Nat.shiftRight_eq_div_pow, Nat.div_div_eq_div_mul,
      Nat.div_div_eq_div_mul, Nat.mul_comm (2^63)]
  unfold selector
  rw [← lo, ← hi, ← Nat.mul_assoc, ← Nat.add_mul, Nat.mod_add_div]

private theorem negatives_succ (n x : Nat) :
    negatives (n+1) x = negative (word x 0) + radix * negatives n (x/radix) := by
  have hs : word x 0 / sign * (sign-1) < radix := by
    have h := word_lt x 0
    unfold sign radix at *
    omega
  have lo : negatives (n+1) x % radix = negative (word x 0) := by
    rw [negatives, Nat.and_mod_two_pow, selector_succ, Nat.add_mul_mod_self_left,
      Nat.mod_eq_of_lt hs, show x % radix = word x 0 by rfl, negative]
    split
    · rename_i h
      rw [Nat.div_eq_of_lt h, Nat.zero_mul, Nat.and_zero]
    · have h : word x 0 / sign = 1 := by
        have h := word_lt x 0
        unfold sign radix at *
        omega
      rw [h, Nat.one_mul, Nat.and_two_pow_sub_one_eq_mod]
      rfl
  have hi : negatives (n+1) x / radix = negatives n (x/radix) := by
    rw [negatives, Nat.and_div_two_pow, selector_succ, Nat.add_mul_div_left _ _ (by decide),
      Nat.div_eq_of_lt hs, Nat.zero_add]
    rfl
  rw [← lo, ← hi, Nat.mod_add_div]

private def base (neg : Bool) (n x : Nat) :=
  if neg then stripe n (sign-1) else mask n x

private def laneBase (neg : Bool) (bits : Nat) :=
  if neg then sign-1 else magnitude bits

private theorem base_succ (neg : Bool) (n x : Nat) :
    base neg (n+1) x = laneBase neg (word x 0) + radix * base neg n (x/radix) := by
  cases neg
  · exact mask_succ _ _
  · exact stripe_succ _ _

private theorem negative_le (neg : Bool) (bits : Nat) :
    negative bits ≤ laneBase neg bits := by
  have h : magnitude bits < sign := Nat.mod_lt _ (by decide)
  unfold negative laneBase
  split <;> split <;> omega

private theorem negatives_le (neg : Bool) (n x : Nat) :
    negatives n x ≤ base neg n x := by
  induction n generalizing x with
  | zero => simp [negatives, selector, stripe]
  | succ n ih =>
    rw [negatives_succ, base_succ]
    exact Nat.add_le_add (negative_le _ _) (Nat.mul_le_mul_left _ (ih _))

private def rank (neg : Bool) (bits : Nat) := laneBase neg bits - negative bits
private def ranks (neg : Bool) (n x : Nat) := base neg n x - negatives n x

private theorem rank_lt (neg : Bool) (bits : Nat) : rank neg bits < sign := by
  have h : magnitude bits < sign := Nat.mod_lt _ (by decide)
  unfold rank laneBase sign at *
  split <;> omega

private theorem ranks_succ (neg : Bool) (n x : Nat) :
    ranks neg (n+1) x = rank neg (word x 0) + radix * ranks neg n (x/radix) := by
  have h₀ := negative_le neg (word x 0)
  have h₁ := negatives_le neg n (x/radix)
  rw [ranks, negatives_succ, base_succ, rank, ranks]
  unfold radix at *
  omega

private theorem ranks_word (neg : Bool) {n x i : Nat} (hi : i < n) :
    magnitude (word (ranks neg n x) i) = rank neg (word x i) := by
  induction n generalizing x i with
  | zero => omega
  | succ n ih =>
    have hs := rank_lt neg (word x 0)
    have h : rank neg (word x 0) < radix := Nat.lt_trans hs (by decide)
    rw [ranks_succ]
    cases i with
    | zero =>
      rw [word, Nat.mul_zero, Nat.shiftRight_zero, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt h,
        magnitude, Nat.mod_eq_of_lt hs]
    | succ i =>
      rw [word_succ, Nat.add_mul_div_left _ _ (by decide), Nat.div_eq_of_lt h, Nat.zero_add,
        ih (by omega), word_succ]

private theorem rank_eq (bits : Nat) :
    (rank false bits : Int) = (if key bits ≤ 0 then 0 else key bits) ∧
    (rank true bits : Int) =
      (sign : Int) - 1 + (if key bits ≤ 0 then key bits else 0) := by
  have h : magnitude bits < sign := Nat.mod_lt _ (by decide)
  simp only [rank, laneBase, Bool.false_eq_true, ite_false, ite_true, negative, key]
  unfold sign at *
  split <;> split <;> omega

private theorem rank_le_iff (a b : Nat) :
    (rank false a ≤ rank false b ∧ rank true a ≤ rank true b) ↔ key a ≤ key b := by
  have ha := rank_eq a
  have hb := rank_eq b
  split at ha <;> split at hb <;> omega

/-- Use the negative rank for a nonpositive winner, the positive rank otherwise.
A strict comparison in that rank alone resolves all earlier ties. -/
private def side (w : Nat) : Bool := decide (key w ≤ 0)

private theorem rank_pos (w : Nat) (hw : finite w) : 0 < rank (side w) w := by
  have he := rank_eq w
  have hm : magnitude w < sign - 1 := Nat.lt_trans hw.2 (by decide)
  unfold side
  split at he
  · rename_i h
    rw [decide_eq_true h]
    unfold key at *
    split at * <;> omega
  · rename_i h
    rw [decide_eq_false h]
    omega

private theorem rank_strict_iff (a b : Nat) :
    rank (side b) a < rank (side b) b ↔ key a < key b := by
  have ha := rank_eq a
  have hb := rank_eq b
  unfold side
  split at hb
  · rename_i h
    rw [decide_eq_true h]
    split at ha <;> omega
  · rename_i h
    rw [decide_eq_false h]
    split at ha <;> omega

private theorem all_finite (n x : Nat) :
    bounded n x (limit-1) = true ↔ ∀ i < n, finite (word x i) := by
  rw [bounded_iff (by decide)]
  constructor
  · exact fun h i hi => ⟨word_lt _ _, by have := h i hi; unfold limit bin at *; omega⟩
  · exact fun h i hi => by have := (h i hi).2; omega

private theorem all_rank (neg : Bool) (n x : Nat) {z : Nat} (hz : z < sign) :
    bounded n (ranks neg n x) z = true ↔ ∀ i < n, rank neg (word x i) ≤ z := by
  rw [bounded_iff hz]
  exact forall_congr' fun _ => forall_congr' fun hi => by rw [ranks_word neg hi]

private theorem earlier_rank (p x w : Nat) (hw : finite w) :
    bounded p (ranks (side w) p x) (rank (side w) w - 1) = true ↔
    ∀ i < p, key (word x i) < key w := by
  have pos := rank_pos w hw
  rw [all_rank _ _ _ (by have := rank_lt (side w) w; omega)]
  exact forall_congr' fun i => forall_congr' fun _ => by rw [← rank_strict_iff]; omega

/-- First finite maximum on exactly n words. An earlier index must
be strictly smaller. Later ties are permitted. -/
def First (n x p : Nat) : Prop :=
  p < n ∧ ∀ i, i < n → finite (word x i) ∧
    decode (word x i) ≤ decode (word x p) ∧
    (i < p → decode (word x i) < decode (word x p))

/-- After checking p < n, four packed comparisons suffice. The first excludes
every nonfinite word, the next two compare all signed keys, and the last
handles ties. -/
private def packed (n x p : Nat) : Bool :=
  let w := word x p
  bounded n x (limit-1) &&
  bounded n (ranks false n x) (rank false w) &&
  bounded n (ranks true n x) (rank true w) &&
  bounded p (ranks (side w) p x) (rank (side w) w - 1)

/-- Decide the first finite maximum over the low n words. Row.check
separately enforces the exact width of each literal. -/
def accept (n x p : Nat) : Bool := decide (p < n) && packed n x p

theorem accept_iff {n x p : Nat} : accept n x p = true ↔ First n x p := by
  simp only [accept, packed, First, Bool.and_eq_true, decide_eq_true_eq, all_finite,
    all_rank _ _ _ (rank_lt _ _), decode_le_iff, decode_lt_iff]
  constructor
  · rintro ⟨hp, ⟨⟨hf, ha⟩, hb⟩, hs⟩
    rw [earlier_rank _ _ _ (hf _ hp)] at hs
    exact ⟨hp, fun i hi => ⟨hf _ hi, (rank_le_iff _ _).mp ⟨ha _ hi, hb _ hi⟩, hs i⟩⟩
  · rintro ⟨hp, h⟩
    have hc (i) (hi : i < n) := (rank_le_iff _ _).mpr (h i hi).2.1
    rw [earlier_rank _ _ _ (h _ hp).1]
    exact ⟨hp, ⟨⟨fun i hi => (h i hi).1, fun i hi => (hc i hi).1⟩, fun i hi => (hc i hi).2⟩,
      fun i hi => (h i (by omega)).2.2 hi⟩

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
