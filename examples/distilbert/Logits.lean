import Quantization.Pair.Head
import Quantization.Linear.Bytes

/-!
# Binary classifiers from stored binary32 logits

A score buffer has one little-endian array per class. Row i lives at
byte offset 4*i in each. Predictions and labels also use one 32-bit
word per row, each 0 or 1. This lets the proof check the *entire*
validation split using a small number of packed integer operations.
-/

namespace SST2
open Quantization hiding half
open Quantization.Linear.Radix

theorem read_word (data : ByteArray) {i : Nat} (hi : 4*i+4 ≤ data.size) :
    digit (readLE data 0 data.size) i = readLE data (4*i) 4 := by
  rw [digit, show 32*i = 8*(4*i) by omega]
  exact readLE_slice data hi

/-- Non-negative finite values in units of the smallest subnormal, 2^(-149). -/
def units (a : Nat) :=
  if a < 2^23 then a else (2^23 + a % 2^23) * 2^(a / 2^23 - 1)

theorem decode_eq (x : Nat) :
    Head.decode32 x =
      if x < half then (units (x % half) : Int) else -(units (x % half) : Int) := by
  unfold Head.decode32 units half
  dsimp only
  rw [Nat.shiftLeft_eq]
  by_cases h : x % 2^31 < 2^23
  · rw [ite_eq_left (Nat.div_eq_of_lt h), ite_eq_left h, Nat.mod_eq_of_lt h]
  · rw [ite_eq_right (show x % 2^31 / 2^23 ≠ 0 by omega), ite_eq_right h]

theorem increasing {a b : Nat} (h : a < b) : units a < units b := by
  unfold units
  by_cases ha : a < 2^23
  · rw [ite_eq_left ha]
    split
    · exact h
    · exact Nat.lt_of_lt_of_le (Nat.lt_of_lt_of_le ha (Nat.le_add_right _ _))
        (Nat.le_mul_of_pos_right _ (Nat.pow_pos (by decide)))
  rw [ite_eq_right ha, ite_eq_right (by omega : ¬ b < 2^23)]
  by_cases e : a / 2^23 = b / 2^23
  · rw [e]
    exact Nat.mul_lt_mul_of_pos_right (by omega) (Nat.pow_pos (by decide))
  have step : a / 2^23 ≤ b / 2^23 - 1 :=
    by have := Nat.div_le_div_right (c := 2^23) (Nat.le_of_lt h); omega
  calc
    _ < 2^23 * 2 * 2^(a / 2^23 - 1) :=
      Nat.mul_lt_mul_of_pos_right (by omega) (Nat.pow_pos (by decide))
    _ = 2^23 * 2^(a / 2^23) := by
      rw [Nat.mul_assoc, ← Nat.pow_succ', show (a / 2^23 - 1 : Nat).succ = a / 2^23 by omega]
    _ ≤ _ := Nat.mul_le_mul (Nat.le_add_right _ _) (Nat.pow_le_pow_right (by decide) step)

private theorem lt_iff (a b : Nat) : units a < units b ↔ a < b := by
  refine ⟨fun h => ?_, increasing⟩
  rcases Nat.lt_trichotomy a b with hlt|he|hgt
  · exact hlt
  · simp [he] at h
  · have := increasing hgt
    omega

private theorem zero_iff (m : Nat) : units m = 0 ↔ m = 0 := by
  have := lt_iff 0 m
  rw [show units 0 = 0 by rfl] at this
  omega

/- One unsigned comparison per word. The high bit absorbs any borrow, so
subtraction cannot influence a neighboring row. -/
private theorem rep_one {i n : Nat} (hi : i < n) : digit (rep n) i = 1 := by
  simpa using digit_rep (by decide : 1 < R) hi

private theorem rep_lt (n : Nat) {v : Nat} (hv : v < R) : rep n * v < stride n := by
  rw [rep_mul]
  exact poly_lt (fun _ _ => hv)

private theorem ones_lt (n : Nat) : rep n < stride n := by
  simpa using rep_lt n (by decide : 1 < R)

def signBits (n x : Nat) := (x >>> 31) &&& rep n
def magnitudes (n x : Nat) := x &&& (rep n * (half-1))
def cmp (n x y : Nat) := signBits n (rep n * half + y - x)

theorem signBits_digit {i n : Nat} (hi : i < n) (x : Nat) :
    digit (signBits n x) i = if digit x i < half then 0 else 1 := by
  rw [signBits, digit_and, rep_one hi, Nat.and_one_is_mod, digit, ← Nat.shiftRight_add,
      Nat.add_comm 31, Nat.shiftRight_add, Nat.mod_mod_of_dvd _ (by decide : 2 ∣ R),
      Nat.shiftRight_eq_div_pow _ 31, ← Nat.mod_mul_right_div_self]
  unfold digit R half
  split <;> omega

theorem mag_digit {i n : Nat} (hi : i < n) (x : Nat) :
    digit (magnitudes n x) i = digit x i % half := by
  rw [magnitudes, digit_and, digit_rep (by decide : half-1 < R) hi,
    Nat.and_two_pow_sub_one_eq_mod]

theorem cmp_digit {x y i n : Nat} (hi : i < n) (hx : x < stride n) (hy : y < stride n)
    (smallX : ∀ j < n, digit x j < half) (smallY : ∀ j < n, digit y j < half) :
    digit (cmp n x y) i = if digit x i ≤ digit y i then 1 else 0 := by
  have sub : rep n * half + y - x = poly n fun j => half + digit y j - digit x j := by
    have h : rep n * half + y = poly n (fun j => half + digit y j - digit x j) + x := by
      conv => lhs; rw [rep_mul, poly_of_digit (d := digit y) hy (fun _ _ => rfl), ← poly_add]
      conv => rhs; rhs; rw [poly_of_digit (d := digit x) hx (fun _ _ => rfl)]
      rw [← poly_add]
      exact poly_congr fun j hj => (Nat.sub_add_cancel (by have := smallX j hj; omega)).symm
    rw [h, Nat.add_sub_cancel]
  have narrow : ∀ j < n, half + digit y j - digit x j < R := by
    intro j hj
    have := smallY j hj
    unfold R half at *
    omega
  rw [cmp, signBits_digit hi, sub, digit_poly narrow hi]
  have pos : 0 < half := by decide
  split <;> split <;> omega

private theorem mag_lt (n x : Nat) : magnitudes n x < stride n :=
  Nat.lt_of_le_of_lt Nat.and_le_right (rep_lt n (by decide))

private theorem mag_small (n x : Nat) : ∀ i < n, digit (magnitudes n x) i < half := by
  intro i hi
  rw [mag_digit hi]
  exact Nat.mod_lt _ (by decide)

private theorem digit_or (x y i : Nat) : digit (x ||| y) i = digit x i ||| digit y i := by
  simp only [digit, Nat.shiftRight_or_distrib, R, Nat.or_mod_two_pow]

/-- The largest finite magnitude is 0x7f7fffff. -/
def valid (n x : Nat) : Bool :=
  decide (x < stride n ∧ cmp n (magnitudes n x) (rep n * 0x7f7fffff) = rep n)

theorem valid_finite {n x i : Nat} (h : valid n x = true) (hi : i < n) :
    Head.finite32 (digit x i) := by
  have hlim : 0x7f7fffff < R := by decide
  have small : ∀ j < n, digit (rep n * 0x7f7fffff) j < half := by
    intro j hj
    rw [digit_rep hlim hj]
    decide
  have e := congrArg (fun z => digit z i) (of_decide_eq_true h).2
  rw [cmp_digit hi (mag_lt _ _) (rep_lt _ hlim) (mag_small _ _) small,
      digit_rep hlim hi, mag_digit hi, rep_one hi] at e
  refine ⟨Nat.mod_lt _ (by decide), ?_⟩
  unfold half at e
  split at e <;> omega

/-- Choose class 1 exactly on a strict improvement. The cross-sign case
also handles the two distinct encodings of zero. -/
def picks (n x y : Nat) :=
  let one := rep n
  let a := magnitudes n x
  let b := magnitudes n y
  let sx := signBits n x
  let sy := signBits n y
  let pos := (one ^^^ sx) &&& (one ^^^ sy) &&& (one ^^^ cmp n b a)
  let neg := sx &&& sy &&& (one ^^^ cmp n a b)
  let cross := sx &&& (one ^^^ sy) &&& (one ^^^ (cmp n a 0 &&& cmp n b 0))
  pos ||| neg ||| cross

private theorem zero_digit (i : Nat) : digit 0 i = 0 := by simp [digit]

private theorem cmp_zero {i n : Nat} (hi : i < n) (x : Nat) :
    digit (cmp n (magnitudes n x) 0) i = if digit x i % half ≤ 0 then 1 else 0 := by
  rw [cmp_digit hi (mag_lt _ _) (stride_pos _) (mag_small _ _)
    (fun j _ => by rw [zero_digit]; decide), zero_digit, mag_digit hi]

private theorem cmp_mag {i n : Nat} (hi : i < n) (x y : Nat) :
    digit (cmp n (magnitudes n x) (magnitudes n y)) i =
      if digit x i % half ≤ digit y i % half then 1 else 0 := by
  rw [cmp_digit hi (mag_lt _ _) (mag_lt _ _) (mag_small _ _) (mag_small _ _),
    mag_digit hi, mag_digit hi]

def scores (x y i : Nat) (k : Fin 2) :=
  Head.decode32 (digit (if k = 0 then x else y) i)

def predict (x y i : Nat) := (ArgMax.first (scores x y i)).val

private theorem binary (x y i : Nat) :
    predict x y i = if Head.decode32 (digit y i) ≤ Head.decode32 (digit x i) then 0 else 1 := by
  unfold predict
  rw [ArgMax.first, apply_ite Fin.val]
  rfl

theorem picks_correct (x y : Nat) {i n : Nat} (hi : i < n) :
    digit (picks n x y) i = predict x y i := by
  simp only [picks, digit_or, digit_xor, digit_and, rep_one hi, signBits_digit hi, cmp_zero hi,
    cmp_mag hi, binary, decode_eq]
  generalize digit x i = a
  generalize digit y i = b
  have := lt_iff (a % half) (b % half)
  have := lt_iff (b % half) (a % half)
  have := zero_iff (a % half)
  have := zero_iff (b % half)
  by_cases ha : a < half <;> by_cases hb : b < half <;>
    simp [ha, hb] <;> split <;> split
  all_goals first | rfl | omega | (split <;> first | rfl | omega)

/- Every prediction occupies one word. Reduction modulo 2^32 - 1 sums
the digits, which are bits. No popcount or floating-point oracle is needed. -/
private theorem count_rows (n : Nat) (p : Nat → Bool) :
    sumRows n 1 (fun i => (p i).toNat) 0 = (List.range n).countP p := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [sumRows_succ, ih, Nat.mul_one, Nat.add_zero, List.range_succ, List.countP_append,
      List.countP_singleton]
    cases p n <;> rfl

theorem count_bits {n x : Nat} (hn : n < R-1) (hw : x < stride n) {p : Nat → Bool}
    (h : ∀ i < n, digit x i = (p i).toNat) :
    x % (R-1) = (List.range n).countP p := by
  have fold := fold_rows n 1 (fun i => (p i).toNat)
  simp only [Nat.mul_one, show stride 1 = R by rfl] at fold
  rw [poly, poly, Nat.mul_zero, Nat.add_zero, count_rows] at fold
  rw [poly_of_digit hw h, fold, Nat.mod_eq_of_lt]
  exact Nat.lt_of_le_of_lt (Nat.le_trans List.countP_le_length (Nat.le_of_eq List.length_range)) hn

def Binary (n y : Nat) : Prop := y < stride n ∧ (y &&& rep n) = y

instance (n y : Nat) : Decidable (Binary n y) := by unfold Binary; infer_instance

theorem Binary.bound {n y i : Nat} (hy : Binary n y) (hi : i < n) : digit y i ≤ 1 := by
  have eq := congrArg (fun t => digit t i) hy.2
  rw [digit_and, rep_one hi] at eq
  exact eq ▸ Nat.and_le_right (n := digit y i)

private theorem diff_lt {n x y : Nat} (hx : x < stride n) (hy : y < stride n) :
    x ^^^ y < stride n := by
  simp only [stride, Nat.one_shiftLeft] at hx hy ⊢
  exact Nat.xor_lt_two_pow hx hy

private theorem xor_bit {x y : Nat} (hx : x ≤ 1) (hy : y ≤ 1) :
    x ^^^ y = (x != y).toNat := by
  have hx : x = 0 ∨ x = 1 := by omega
  have hy : y = 0 ∨ y = 1 := by omega
  rcases hx with rfl | rfl <;> rcases hy with rfl | rfl <;> rfl

private theorem and_bit (a b : Bool) : a.toNat &&& b.toNat = (a && b).toNat := by
  cases a <;> cases b <;> rfl

structure Output where
  neg : Nat
  pos : Nat
  pred : Nat

def Output.classify (o : Output) := predict o.neg o.pos

def Output.check (n : Nat) (o : Output) : Bool :=
  valid n o.neg && valid n o.pos && decide (Binary n o.pred ∧ o.pred = picks n o.neg o.pos)

structure Output.Exact (n : Nat) (o : Output) : Prop where
  binary : Binary n o.pred
  finite : ∀ i < n, Head.finite32 (digit o.neg i) ∧ Head.finite32 (digit o.pos i)
  first : ∀ i < n, digit o.pred i = o.classify i

theorem Output.accept {n : Nat} {o : Output} (h : o.check n = true) : o.Exact n := by
  simp only [Output.check, Bool.and_eq_true, decide_eq_true_eq] at h
  obtain ⟨⟨ha,hb⟩,hbin,he⟩ := h
  refine ⟨hbin, fun _ hi => ⟨valid_finite ha hi, valid_finite hb hi⟩, fun _ hi => ?_⟩
  rw [he, picks_correct _ _ hi]
  rfl

/-- Correct answers and binary decision changes for a pair of classifier runs. -/
structure Counts where
  before : Nat
  after : Nat
  changes : Nat
  lost : Nat
  gained : Nat
  deriving DecidableEq

def observed (n y : Nat) (a b : Output) : Counts :=
  let ids := List.range n
  let p := a.classify
  let q := b.classify
  ⟨n - ids.countP (fun i => p i != digit y i),
   n - ids.countP (fun i => q i != digit y i),
   ids.countP (fun i => p i != q i),
   ids.countP (fun i => p i != q i && q i != digit y i),
   ids.countP (fun i => p i != q i && p i != digit y i)⟩

def packed (n y p q : Nat) : Counts :=
  let e := p ^^^ y
  let f := q ^^^ y
  let d := p ^^^ q
  ⟨n - e % (R-1), n - f % (R-1), d % (R-1),
    (d &&& f) % (R-1), (d &&& e) % (R-1)⟩

structure Checked (n y : Nat) (a b : Output) (c : Counts) : Prop where
  labels : Binary n y
  left : a.Exact n
  right : b.Exact n
  exact : observed n y a b = c

theorem certify {n y : Nat} {a b : Output} {c : Counts} (hn : n < R-1)
    (hy : Binary n y) (ha : a.Exact n) (hb : b.Exact n) (h : packed n y a.pred b.pred = c) :
    Checked n y a b c := by
  refine ⟨hy, ha, hb, ?_⟩
  have e := diff_lt ha.binary.1 hy.1
  have f := diff_lt hb.binary.1 hy.1
  have d := diff_lt ha.binary.1 hb.binary.1
  have de : (a.pred ^^^ b.pred) &&& (a.pred ^^^ y) < stride n :=
    Nat.lt_of_le_of_lt Nat.and_le_left d
  have df : (a.pred ^^^ b.pred) &&& (b.pred ^^^ y) < stride n :=
    Nat.lt_of_le_of_lt Nat.and_le_left d
  rw [← h]
  unfold observed packed
  dsimp only
  congr 1
  · congr 1
    exact (count_bits hn e (fun i hi => by
      rw [digit_xor, xor_bit (ha.binary.bound hi) (hy.bound hi), ha.first i hi])).symm
  · congr 1
    exact (count_bits hn f (fun i hi => by
      rw [digit_xor, xor_bit (hb.binary.bound hi) (hy.bound hi), hb.first i hi])).symm
  · exact (count_bits hn d (fun i hi => by
      rw [digit_xor, xor_bit (ha.binary.bound hi) (hb.binary.bound hi),
        ha.first i hi, hb.first i hi])).symm
  · exact (count_bits hn df (fun i hi => by
      rw [digit_and, digit_xor, digit_xor, xor_bit (ha.binary.bound hi) (hb.binary.bound hi),
          xor_bit (hb.binary.bound hi) (hy.bound hi), and_bit, ha.first i hi, hb.first i hi])).symm
  · exact (count_bits hn de (fun i hi => by
      rw [digit_and, digit_xor, digit_xor, xor_bit (ha.binary.bound hi) (hb.binary.bound hi),
          xor_bit (ha.binary.bound hi) (hy.bound hi), and_bit, ha.first i hi, hb.first i hi])).symm

/-- Rows of the confusion matrix are true classes, columns are predictions. -/
structure Confusion where
  tn : Nat
  fp : Nat
  fn : Nat
  tp : Nat
  deriving DecidableEq

private def select (n x : Nat) (b : Bool) := if b then x else x ^^^ rep n

private theorem select_lt {n x : Nat} (hx : Binary n x) (b : Bool) :
    select n x b < stride n := by
  cases b
  · exact diff_lt hx.1 (ones_lt n)
  · exact hx.1

private theorem select_digit {n x i : Nat} (h : Binary n x) (hi : i < n) (b : Bool) :
    digit (select n x b) i = (digit x i == b.toNat).toNat := by
  have small := h.bound hi
  have bit : digit x i = 0 ∨ digit x i = 1 := by omega
  cases b <;> simp only [select, Bool.false_eq_true, ↓reduceIte, digit_xor, rep_one hi] <;>
    rcases bit with h | h <;> rw [h] <;> rfl

def cell (n y p : Nat) (truth chosen : Bool) :=
  (select n y truth &&& select n p chosen) % (R-1)

def confusion (n y p : Nat) : Confusion :=
  ⟨cell n y p false false, cell n y p false true, cell n y p true false, cell n y p true true⟩

def frequency (n y : Nat) (o : Output) (truth chosen : Bool) :=
  (List.range n).countP fun i => digit y i == truth.toNat && o.classify i == chosen.toNat

def matrix (n y : Nat) (o : Output) : Confusion :=
  ⟨frequency n y o false false, frequency n y o false true,
   frequency n y o true false, frequency n y o true true⟩

theorem certify_matrix {n y : Nat} {o : Output} {c : Confusion} (hn : n < R-1)
    (hy : Binary n y) (ho : o.Exact n) (hc : confusion n y o.pred = c) :
    matrix n y o = c := by
  have one (truth chosen : Bool) :
      cell n y o.pred truth chosen = frequency n y o truth chosen := by
    unfold cell frequency
    apply count_bits hn (Nat.lt_of_le_of_lt Nat.and_le_left (select_lt hy truth))
    intro i hi
    rw [digit_and, select_digit hy hi, select_digit ho.binary hi, and_bit, ho.first i hi]
  rw [← hc]
  simp only [matrix, confusion, one]

-- Exact ties prefer column zero, even if the bit patterns differ.
example : picks 1 0x80000000 0 = 0 := by decide +kernel
example : picks 1 0 0x80000000 = 0 := by decide +kernel
example : picks 1 0x80000001 0x80000000 = 1 := by decide +kernel
example : picks 1 0x80000002 0x80000001 = 1 := by decide +kernel
example : picks 1 0x00000001 0x00000002 = 1 := by decide +kernel
example : picks 1 0x80000000 0x00000001 = 1 := by decide +kernel
example : valid 1 0xff7fffff = true := by decide +kernel
example : valid 1 0x7f800000 = false := by decide +kernel
example : valid 1 0xff800000 = false := by decide +kernel
example : valid 1 0x7fc00000 = false := by decide +kernel
example : (Output.mk 0 1 0).check 1 = false := by decide +kernel
example : (Output.mk 0 1 1).check 1 = true := by decide +kernel

end SST2
