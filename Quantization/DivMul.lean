import Quantization.ArgMax

/-!
# Integer `Div(1, d) * x` versus `Div(x, d)`

ONNX signed integer division truncates toward zero. This is `Int.tdiv`,
not Lean's `/` on integers. The vector theorem is pointwise after applying
the ONNX broadcasting maps. Division by zero is outside our contract.
-/

namespace Quantization.DivMul

def original (x d : Int) := (1 : Int).tdiv d * x
def fused (x d : Int) := x.tdiv d

/-- Every nonzero divisor except ±1 annihilates the intermediate 1. -/
theorem reciprocal_zero {d : Int} (h : 1 < d.natAbs) : (1 : Int).tdiv d = 0 :=
  Int.tdiv_eq_zero_iff_natAbs_lt_or_eq_zero.mpr (.inl h)

/-- Necessary and sufficient condition for a changed output. -/
theorem mismatch_iff (x d : Int) (hd : d ≠ 0) :
    original x d ≠ fused x d ↔ 1 < d.natAbs ∧ d.natAbs ≤ x.natAbs := by
  unfold original fused
  by_cases h : 1 < d.natAbs
  · rw [reciprocal_zero h, Int.zero_mul, ne_comm]
    simp only [ne_eq, Int.tdiv_eq_zero_iff_natAbs_lt_or_eq_zero]
    omega
  rcases (show d = 1 ∨ d = -1 by omega) with rfl | rfl <;> simp

/-- A value-agnostic rewrite is legal for all mathematical x exactly for units. -/
theorem legal_for_all_iff (d : Int) (hd : d ≠ 0) :
    (∀ x, original x d = fused x d) ↔ d = 1 ∨ d = -1 := by
  constructor
  · intro h
    have := mt (mismatch_iff d d hd).mpr (fun ne => ne (h d))
    omega
  · rintro (rfl | rfl) x <;> simp [original, fused]

/-- ONNX permits either operand order at the Mul. -/
theorem reverse_mul (x d : Int) : x * (1 : Int).tdiv d = original x d := Int.mul_comm ..

def before {w : Nat} (x d : BitVec w) := ((1#w).sdiv d) * x
def after {w : Nat} (x d : BitVec w) := x.sdiv d

/-- Interpret a wrapped multiply of signed words. -/
private theorem asWord {w : Nat} (a b : BitVec w) :
    BitVec.ofInt w (a.toInt * b.toInt) = a * b := by
  rw [BitVec.ofInt_mul]
  simp

private theorem lift_one {w : Nat} (hw : 1 < w) (d : BitVec w) :
    ((1#w).sdiv d).toInt = (1 : Int).tdiv d.toInt := by
  have h : 1#w ≠ BitVec.intMin w := by
    rw [ne_eq, ← BitVec.toInt_inj, BitVec.toInt_one hw, BitVec.toInt_intMin_of_pos (by omega)]
    have hp : 0 ≤ (2 : Int) ^ (w - 1) := Int.pow_nonneg (by omega)
    omega
  rw [BitVec.toInt_sdiv_of_ne_or_ne _ _ (.inl h), BitVec.toInt_one hw]

/-- Signed words of any width ≥ 2. Exclude the single unrepresentable
quotient INT_MIN / -1. At every other input neither expression overflows. -/
theorem signed_iff {w : Nat} (hw : 1 < w) (x d : BitVec w) (hd : d.toInt ≠ 0)
    (ok : x ≠ BitVec.intMin w ∨ d ≠ -1#w) :
    before x d ≠ after x d ↔ 1 < d.toInt.natAbs ∧ d.toInt.natAbs ≤ x.toInt.natAbs := by
  rw [← mismatch_iff _ _ hd]
  have ha : (after x d).toInt = fused x.toInt d.toInt :=
    BitVec.toInt_sdiv_of_ne_or_ne _ _ ok
  have hb : before x d = BitVec.ofInt w (original x.toInt d.toInt) := by
    unfold before original
    rw [← lift_one hw, asWord]
  by_cases h : 1 < d.toInt.natAbs
  · have hz : original x.toInt d.toInt = 0 := by
      rw [original, reciprocal_zero h, Int.zero_mul]
    rw [hb, hz, ne_eq, ← BitVec.toInt_inj, ha]
    simp
  · have he := (legal_for_all_iff _ hd).mpr (by omega) x.toInt
    rw [hb, he, ← ha]
    simp


/-- Values in [-n,n). Map the two halves separately to count both signs. -/
def inputs (n : Nat) : List Int :=
  (List.range n).map (fun i : Nat => -((i : Int) + 1)) ++ (List.range n).map (fun i : Nat => (i : Int))

theorem mem_inputs (v : Int) (n : Nat) : v ∈ inputs n ↔ -(n : Int) ≤ v ∧ v < n := by
  simp only [inputs, List.mem_append, List.mem_map, List.mem_range]
  constructor
  · rintro (⟨i, h, rfl⟩ | ⟨i, h, rfl⟩) <;> omega
  · intro h
    by_cases h0 : v < 0
    · exact .inl ⟨(-v-1).toNat, by omega, by omega⟩
    · exact .inr ⟨v.toNat, by omega, by omega⟩

def count (n : Nat) (d : Int) : Nat :=
  (inputs n).countP fun x => decide (original x d ≠ fused x d)

/-- Count the two tails for any denominator. The endpoints have
different magnitudes because the signed range includes -n but excludes n. -/
theorem count_eq (n : Nat) (d : Int) (hd : d ≠ 0) :
    count n d =
      if 1 < d.natAbs then (n+1 - d.natAbs) + (n - d.natAbs) else 0 := by
  induction n with
  | zero =>
    simp [count, inputs]
    omega
  | succ n ih =>
    simp only [count, inputs, List.range_succ, List.map_append, List.countP_append,
      List.map_cons, List.map_nil, List.countP_cons, List.countP_nil] at *
    simp only [decide_eq_true_eq, mismatch_iff _ _ hd] at ih ⊢
    by_cases h : 1 < d.natAbs
    · simp only [h, ite_true, true_and] at ih ⊢
      split <;> split <;> omega
    · simp [h] at ih ⊢

def divisors (n : Nat) : List Int := (inputs n).filter (· != 0)
def mismatches (n : Nat) := ((divisors n).map (count n)).sum

theorem mem_divisors (v : Int) (n : Nat) :
    v ∈ divisors n ↔ (-(n : Int) ≤ v ∧ v < n) ∧ v ≠ 0 := by
  simp [divisors, mem_inputs]

/-- An exhaustive result over promoted signed-byte input pairs in an
INT32 or INT64 graph. No table, floating-point oracle or native evaluation. -/
theorem int8_sweep : (inputs 128).length * (divisors 128).length = 65280 ∧
    mismatches 128 = 32257 := by
  constructor
  · decide +kernel
  · unfold mismatches
    rw [List.map_congr_left (g := fun d : Int =>
        if 1 < d.natAbs then (128+1 - d.natAbs) + (128 - d.natAbs) else 0)
      (fun d hd => count_eq 128 d ((mem_divisors _ _).mp hd).2)]
    decide +kernel

/-- The entire typed score row and its decision change. Neither row has
a tie, and both divisors are nonzero. See examples/divmul/repro.py. -/
theorem decision :
    (original 1 1, original 5 2) = (1, 0) ∧
    (fused 1 1, fused 5 2) = (1, 2) ∧
    ArgMax.first (n := 1) (fun i => if i.val = 0 then original 1 1 else original 5 2) = 0 ∧
    ArgMax.first (n := 1) (fun i => if i.val = 0 then fused 1 1 else fused 5 2) = 1 := by
  decide +kernel

namespace Broadcast

/-- Shapes are listed innermost first. On compatible ONNX inputs, dimensions
must match or one side is 1. The order of these cases handles zero-length
axes too. We only interpret results for valid broadcast pairs. -/
def axis (a b : Nat) := if a = 1 then b else if b = 1 then a else max a b

def merge : List Nat → List Nat → List Nat
  | [], b => b
  | a, [] => a
  | a :: as, b :: bs => axis a b :: merge as bs

theorem merge_comm (a b : List Nat) : merge a b = merge b a := by
  induction a generalizing b with
  | nil => cases b <;> rfl
  | cons a as ih =>
    cases b with
    | nil => rfl
    | cons b bs =>
      rw [merge, merge, ih]
      congr 1
      by_cases ha : a = 1 <;> by_cases hb : b = 1 <;> simp [axis, ha, hb, Nat.max_comm]

theorem rank (a b : List Nat) : (merge a b).length = max a.length b.length := by
  induction a generalizing b with
  | nil => simp [merge]
  | cons a as ih =>
    cases b with
    | nil => simp [merge]
    | cons b bs => simp only [merge, List.length_cons, ih]; omega

/-- A tensor with one element may still introduce leading singleton axes. -/
def ones (r : Nat) := List.replicate r 1

private theorem singleton_merge (r : Nat) (d x : List Nat) :
    merge (merge (ones r) d) x = merge (ones r) (merge d x) := by
  induction r generalizing d x with
  | zero => simp [ones, merge]
  | succ r ih =>
    cases d <;> cases x <;>
      simp [ones, List.replicate_succ, merge, axis] at *
    all_goals first | apply ih | simpa [merge] using ih [] _

private theorem identity_iff (r : Nat) (s : List Nat) :
    merge (ones r) s = s ↔ r ≤ s.length := by
  induction r generalizing s with
  | zero => simp [ones, merge]
  | succ r ih =>
    cases s with
    | nil => simp [ones, List.replicate_succ, merge]
    | cons a as =>
      simp [ones, List.replicate_succ, merge, axis, Nat.succ_le_succ_iff] at *
      apply ih

/-- Exact shape guard. Replacing the Div numerator by x must not drop
a dimension supplied by the constant. The denominator or the other Mul
input must independently have at least as many axes as the constant. -/
theorem preserves_iff (r : Nat) (d x : List Nat) :
    merge (merge (ones r) d) x = merge x d ↔ r ≤ d.length ∨ r ≤ x.length := by
  rw [singleton_merge, merge_comm x d, identity_iff, rank]
  omega

end Broadcast


namespace Width

/-- A wide interface with a narrower signed primitive, as in the measured CPU graph. -/
def run (w : Nat) (x d : Int) : Int :=
  (before (BitVec.ofInt w x) (BitVec.ofInt w d)).toInt

def fits (w : Nat) (x : Int) : Prop := -2 ^ (w - 1) ≤ x ∧ x < 2 ^ (w - 1)

theorem preserve {w : Nat} (hw : 1 < w) {x d : Int} (hx : fits w x) (hd : fits w d)
    (nz : d ≠ 0) (ok : x ≠ -2 ^ (w - 1) ∨ d ≠ -1) :
    run w x d = original x d := by
  have h : fits w (original x d) := by
    by_cases h : 1 < d.natAbs
    · rw [original, reciprocal_zero h, Int.zero_mul]
      have hp : (0 : Int) < 2 ^ (w - 1) := Int.pow_pos (by omega)
      unfold fits
      omega
    rcases (show d = 1 ∨ d = -1 by omega) with rfl | rfl
    · simpa [original] using hx
    · simp [original, fits]
      unfold fits at hx
      omega
  unfold run before
  rw [← asWord, lift_one hw,
      BitVec.toInt_ofInt_eq_self (by omega) hd.1 hd.2,
      BitVec.toInt_ofInt_eq_self (by omega) hx.1 hx.2]
  exact BitVec.toInt_ofInt_eq_self (by omega) h.1 h.2

/-- All 65,280 promoted pairs in the sweep are safe under the 64→32 conversion. -/
theorem sweep_safe (x d : Int) (hx : x ∈ inputs 128) (hd : d ∈ divisors 128) :
    run 32 x d = original x d ∧ run 64 x d = original x d := by
  rw [mem_inputs] at hx
  rw [mem_divisors] at hd
  constructor <;> apply preserve <;> first | decide | unfold fits; omega | omega

/-- The final answer fits, but narrowing the denominator turns it into one. -/
theorem alias :
    original 1 (2^34 + 1) = 0 ∧ run 64 1 (2^34 + 1) = 0 ∧
    run 32 1 (2^34 + 1) = 1 := by
  decide +kernel

end Width

end Quantization.DivMul
