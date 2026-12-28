import Std

/-!
# Integer core of a quantized linear layer

One lane pairs an activation from a row with the corresponding weight
from a column. A permutation must preserve the pairs. Zero points are
constant along the reduction axis, but may vary by row and by column.
The integer bias is in accumulator units and is added once.
-/

namespace Quantization.Linear

inductive Code where
  | u8
  | s8
  deriving Repr, DecidableEq

def Code.lo : Code → Int
  | .u8 => 0
  | .s8 => -128

def Code.hi : Code → Int
  | .u8 => 255
  | .s8 => 127

def Code.contains (c : Code) (x : Int) : Prop := c.lo ≤ x ∧ x ≤ c.hi

instance (c : Code) (x : Int) : Decidable (c.contains x) := by
  unfold Code.contains
  infer_instance

def Code.decode (c : Code) (x : BitVec 8) : Int :=
  match c with
  | .u8 => x.toNat
  | .s8 => x.toInt

theorem Code.decode_valid (c : Code) (x : BitVec 8) : c.contains (c.decode x) := by
  cases c
  · have h := BitVec.toNat_lt_twoPow_of_le (x := x) (Nat.le_refl 8)
    unfold contains
    simp only [lo, hi, decode]
    omega
  · exact ⟨BitVec.le_toInt x, by have := BitVec.toInt_lt (x := x); simp only [hi, decode]; omega⟩

theorem Code.decode_encode (c : Code) {x : Int} (h : c.contains x) :
    c.decode (BitVec.ofInt 8 x) = x := by
  cases c
  · simp only [contains, lo, hi] at h
    simp only [decode, BitVec.toNat_ofInt, Int.emod_eq_of_lt h.1 (by omega : x < (↑(2 ^ 8 : Nat) : Int))]
    omega
  · simp only [contains, lo, hi] at h
    exact BitVec.toInt_ofInt_eq_self (by decide) h.1 (by omega)

abbrev Lane := Int × Int

structure Params where
  a : Code
  b : Code
  az : Int
  bz : Int
  bias : Int
  deriving Repr, DecidableEq

/-- Unsaturated, exact mathematical quantities. -/
def raw (xs : List Lane) : Int := (xs.map fun t => t.1 * t.2).sum
def row (xs : List Lane) : Int := (xs.map Prod.fst).sum
def col (xs : List Lane) : Int := (xs.map Prod.snd).sum
def centeredCol (p : Params) (xs : List Lane) : Int := col xs - xs.length * p.bz
def adjusted (p : Params) (xs : List Lane) : Int := raw xs - p.bz * row xs
def foldedBias (p : Params) (xs : List Lane) : Int := p.bias - p.az * centeredCol p xs

/-- Reference dot before the optional bias. -/
def dot (p : Params) (xs : List Lane) : Int :=
  (xs.map fun t => (t.1 - p.az) * (t.2 - p.bz)).sum

def reference (p : Params) (xs : List Lane) : Int := dot p xs + p.bias

/-- First subtract the row correction, then add the folded bias. -/
def folded (p : Params) (xs : List Lane) : Int := adjusted p xs + foldedBias p xs

theorem centeredCol_eq (p : Params) (xs : List Lane) :
    centeredCol p xs = (xs.map fun t => t.2 - p.bz).sum := by
  induction xs with
  | nil => simp [centeredCol, col]
  | cons t xs ih =>
    simp only [centeredCol, col, List.map_cons, List.sum_cons, List.length_cons,
      Int.natCast_add, Int.cast_ofNat_Int, Int.add_mul, Int.one_mul] at ih ⊢
    omega

theorem adjusted_eq (p : Params) (xs : List Lane) :
    adjusted p xs = (xs.map fun t => t.1 * (t.2 - p.bz)).sum := by
  induction xs with
  | nil => simp [adjusted, raw, row]
  | cons t xs ih =>
    simp only [adjusted, raw, row, List.map_cons, List.sum_cons, Int.mul_sub, Int.mul_add] at ih ⊢
    rw [Int.mul_comm p.bz t.1]
    omega

theorem dot_eq (p : Params) (xs : List Lane) :
    dot p xs = adjusted p xs - p.az * centeredCol p xs := by
  rw [adjusted_eq, centeredCol_eq]
  induction xs with
  | nil => simp [dot]
  | cons t xs ih =>
    simp only [dot, List.map_cons, List.sum_cons, Int.sub_mul, Int.mul_add] at ih ⊢
    omega

theorem folded_eq (p : Params) (xs : List Lane) : folded p xs = reference p xs := by
  rw [folded, foldedBias, reference, dot_eq]
  omega

/-- Reordering the K axis requires a permutation of the paired lanes. -/
theorem sum_perm {xs ys : List Int} (h : xs.Perm ys) : xs.sum = ys.sum := by
  induction h with
  | nil => rfl
  | cons _ _ ih => rw [List.sum_cons, List.sum_cons, ih]
  | swap => simp only [List.sum_cons]; omega
  | trans _ _ ih₁ ih₂ => exact ih₁.trans ih₂

theorem reference_perm (p : Params) {xs ys : List Lane} (h : xs.Perm ys) :
    reference p xs = reference p ys := by
  exact congrArg (· + p.bias) (sum_perm (h.map _))

/-- A subset with multiplicity. This includes every prefix of every
    permutation, every tile and every partial reduction of disjoint tiles. -/
def Portion (ys xs : List Lane) : Prop := ∃ rest, (ys ++ rest).Perm xs

theorem Portion.refl (xs : List Lane) : Portion xs xs := by
  exact ⟨[], by simp⟩

theorem Portion.blocks {before after : List (List Lane)} {xs : List Lane}
    (h : (before ++ after).flatten.Perm xs) : Portion before.flatten xs := by
  exact ⟨after.flatten, by rwa [List.flatten_append] at h⟩

def Fits32 (x : Int) : Prop := -2147483648 ≤ x ∧ x < 2147483648

instance (x : Int) : Decidable (Fits32 x) := by
  unfold Fits32
  infer_instance

abbrev Word := BitVec 32
abbrev w32 := BitVec.ofInt 32

theorem Fits32.exact {x : Int} (h : Fits32 x) : (w32 x).toInt = x :=
  BitVec.toInt_ofInt_eq_self (by decide) h.1 h.2

theorem w32_sub (x y : Int) : w32 (x - y) = w32 x - w32 y := by
  unfold w32
  rw [Int.sub_eq_add_neg, BitVec.ofInt_add, BitVec.ofInt_neg, BitVec.sub_eq_add_neg]

/-- Two levels of i32 reduction. No unbounded sums or products are evaluated
    in this implementation. It has no pairwise i16 saturation stage. -/
def reduceWord (blocks : List (List Lane)) (f : Lane → Word) : Word :=
  (blocks.map fun tile => (tile.map f).sum).sum

/-- The same row sum can be reused for all output channels. The centered
    column sum can be packed with the weights before seeing any activation. -/
def kernel (p : Params) (blocks : List (List Lane)) (packedCol : Word) : Word :=
  let ab := reduceWord blocks (fun t => w32 t.1 * w32 t.2)
  let a := reduceWord blocks (fun t => w32 t.1)
  ab - w32 p.bz * a + (w32 p.bias - w32 p.az * packedCol)

theorem reduceWord_eq (blocks : List (List Lane)) (f : Lane → Int) :
    reduceWord blocks (fun t => w32 (f t)) = w32 (blocks.flatten.map f).sum := by
  have tile_eq (tile : List Lane) :
      (tile.map fun t => w32 (f t)).sum = w32 (tile.map f).sum := by
    induction tile with
    | nil => rfl
    | cons t ts ih => rw [List.map_cons, List.sum_cons, ih, List.map_cons,
          List.sum_cons]; exact (BitVec.ofInt_add _ _).symm
  induction blocks with
  | nil => rfl
  | cons b bs ih =>
    unfold reduceWord at *
    rw [List.map_cons, List.sum_cons, tile_eq, ih, List.flatten_cons, List.map_append,
        List.sum_append]
    exact (BitVec.ofInt_add _ _).symm

/-- The word computation is congruent to the reference modulo 2^32.
    This alone never certifies absence of intermediate wraparound. -/
theorem kernel_mod (p : Params) {blocks : List (List Lane)} {xs : List Lane}
    (h : blocks.flatten.Perm xs) :
    kernel p blocks (w32 (centeredCol p xs)) = w32 (reference p xs) := by
  have hr := sum_perm (h.map fun t => t.1 * t.2)
  have ha := sum_perm (h.map Prod.fst)
  unfold kernel
  simp only [← BitVec.ofInt_mul]
  rw [reduceWord_eq blocks (fun t => t.1 * t.2), reduceWord_eq blocks Prod.fst, hr, ha,
      ← folded_eq, folded, adjusted, foldedBias, row, raw]
  simp only [BitVec.ofInt_add, w32_sub, BitVec.ofInt_mul]

theorem kernel_exact (p : Params) {blocks : List (List Lane)} {xs : List Lane}
    (h : blocks.flatten.Perm xs) (fits : Fits32 (reference p xs)) :
    (kernel p blocks (w32 (centeredCol p xs))).toInt = reference p xs := by
  rw [kernel_mod p h, fits.exact]

end Quantization.Linear
