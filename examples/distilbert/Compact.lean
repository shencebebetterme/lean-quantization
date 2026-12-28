import Quantization.Pair.Repair
import Quantization.Linear.Radix

/-!
# Compacted residuals for signed AVX2 matrix products

A pair records two K indices as well as their signed weights. Source
indices normally follow K order. The packed side can gather in any order,
repeat zero padding, and omit zero rows. Its *new* adjacency needs a fresh
saturation check. All sums include the input zero-point compensation.
-/

namespace SST2.Compact
open Quantization Quantization.Pair Quantization.Linear

abbrev Input := Nat → Int
abbrev Term := Nat × Int
def Bytes (a : Input) : Prop := ∀ i, U8 (a i)

structure Item where
  i : Nat
  j : Nat
  b : Int
  c : Int
  keep : Bool := true
  deriving DecidableEq

def Item.typed (t : Item) := S8 t.b ∧ S8 t.c
def Item.safe (t : Item) := t.typed ∧ Safe t.b t.c
instance (t : Item) : Decidable t.typed := by unfold Item.typed; infer_instance
instance (t : Item) : Decidable t.safe := by unfold Item.safe; infer_instance

def Item.value (a : Input) (t : Item) : Block := ⟨a t.i, a t.j, t.b, t.c⟩
def Item.terms (t : Item) : List Term := [(t.i, t.b), (t.j, t.c)]
def Item.base (t : Item) := { t with c := t.c - excess t.b t.c }
def Item.kept (t : Item) : Term := (t.j, if t.keep then excess t.b t.c else 0)
def Item.lost (t : Item) : Term := (t.j, if t.keep then 0 else excess t.b t.c)

def live (xs : List Term) := xs.filter (fun t => t.2 != 0)
def cost (xs : List Item) := (xs.map fun t => t.lost.2.natAbs).sum
def atZero (a : Input) (z : Int) (x : Term) := (a x.1 - z) * x.2
def total (a : Input) (z : Int) (xs : List Term) := (xs.map (atZero a z)).sum

def exact (a : Input) (z : Int) (xs : List Item) :=
  ideal z 0 (xs.map (Item.value a))

def direct (a : Input) (z : Int) (xs : List Item) :=
  corrected z 0 rawPair (xs.map (Item.value a))

def result (a : Input) (z : Int) (src side : List Item) :=
  direct a z (src.map Item.base) + direct a z side

/-- A multiset check on indexed coefficients, independent of any row of activations. -/
def Layout (src side : List Item) : Prop :=
  (∀ t ∈ src, t.typed) ∧ (∀ t ∈ side, t.safe) ∧
  (live (side.flatMap Item.terms)).Perm (live (src.map Item.kept)) ∧
  src.length ≤ 8192 ∧ side.length ≤ 8192

instance (src side : List Item) : Decidable (Layout src side) := by
  unfold Layout
  infer_instance

theorem base_safe {t : Item} (h : t.typed) : t.base.safe := by
  obtain ⟨hc, _, hp, _⟩ := repair_range h.1 h.2
  exact ⟨⟨h.1, hc⟩, hp⟩

theorem base_list {src : List Item} (h : ∀ t ∈ src, t.typed) :
    ∀ u ∈ src.map Item.base, u.safe := by
  intro u hu
  obtain ⟨t, ht, rfl⟩ := List.mem_map.mp hu
  exact base_safe (h t ht)

theorem direct_eq {a : Input} (ha : Bytes a) (z : Int) {xs : List Item}
    (h : ∀ t ∈ xs, t.safe) : direct a z xs = exact a z xs := by
  rw [direct, exact, ← corrected_unbounded]
  unfold corrected
  have point : ∀ u ∈ xs.map (Item.value a), rawPair u = unbounded u := by
    intro u hu
    obtain ⟨t, ht, rfl⟩ := List.mem_map.mp hu
    obtain ⟨⟨b, c⟩, guard⟩ := h t ht
    exact safe_madd (ha t.i) (ha t.j) b c guard
  rw [List.map_congr_left point]

theorem exact_eq (a : Input) (z : Int) (xs : List Item) :
    exact a z xs = total a z (xs.flatMap Item.terms) := by
  induction xs with
  | nil => simp [exact, ideal, reference, dot, params, total]
  | cons t xs ih =>
    simp [exact, ideal, reference, dot, params, total, Item.value, Block.lanes,
      Item.terms, atZero] at ih ⊢
    exact ih

theorem omit_zero (a : Input) (z : Int) (xs : List Term) :
    total a z (live xs) = total a z xs := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    unfold total live at *
    by_cases h : x.2 = 0
    · simp [h, atZero, ih]
    · simp [h, ih]

theorem partition (a : Input) (z : Int) (src : List Item) :
    exact a z src = exact a z (src.map Item.base) +
      total a z (src.map Item.kept) + total a z (src.map Item.lost) := by
  rw [exact_eq, exact_eq]
  induction src with
  | nil => rfl
  | cons t ts ih =>
    simp only [List.map_cons, List.flatMap_cons, Item.terms, List.cons_append,
      List.nil_append, total, List.sum_cons] at ih ⊢
    simp only [atZero, Item.kept, Item.lost, Item.base, Int.mul_sub]
    split <;> simp only [Int.mul_zero] <;> omega

/-- The only error comes from intentionally omitted terms, centered at z. -/
theorem difference {src side : List Item} (h : Layout src side)
    {a : Input} (ha : Bytes a) (z : Int) :
    exact a z src - result a z src side = total a z (src.map Item.lost) := by
  have rearranged := sum_perm (h.2.2.1.map (atZero a z))
  change total a z (live _) = total a z (live _) at rearranged
  rw [omit_zero, omit_zero] at rearranged
  rw [partition, result, direct_eq ha z (base_list h.1), direct_eq ha z h.2.1,
      exact_eq a z side, rearranged]
  omega

theorem omitted_bound {a : Input} (ha : Bytes a) {z : Int} (hz : U8 z) (src : List Item) :
    (total a z (src.map Item.lost)).natAbs ≤ 255 * cost src := by
  induction src with
  | nil => simp [total]
  | cons t ts ih =>
    simp only [total, cost, List.map_cons, List.sum_cons, Nat.mul_add] at ih ⊢
    refine Nat.le_trans (Int.natAbs_add_le _ _) (Nat.add_le_add ?_ ih)
    have hx := ha t.lost.1
    unfold U8 at hx hz
    exact mul_bound (by omega) (Nat.le_refl _)

theorem error_budget {src side : List Item} (h : Layout src side)
    {a : Input} (ha : Bytes a) {z : Int} (hz : U8 z) :
    (exact a z src - result a z src side).natAbs ≤ 255 * cost src := by
  rw [difference h ha]
  exact omitted_bound ha hz src

theorem lossless {src side : List Item} (h : Layout src side) (kept : cost src = 0)
    {a : Input} (ha : Bytes a) {z : Int} (hz : U8 z) :
    result a z src side = exact a z src := by
  have hb := error_budget h ha hz
  rw [kept] at hb
  omega

/-- After widening the i16 pairs, every partial sum fits, with or without
the column correction. Reduction order and tile boundaries are unrestricted. -/
def Bounded (a : Input) (z : Int) (xs : List Item) : Prop :=
  let ts := xs.map (Item.value a)
  ∀ ys rest : List Int, (ys ++ rest).Perm (ts.map rawPair) →
    Fits32 ys.sum ∧ Fits32 (offset z ts + ys.sum)

theorem bounded {a : Input} (ha : Bytes a) {z : Int} (hz : U8 z) {xs : List Item}
    (ht : ∀ t ∈ xs, t.typed) (hlen : xs.length ≤ 8192) :
    Bounded a z xs ∧ (direct a z xs).natAbs ≤ 803209216 := by
  let ts := xs.map (Item.value a)
  have valid : Valid ts := by
    intro u hu
    obtain ⟨t, h, rfl⟩ := List.mem_map.mp hu
    exact ⟨ha t.i, ha t.j, ht t h⟩
  have count : ts.length ≤ 8192 := by simpa [ts]
  have base := offset_bound valid count hz
  have small (ys rest : List Int) (hp : (ys ++ rest).Perm (ts.map rawPair)) :
      ys.sum.natAbs ≤ 8192 * 32768 := by
    have len := hp.length_eq
    rw [List.length_append, List.length_map] at len
    have hx : (ys.map id).sum.natAbs ≤ 8192 * 32768 := by
      apply sum_bound _ (by omega)
      intro x h
      obtain ⟨t, _, rfl⟩ := List.mem_map.mp (hp.mem_iff.mp (List.mem_append_left _ h))
      have := madd_range t.x t.y t.b t.c
      unfold rawPair
      simp only [id]
      omega
    simpa using hx
  constructor
  · intro ys rest hp
    have := small ys rest hp
    change Fits32 ys.sum ∧ Fits32 (offset z ts + ys.sum)
    unfold Fits32
    omega
  · have raw := small (ts.map rawPair) [] (by simp)
    change (corrected z 0 rawPair ts).natAbs ≤ 803209216
    unfold corrected
    unfold offset at base
    omega

def Certified (src side : List Item) : Prop :=
  Layout src side ∧
  ∀ (a : Input), Bytes a → ∀ (z : Int), U8 z →
    Bounded a z (src.map Item.base) ∧ Bounded a z side ∧
    Fits32 (result a z src side) ∧ result a z src side = exact a z src

theorem certify {src side : List Item} (h : Layout src side) (hc : cost src = 0) :
    Certified src side := by
  refine ⟨h, ?_⟩
  intro a ha z hz
  have typ : ∀ t ∈ src.map Item.base, t.typed := fun t ht => (base_list h.1 t ht).1
  obtain ⟨hb, vb⟩ := bounded ha hz typ (by simpa using h.2.2.2.1)
  obtain ⟨hd, vd⟩ := bounded ha hz (xs := side) (fun t ht => (h.2.1 t ht).1) h.2.2.2.2
  refine ⟨hb, hd, ?_, lossless h hc ha hz⟩
  unfold Fits32 result
  omega

/-! ## Concrete column certificates

The source weights are signed bytes along K. Each Gather index uses one
little-endian 32-bit word. A zero side coefficient can refer to row zero.
-/

open Quantization.Linear.Radix

def signed (w i : Nat) : Int :=
  let v := byte w i
  if v < 128 then v else (v : Int) - 256

def column (n : Nat) (index : Nat → Nat) (w : Nat) : List Item :=
  (List.range n).map fun i =>
    ⟨index (2*i), index (2*i+1), signed w (2*i), signed w (2*i+1), true⟩

def fromBytes (a : Nat) : Input := fun i => byte a i

theorem fromBytes_ok (a : Nat) : Bytes (fromBytes a) := by
  intro i
  unfold U8 fromBytes byte
  omega

def Addressable (n : Nat) (side : List Item) : Prop :=
  ∀ t ∈ side, t.i < n ∧ t.j < n

instance (n : Nat) (s : List Item) : Decidable (Addressable n s) := by
  unfold Addressable
  infer_instance

/-- An unsafe packing can still contain the right indexed coefficients. -/
def BadPacking (src side : List Item) : Prop :=
  (live (side.flatMap Item.terms)).Perm (live (src.map Item.kept)) ∧
  (∃ t ∈ side, t.i = 699 ∧ t.j = 703 ∧ t.b = 28 ∧ t.c = 120 ∧ ¬ Safe t.b t.c)

instance (src side : List Item) : Decidable (BadPacking src side) := by
  unfold BadPacking
  infer_instance

def Example (src bad : List Item) (row : Nat) (referencePair exactDot observed : Int) : Prop :=
  let a := fromBytes row
  row < 2^(8*768) ∧ a 699 * 28 + a 703 * 120 = referencePair ∧ referencePair > 32767 ∧
  exact a 240 src = exactDot ∧ result a 240 src bad = observed ∧
  observed - exactDot = 32767 - referencePair ∧ observed ≠ exactDot

instance (src bad : List Item) (row : Nat) (p x y : Int) :
    Decidable (Example src bad row p x y) := by
  unfold Example
  infer_instance

end SST2.Compact
