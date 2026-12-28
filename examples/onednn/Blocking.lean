import Quantization.Pair.Scalar

/-!
# Pairing after a reduction tile boundary

The width models oneDNN 3.15 sequential unpacked AVX2 GEMM. The source code
and the edge probes establish which layout ran. The proofs reason about
that layout and about arbitrary partitions into tiles, including singletons.
-/

namespace OneDNN.Blocking
open Quantization.Pair

/-- Logical tile width. A single tile need not include its allocation padding. -/
def width (k : Nat) : Nat :=
  if k ≤ 256 then k else if k < 768 then (k + 1) / 2 else 384

/-- The lane at i shares a signed word with its right neighbor. -/
def starts (k i : Nat) : Prop :=
  i+1 < k ∧ i % width k + 1 < width k ∧ i % width k % 2 = 0

instance (k i : Nat) : Decidable (starts k i) := by unfold starts; infer_instance

theorem even_width {k : Nat} (even : k % 2 = 0) :
    width k % 2 = 0 ↔ k ≤ 256 ∨ 768 ≤ k ∨ k % 4 = 0 := by
  unfold width
  split
  · omega
  · split <;> omega

theorem odd_restart {k : Nat} (even : k % 2 = 0) (odd : width k % 2 ≠ 0) :
    starts k (width k) := by
  have h : 1 < width k ∧ width k + 1 < k := by
    have limits : ¬ (k ≤ 256 ∨ 768 ≤ k ∨ k % 4 = 0) := fun h => odd ((even_width even).mpr h)
    unfold width
    rw [ite_eq_right (by omega), ite_eq_left (by omega)]
    omega
  simp [starts, h.1, h.2]

/-- Exact criterion for the global pair plan to cover the same edges. -/
theorem global_iff {k : Nat} (pos : 0 < k) (even : k % 2 = 0) :
    (∀ i, starts k i ↔ i+1 < k ∧ i % 2 = 0) ↔
    k ≤ 256 ∨ 768 ≤ k ∨ k % 4 = 0 := by
  rw [← even_width even]
  constructor
  · intro h
    by_cases he : width k % 2 = 0
    · exact he
    · exact ((h _).mp (odd_restart even he)).2
  · intro he i
    have w : 0 < width k := by
      unfold width
      split
      · exact pos
      · split <;> omega
    have h := Nat.mod_mod_of_dvd i (Nat.dvd_of_mod_eq_zero he)
    have lt := Nat.mod_lt i w
    unfold starts
    omega

theorem deployed {k : Nat} (hk : k = 384 ∨ k = 1536 ∨ k = 896 ∨ k = 4864) :
    ∀ i, starts k i ↔ i+1 < k ∧ i % 2 = 0 :=
  (global_iff (by omega) (by omega)).mpr (by omega)

/-- At K=258 two +127 weights at 129,130 belong to separate global
pairs with zero neighbors. They start the second JIT tile together. -/
theorem shifted :
    width 258 = 129 ∧ starts 258 129 ∧ 129 % 2 ≠ 0 ∧
    excess 0 127 = 0 ∧ excess 127 0 = 0 ∧ excess 127 127 = 126 ∧
    madd 255 255 127 127 - 136*254 = -1777 ∧
    madd 255 255 127 1 - 136*128 + (255-136)*126 = 30226 ∧
    (255-136)*254 = (30226 : Int) := by decide +kernel

def edges (k : Nat) := (List.range (k-1)).filter (fun i => decide (starts k i))

set_option maxRecDepth 4096 in
theorem counts :
    (edges 258).length = 128 ∧ (edges 258).countP (· % 2 == 1) = 64 ∧
    (edges 514).length = 256 ∧ (edges 514).countP (· % 2 == 1) = 128 :=
  by decide +kernel

structure Lane where
  x : Int
  b : Int
  hx : U8 x
  hb : S8 b

def term (z : Int) (l : Lane) := (l.x-z)*l.b

/-- Each oneDNN call centers its own primary weights. The residual must
therefore include its own zero-point subtraction. -/
def pair (z : Int) (l r : Lane) :=
  let e := excess l.b r.b
  madd l.x r.x l.b (r.b-e) - z*(l.b+r.b-e) + (r.x-z)*e

theorem pair_eq (z : Int) (l r : Lane) : pair z l r = term z l + term z r := by
  have h := sparse_madd l.hx r.hx l.hb r.hb
  simp only [pair, term, Int.mul_add, Int.mul_sub, Int.sub_mul]
  omega

def tiled (z : Int) : List Lane → Int
  | [] => 0
  | [l] => term z l
  | l :: r :: rest => pair z l r + tiled z rest

theorem tile_eq (z : Int) : ∀ xs : List Lane, tiled z xs = (xs.map (term z)).sum
  | [] => rfl
  | [_] => by simp [tiled]
  | l :: r :: rest => by
    rw [tiled, pair_eq, tile_eq z rest]
    simp [Int.add_assoc]

/-- Independent of the tile sizes. The last lane of an odd tile is a single
product. The successor tile begins a fresh list of adjacent pairs. -/
theorem restored (z : Int) (tiles : List (List Lane)) :
    (tiles.map (tiled z)).sum = (tiles.flatten.map (term z)).sum := by
  induction tiles with
  | nil => rfl
  | cons t ts ih => simp [tile_eq, ih]

end OneDNN.Blocking
