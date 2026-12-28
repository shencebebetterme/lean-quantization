import Quantization.Greedy
import Quantization.Rounding

namespace Quantization.Mlas.Boundaries
open Head Greedy.Rows

/-- Positive binary32 rounding certificate. The quotient x/s is bracketed
    by the midpoints to the predecessor and successor of q. Distances are
    cross-multiplied in units of 2⁻¹⁴⁹. -/
def Inside (x s q : Nat) : Prop :=
  let n := decode32 x * 2^149
  let d := decode32 s
  let p := decode32 (q-1) * d
  let w := decode32 q * d
  let r := decode32 (q+1) * d
  finite32 x ∧ finite32 s ∧ 0 < decode32 x ∧ 0 < d ∧
    0 < q ∧ q < 0x7f7fffff ∧ p+w ≤ 2*n ∧ 2*n ≤ w+r ∧
    (p+w = 2*n ∨ 2*n = w+r → q%2 = 0)

instance (x s q : Nat) : Decidable (Inside x s q) := by unfold Inside; infer_instance

private theorem positive_key (u : Nat) (hu : u < 2^31) :
    (rank (UInt32.ofNat u)).toNat = 2^31 + u := by
  have hn : (UInt32.ofNat u).toNat = u := by
    rw [UInt32.toNat_ofNat', Nat.mod_eq_of_lt (by omega)]
  have h : UInt32.ofNat u < 0x80000000 := UInt32.lt_iff_toNat_lt.mpr (by rw [hn]; exact hu)
  rw [rank, ite_eq_left h, UInt32.toNat_add, hn]
  simp only [UInt32.toNat_ofNat]
  omega

private theorem positive_lt {u v : Nat} (hu : u < v) (hv : v < 2^31) :
    decode32 u < decode32 v := by
  have rank_order : rank (UInt32.ofNat u) < rank (UInt32.ofNat v) := by
    rw [UInt32.lt_iff_toNat_lt, positive_key _ (by omega), positive_key _ hv]
    omega
  have h := (rank_lt _ _).mp rank_order
  rw [UInt32.toNat_ofNat', UInt32.toNat_ofNat', Nat.mod_eq_of_lt (show u < 2^32 by omega),
    Nat.mod_eq_of_lt (show v < 2^32 by omega)] at h
  exact h

private theorem positive_le {u v : Nat} (hu : u ≤ v) (hv : v < 2^31) :
    decode32 u ≤ decode32 v := by
  rcases Nat.lt_or_eq_of_le hu with h | rfl
  · exact Int.le_of_lt (positive_lt h hv)
  · exact Int.le_refl _

def distance (x s q : Nat) : Nat :=
  (decode32 q * decode32 s - decode32 x * 2^149).natAbs

/-- The local certificate establishes global optimality against every
    finite binary32 candidate, including negative values and both zeros. -/
theorem nearest {x s q : Nat} (h : Inside x s q) {z : Nat} (_hz : finite32 z) :
    distance x s q ≤ distance x s z ∧
    (distance x s q = distance x s z → z = q ∨ q%2 = 0) := by
  obtain ⟨_, _, _, hd, hq, hv, hl, hr, ht⟩ := h
  unfold distance
  have l := Int.mul_lt_mul_of_pos_right (positive_lt (u := q-1) (v := q) (by omega) (by omega)) hd
  have r := Int.mul_lt_mul_of_pos_right (positive_lt (u := q) (v := q+1) (by omega) (by omega)) hd
  by_cases high : z < 2^31 ∧ q < z
  · have := Int.mul_le_mul_of_nonneg_right
      (positive_le (u := q+1) (v := z) (by omega) high.1) (Int.le_of_lt hd)
    omega
  by_cases equal : z = q
  · subst z; simp
  have small : decode32 z ≤ decode32 (q-1) := by
    by_cases positive : z < 2^31
    · exact positive_le (by omega) (by omega)
    · have hz : decode32 z ≤ 0 := by unfold decode32; dsimp only; split <;> omega
      have hzero : decode32 0 = 0 := by decide
      exact Int.le_trans hz (hzero ▸ positive_le (Nat.zero_le _) (by omega))
  have := Int.mul_le_mul_of_nonneg_right small (Int.le_of_lt hd)
  omega

/-- One changed code at a first divergence. Only the candidate quotient
    bits are computed by the capture script. The code is read from ORT. -/
structure Cell where
  probability : Nat
  quotient : Nat
  code : Int

structure Site where
  maximum : Nat
  scale : Nat
  cells : List Cell

def rounded (q : Nat) : Int := clip 0 255 (nearestEven (decode32 q) (2^149))

def valid (r : Site) : Bool :=
  decide (Inside r.maximum 0x437f0000 r.scale) &&
  r.cells.all fun c => decide (Inside c.probability r.scale c.quotient ∧ rounded c.quotient = c.code)

def disagreements (r : Site) : Nat :=
  (r.cells.filter fun c => clip 0 255 (nearestEven (decode32 c.probability)
    (decode32 r.scale)) != c.code).length

/-- Each batch contributes the guest and native site in that order.
    The maximum and scale are binary32 bit patterns. Entries in brackets
    are probability bits, division result bits and the observed U8 code. -/
def sites : List Site := [
  -- recode, batch 34, layer 4
  ⟨0x3f7e6041, 0x3b7f5fa1, [⟨0x3d378cbb, 0x4137ffff, 11⟩]⟩,
  ⟨0x3f7e6041, 0x3b7f5fa1, [⟨0x3d378cbc, 0x41380000, 12⟩]⟩,
  -- recode, batch 41, layer 5
  ⟨0x3f71ebaa, 0x3b72de89, [⟨0x3ec82d6b, 0x42d30000, 106⟩, ⟨0x3de77c1c, 0x41f40001, 31⟩]⟩,
  ⟨0x3f71ebac, 0x3b72de8b, [⟨0x3ec82d6a, 0x42d2fffd, 105⟩, ⟨0x3de77c1c, 0x41f3ffff, 30⟩]⟩,
  -- recode, batch 51, layer 5
  ⟨0x3f702a4a, 0x3b711b65, []⟩,
  ⟨0x3f702a48, 0x3b711b63, []⟩,
  -- recode, batch 65, layer 4
  ⟨0x3f7e48f4, 0x3b7f483c, [⟨0x3bbf762e, 0x3fc00001, 2⟩]⟩,
  ⟨0x3f7e48f4, 0x3b7f483c, [⟨0x3bbf762c, 0x3fbfffff, 1⟩]⟩,
  -- recode, batch 81, layer 3
  ⟨0x3f7f1e34, 0x3b800f29, [⟨0x3e461772, 0x4245ffff, 49⟩]⟩,
  ⟨0x3f7f1e34, 0x3b800f29, [⟨0x3e461774, 0x42460001, 50⟩]⟩,
  -- recode, batch 98, layer 2
  ⟨0x3f7fcfc7, 0x3b80684c, [⟨0x3f4620ed, 0x43458000, 198⟩]⟩,
  ⟨0x3f7fcfc7, 0x3b80684c, [⟨0x3f4620eb, 0x43457ffe, 197⟩]⟩,
  -- recode, batch 99, layer 5
  ⟨0x3f6acea4, 0x3b6bba5e, []⟩,
  ⟨0x3f6acea2, 0x3b6bba5c, []⟩,
  -- recode, batch 100, layer 5
  ⟨0x3f6bb595, 0x3b6ca237, [⟨0x3cfb6c5c, 0x41080001, 9⟩]⟩,
  ⟨0x3f6bb597, 0x3b6ca239, [⟨0x3cfb6c5c, 0x41080000, 8⟩]⟩,
  -- recode, batch 110, layer 2
  ⟨0x3f7fd742, 0x3b806c0d, [⟨0x3e3ea062, 0x423dffff, 47⟩]⟩,
  ⟨0x3f7fd742, 0x3b806c0d, [⟨0x3e3ea063, 0x423e0000, 48⟩]⟩,
  -- recode, batch 111, layer 0
  ⟨0x3f800000, 0x3b808081, [⟨0x3cd0d0d2, 0x40d00000, 6⟩]⟩,
  ⟨0x3f800000, 0x3b808081, [⟨0x3cd0d0d3, 0x40d00001, 7⟩]⟩,
  -- recode, batch 120, layer 5
  ⟨0x3f69c0ba, 0x3b6aab65, [⟨0x3eba15e8, 0x42caffff, 101⟩]⟩,
  ⟨0x3f69c0b9, 0x3b6aab64, [⟨0x3eba15e8, 0x42cb0000, 102⟩]⟩,
  -- recode, batch 123, layer 3
  ⟨0x3f7f19d8, 0x3b800cf9, [⟨0x3dfc198a, 0x41fc0000, 32⟩]⟩,
  ⟨0x3f7f19d8, 0x3b800cf9, [⟨0x3dfc1989, 0x41fbffff, 31⟩]⟩,
  -- recode, batch 131, layer 4
  ⟨0x3f7e85c0, 0x3b7f8545, []⟩,
  ⟨0x3f7e85c2, 0x3b7f8547, []⟩,
  -- recode, batch 147, layer 5
  ⟨0x3f71ef62, 0x3b72e244, [⟨0x3dfe44e0, 0x42060000, 34⟩]⟩,
  ⟨0x3f71ef64, 0x3b72e246, [⟨0x3dfe44e0, 0x4205ffff, 33⟩]⟩,
  -- recode, batch 169, layer 1
  ⟨0x3f7feddb, 0x3b807765, [⟨0x3f7765ee, 0x43768000, 246⟩]⟩,
  ⟨0x3f7feddb, 0x3b807765, [⟨0x3f7765f0, 0x43768002, 247⟩]⟩,
  -- recode, batch 180, layer 5
  ⟨0x3f7163f3, 0x3b725649, [⟨0x3db98a10, 0x41c40000, 24⟩, ⟨0x3af25649, 0x3f000000, 0⟩]⟩,
  ⟨0x3f7163f2, 0x3b725648, [⟨0x3db98a10, 0x41c40001, 25⟩, ⟨0x3af25649, 0x3f000001, 1⟩]⟩,
  -- recode, batch 183, layer 5
  ⟨0x3f5c160d, 0x3b5cf300, []⟩,
  ⟨0x3f5c160c, 0x3b5cf2ff, []⟩,
  -- recode, batch 190, layer 3
  ⟨0x3f7eca92, 0x3b7fca5c, [⟨0x3e90e19f, 0x42910001, 73⟩]⟩,
  ⟨0x3f7eca92, 0x3b7fca5c, [⟨0x3e90e19e, 0x42910000, 72⟩]⟩,
  -- raw, batch 11, layer 3
  ⟨0x3f7e8e86, 0x3b7f8e14, []⟩,
  ⟨0x3f7e8e88, 0x3b7f8e16, []⟩,
  -- raw, batch 48, layer 0
  ⟨0x3f800000, 0x3b808081, [⟨0x3c60e0e3, 0x40600001, 4⟩, ⟨0x3c909091, 0x40900000, 4⟩]⟩,
  ⟨0x3f800000, 0x3b808081, [⟨0x3c60e0e1, 0x405fffff, 3⟩, ⟨0x3c909092, 0x40900001, 5⟩]⟩,
  -- raw, batch 66, layer 3
  ⟨0x3f7f07cc, 0x3b8003ea, [⟨0x3d940487, 0x41940000, 18⟩]⟩,
  ⟨0x3f7f07cc, 0x3b8003ea, [⟨0x3d940488, 0x41940001, 19⟩]⟩,
  -- raw, batch 83, layer 0
  ⟨0x3f800000, 0x3b808081, [⟨0x3d848485, 0x41840000, 16⟩]⟩,
  ⟨0x3f800000, 0x3b808081, [⟨0x3d848486, 0x41840001, 17⟩]⟩,
  -- raw, batch 100, layer 5
  ⟨0x3f6ea09f, 0x3b6f902f, []⟩,
  ⟨0x3f6ea09e, 0x3b6f902e, []⟩,
  -- raw, batch 109, layer 5
  ⟨0x3f72b5ac, 0x3b73a955, []⟩,
  ⟨0x3f72b5aa, 0x3b73a953, []⟩,
  -- raw, batch 111, layer 0
  ⟨0x3f800000, 0x3b808081, [⟨0x3cd0d0d2, 0x40d00000, 6⟩]⟩,
  ⟨0x3f800000, 0x3b808081, [⟨0x3cd0d0d3, 0x40d00001, 7⟩]⟩,
  -- raw, batch 123, layer 5
  ⟨0x3f75b178, 0x3b76a820, [⟨0x3c57d31a, 0x405ffffe, 3⟩]⟩,
  ⟨0x3f75b178, 0x3b76a820, [⟨0x3c57d31c, 0x40600000, 4⟩]⟩,
  -- raw, batch 131, layer 0
  ⟨0x3f800000, 0x3b808081, [⟨0x3de4e4e8, 0x41e40002, 29⟩]⟩,
  ⟨0x3f800000, 0x3b808081, [⟨0x3de4e4e6, 0x41e40000, 28⟩]⟩,
  -- raw, batch 138, layer 1
  ⟨0x3f7fd6a1, 0x3b806bbc, [⟨0x3cd0af12, 0x40d00000, 6⟩]⟩,
  ⟨0x3f7fd6a1, 0x3b806bbc, [⟨0x3cd0af14, 0x40d00002, 7⟩]⟩,
  -- raw, batch 146, layer 3
  ⟨0x3f7f20eb, 0x3b801086, [⟨0x3d581be2, 0x41580000, 14⟩]⟩,
  ⟨0x3f7f20eb, 0x3b801086, [⟨0x3d581be1, 0x4157ffff, 13⟩]⟩,
  -- raw, batch 170, layer 2
  ⟨0x3f7f8149, 0x3b8040e5, [⟨0x3dc46360, 0x41c40001, 25⟩]⟩,
  ⟨0x3f7f8149, 0x3b8040e5, [⟨0x3dc4635e, 0x41c3ffff, 24⟩]⟩,
  -- raw, batch 180, layer 5
  ⟨0x3f6fd01f, 0x3b70c0e0, [⟨0x3e14970a, 0x421e0000, 40⟩]⟩,
  ⟨0x3f6fd01f, 0x3b70c0e0, [⟨0x3e149709, 0x421dffff, 39⟩]⟩,
  -- raw, batch 181, layer 3
  ⟨0x3f7e9963, 0x3b7f98fc, []⟩,
  ⟨0x3f7e9961, 0x3b7f98fa, []⟩,
  -- raw, batch 182, layer 5
  ⟨0x3f702a66, 0x3b711b82, [⟨0x3e6f394c, 0x427e0001, 64⟩]⟩,
  ⟨0x3f702a68, 0x3b711b84, [⟨0x3e6f394c, 0x427dffff, 63⟩]⟩]

set_option maxHeartbeats 1000000 in
theorem replay :
    decode32 0x437f0000 = 255 * 2^149 ∧
    sites.length = 66 ∧ (sites.map (fun r => r.cells.length)).sum = 56 ∧
    sites.all valid = true ∧ (sites.map disagreements).sum = 13 := by
  decide +kernel

/-- Every stored quotient is nearest among *all* finite encodings. The
    ORT output code matches the result after rounding this quotient. -/
theorem captured {r : Site} (hr : r ∈ sites) {z : Nat} (hz : finite32 z) :
    let best := fun x s q => distance x s q ≤ distance x s z ∧
      (distance x s q = distance x s z → z = q ∨ q%2 = 0)
    best r.maximum 0x437f0000 r.scale ∧
    ∀ c ∈ r.cells, best c.probability r.scale c.quotient ∧ rounded c.quotient = c.code := by
  have ok := List.all_eq_true.mp replay.2.2.2.1 r hr
  simp only [valid, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true] at ok
  exact ⟨nearest ok.1 hz, fun c hc => ⟨nearest (ok.2 c hc).1 hz, (ok.2 c hc).2⟩⟩

def dump (r : Site) : List Nat :=
  [r.maximum, r.scale] ++ r.cells.flatMap (fun c => [c.probability, c.quotient, c.code.toNat])

/-- Batch 111, layer 0. The guest probability is one binary32 step below
    the native value. Direct rational rounding gives 7 on both machines.
    Rounding the guest quotient to binary32 first makes it exactly 6.5. -/
theorem double_rounding :
    let x := 0x3cd0d0d2
    let y := 0x3cd0d0d3
    let s := 0x3b808081
    let u := 0x40d00000
    let v := 0x40d00001
    [0x3f800000, s, x, u, 6] ∈ sites.map dump ∧
    [0x3f800000, s, y, v, 7] ∈ sites.map dump ∧
    Inside x s u ∧ Inside y s v ∧
    decode32 x * 8421505 = decode32 s * 54739784 ∧
    decode32 y * 8421505 = decode32 s * 54739788 ∧
    nearestEven (decode32 x) (decode32 s) = 7 ∧
    nearestEven (decode32 y) (decode32 s) = 7 ∧
    decode32 u * 2 = 13 * 2^149 ∧ rounded u = 6 ∧ rounded v = 7 := by
  decide +kernel

end Quantization.Mlas.Boundaries

open Quantization.Mlas.Boundaries in
def main : IO Unit := IO.println (reprStr (sites.map dump))
