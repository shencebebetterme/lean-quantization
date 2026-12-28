import Quantization.Linear.Bounds
import Quantization.Pair.Head
import Quantization.Rounding

/-!
A second, independent source of drift. The two observed Softmax values
differ by one binary32 step. The proof begins at their bit patterns.
Test row 545, encoder layer 4, attention head 10, query 14, key 12.
-/

namespace Quantization.Mlas
open Linear

def guest : BitVec 32 := 0x3d378cbb
def host : BitVec 32 := 0x3d378cbc
def scale : BitVec 32 := 0x3b7f5fa1

/-- Units of 2^(-32) for a positive normal binary32 with biased exponent
    in [118,254]. The theorem below checks this against the classifier's
    binary32 decoder in units of 2^(-149). -/
def units (x : BitVec 32) : Int :=
  let e := x.toNat / 2^23
  let m := x.toNat % 2^23 + 2^23
  if 118 ≤ e ∧ e ≤ 254 then Int.ofNat (m * 2^(e - 118)) else 0

/-- The observed quotients lie in [8,16). In this binade binary32 spacing
    is 2^(-20). Model correctly rounded division followed by RNE to U8. -/
def quotient (x : BitVec 32) := nearestEven (units x * 2^20) (units scale)
def code (x : BitVec 32) := clip 0 255 (nearestEven (quotient x) (2^20))

theorem threshold :
    guest.toNat + 1 = host.toNat ∧
    Head.finite32 guest.toNat ∧ Head.finite32 host.toNat ∧ Head.finite32 scale.toNat ∧
    Head.decode32 guest.toNat = units guest * 2^117 ∧
    Head.decode32 host.toNat = units host * 2^117 ∧
    Head.decode32 scale.toNat = units scale * 2^117 ∧
    units scale = 16736161 ∧ units guest = 192465840 ∧ units host = 192465856 ∧
    8 * units scale ≤ units guest ∧ units host < 16 * units scale ∧
    2 * units guest - 23 * units scale = -23 ∧
    2 * units host - 23 * units scale = 9 ∧
    quotient guest = 12058623 ∧ quotient host = 12058624 ∧
    code guest = 11 ∧ code host = 12 ∧
    nearestEven (units guest) (units scale) = code guest ∧
    nearestEven (units host) (units scale) = code host := by
  simp only [Head.decode32, Nat.shiftLeft_eq]
  decide +kernel

/-- The other 63 codes are shared. The final 42 keys are masked. -/
def activation (x : BitVec 32) : List Int :=
  [29,10,14,12,9,23,14,10,10,25,7,19,code x,6,4,7,20,6,1,6,8,6] ++
  List.replicate 42 0

def column : List Int :=
  [130,72,123,147,181,153,143,136,155,160,120,120,156,162,134,151,
   120,161,141,126,120,126,120,107,109,108,111,108,111,108,101,104,
   108,109,111,106,103,108,115,113,109,106,109,107,106,108,114,112,
   104,109,116,108,110,118,109,110,115,110,106,110,109,109,121,121]

def p : Linear.Params := ⟨.u8, .u8, 0, 132, 0⟩
def shape : Shape := ⟨.u8, .u8, 64, 32, ⟨0,0⟩, ⟨132,132⟩, ⟨0,0⟩⟩
def lanes (x : BitVec 32) := (activation x).zip column

private theorem exact_tiled {xs : List Lane} {blocks : List (List Lane)}
    (ht : Typed p xs) (hn : xs.length ≤ shape.k) (hp : blocks.flatten.Perm xs) :
    AllPartials p xs ∧
    (kernel p blocks (w32 (centeredCol p xs))).toInt = reference p xs := by
  have safe : shape.Safe := by decide +kernel
  have cov : shape.covers p := by unfold Shape.covers Band.has; decide +kernel
  exact safe.correct cov ht hn hp

theorem observed_dots :
    reference p (lanes guest) = 1492 ∧ reference p (lanes host) = 1516 := by
  decide +kernel

/-- The differing result persists in the exact i32 kernel for *every*
    permutation and tiling of each captured dot. Both avoid overflow. -/
theorem captured_exact {x : BitVec 32} (hx : x = guest ∨ x = host)
    {blocks : List (List Lane)} (hp : blocks.flatten.Perm (lanes x)) :
    AllPartials p (lanes x) ∧
    (kernel p blocks (w32 (centeredCol p (lanes x)))).toInt =
      if x = guest then 1492 else 1516 := by
  have typed : Typed p (lanes x) := by
    unfold Typed
    rcases hx with rfl | rfl <;> decide +kernel
  have length : (lanes x).length ≤ shape.k := by
    rcases hx with rfl | rfl <;> decide +kernel
  obtain ⟨h, eq⟩ := exact_tiled typed length hp
  refine ⟨h, eq.trans ?_⟩
  rcases hx with rfl | rfl
  · rw [ite_eq_left rfl]
    exact observed_dots.1
  · rw [ite_eq_right (by decide : host ≠ guest)]
    exact observed_dots.2

/-- The value matrix at key 12, across its 32 output columns. -/
def weights : List Int :=
  [156,140,150,156,85,138,128,108,107,126,158,129,131,156,167,143,
   101,137,138,109,106,151,126,129,138,172,89,145,154,119,104,119]

def changed (xs ys : List Lane) (b : Int) (x : BitVec 32) :=
  xs ++ (code x, b) :: ys

/-- For any 63 other U8 lanes shared by the two runs, the code change
    affects every column. The two permutations and tilings may differ. -/
theorem row_effect {xs ys : List Lane} {b : Int} (hb : b ∈ weights)
    (len : xs.length + ys.length = 63)
    (typed : Typed p (xs ++ ys))
    {high low : List (List Lane)}
    (hh : high.flatten.Perm (changed xs ys b host))
    (hl : low.flatten.Perm (changed xs ys b guest)) :
    AllPartials p (changed xs ys b host) ∧ AllPartials p (changed xs ys b guest) ∧
    (kernel p high (w32 (centeredCol p (changed xs ys b host)))).toInt -
      (kernel p low (w32 (centeredCol p (changed xs ys b guest)))).toInt = b - 132 ∧
    b - 132 ≠ 0 := by
  have weights_ok : ∀ w ∈ weights, p.b.contains w ∧ w - 132 ≠ 0 := by decide +kernel
  have valid (x : BitVec 32) (hx : x = guest ∨ x = host) : Typed p (changed xs ys b x) := by
    intro t ht
    simp only [changed, List.mem_append, List.mem_cons] at ht
    rcases ht with h | rfl | h
    · exact typed t (List.mem_append_left _ h)
    · refine ⟨?_, (weights_ok b hb).1⟩
      change p.a.contains (code x)
      rcases hx with rfl | rfl <;> decide +kernel
    · exact typed t (List.mem_append_right _ h)
  have length (x) : (changed xs ys b x).length ≤ shape.k := by
    simp only [changed, List.length_append, List.length_cons, shape]
    omega
  obtain ⟨hs, eh⟩ := exact_tiled (valid host (.inr rfl)) (length _) hh
  obtain ⟨ls, el⟩ := exact_tiled (valid guest (.inl rfl)) (length _) hl
  refine ⟨hs, ls, ?_, (weights_ok b hb).2⟩
  rw [eh, el]
  have h : code host = 12 := by decide +kernel
  have l : code guest = 11 := by decide +kernel
  simp only [reference, dot, changed, h, l, List.map_append, List.sum_append,
    List.map_cons, List.sum_cons, p, Int.sub_zero]
  omega

def sample (x : BitVec 32) : List Int :=
  [(x.toNat : Int), scale.toNat, p.az, p.bz, reference p (lanes x)] ++
  activation x ++ column ++ weights

end Quantization.Mlas

open Quantization.Mlas in
def main : IO Unit := IO.println (reprStr [sample guest, sample host])
