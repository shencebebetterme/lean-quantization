import Quantization.Linear.Bounds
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
    in [118,254]. The exponent of the explicit significand is e - 127 - 23. -/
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
    units scale = 16736161 ∧ units guest = 192465840 ∧ units host = 192465856 ∧
    8 * units scale ≤ units guest ∧ units host < 16 * units scale ∧
    2 * units guest - 23 * units scale = -23 ∧
    2 * units host - 23 * units scale = 9 ∧
    quotient guest = 12058623 ∧ quotient host = 12058624 ∧
    code guest = 11 ∧ code host = 12 ∧
    nearestEven (units guest) (units scale) = code guest ∧
    nearestEven (units host) (units scale) = code host := by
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

def p : Params := ⟨.u8, .u8, 0, 132, 0⟩
def shape : Shape := ⟨.u8, .u8, 64, 32, ⟨0,0⟩, ⟨132,132⟩, ⟨0,0⟩⟩
def lanes (x : BitVec 32) := (activation x).zip column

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
  have safe : shape.Safe := by decide +kernel
  have cov : shape.covers p := by unfold Shape.covers Band.has; decide +kernel
  have typed : Typed p (lanes x) := by
    unfold Typed
    rcases hx with rfl | rfl <;> decide +kernel
  have length : (lanes x).length ≤ shape.k := by
    rcases hx with rfl | rfl <;> decide +kernel
  obtain ⟨h, eq⟩ := safe.correct cov typed length hp
  refine ⟨h, eq.trans ?_⟩
  rcases hx with rfl | rfl
  · rw [ite_eq_left rfl]
    exact observed_dots.1
  · rw [ite_eq_right (by decide : host ≠ guest)]
    exact observed_dots.2

def sample (x : BitVec 32) : List Int :=
  [(x.toNat : Int), scale.toNat, p.az, p.bz, reference p (lanes x)] ++ activation x ++ column

end Quantization.Mlas

open Quantization.Mlas in
def main : IO Unit := IO.println (reprStr [sample guest, sample host])
