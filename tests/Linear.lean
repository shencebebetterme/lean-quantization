import Quantization.Linear

open Quantization.Linear

-- The first entry from the MatMulInteger-10 example.
example : reference ⟨.u8,.u8,12,0,0⟩ [(11,1),(7,2),(3,3)] = -38 := by decide +kernel

-- Nonzero zero points, a permuted ragged K partition and an empty tile.
example : kernel ⟨.u8,.s8,233,-121,-177⟩
    [[(255,-128),(0,127)],[(127,0)],[]] (w32 362)
    = w32 (reference ⟨.u8,.s8,233,-121,-177⟩ [(127,0),(0,127),(255,-128)]) := by
  decide +kernel

-- Mirroring the activation order without also moving the weights is unsound.
example : raw [(2,3),(4,5)] ≠ raw [(4,3),(2,5)] := by decide +kernel

#print axioms kernel_mod
#print axioms kernel_exact

def miniQuery : Shape := ⟨.u8, .s8, 384, 384, ⟨0,255⟩, ⟨0,0⟩, ⟨0,0⟩⟩
example : miniQuery.limit = 12533760 := by decide +kernel
example : miniQuery.Verified := Shape.Safe.verified (by decide +kernel)

def dynamicAttention (k : Nat) : Shape := ⟨.u8, .u8, k, 1, ⟨0,255⟩, ⟨0,255⟩, ⟨0,0⟩⟩
example : (dynamicAttention 33025).Family := Shape.Safe.family (by decide +kernel)
example : ¬(dynamicAttention 33026).Safe := by decide +kernel

-- A per-column bias is paid once. For s8×s8 with zero points zero
-- and K=131071, the headroom above the product bound is 16383.
def edge (b : Int) : Shape := ⟨.s8, .s8, 131071, 2, ⟨0,0⟩, ⟨0,0⟩, ⟨-7,b⟩⟩
example : (edge 16383).Verified := Shape.Safe.verified (by decide +kernel)
example : ¬(edge 16384).Safe := by decide +kernel

def rowA : Matrix 1 3 := rowMajor 1 3 ⟨#[11,7,3]⟩ (by decide +kernel)
def weightsB : Matrix 3 2 := rowMajor 3 2 ⟨#[1,4,2,5,3,6]⟩ (by decide +kernel)
abbrev testShape : Shape := ⟨.u8,.u8,3,2,⟨12,12⟩,⟨0,0⟩,⟨0,0⟩⟩
example : (testShape.deploy rowA weightsB (fun _ => 12) (fun _ => 0) (fun _ => 0)
    [[2,0],[1]] 0 1).toInt = -83 := by decide +kernel

#print axioms Shape.Safe.family
#print axioms AllPartials.products

-- Two signed rows [-128,-1,127,-5] and [-2,127,0,113].
abbrev signedPack : Pack :=
  ⟨⟨7, ⟨.u8,.s8,2,4,⟨0,255⟩,⟨0,0⟩,⟨0,0⟩⟩, 65280⟩,
    0x71007ffefb7fff80, 0, 0x6c0000007f0000007effffff7e⟩
example : signedPack.Correct := Pack.sound (by decide +kernel)
example : (signedPack.cached 0).toInt = -130 := by decide +kernel
example : ({signedPack with table := signedPack.table + 1} : Pack).valid = false := by decide +kernel
-- Recomputing the table after changing the zero point still violates its declared band.
example : ({signedPack with zeros := 0x100, table := 0x6c0000007f0000007cffffff7e} : Pack).valid = false :=
  by decide +kernel

#print axioms Pack.sound
#print axioms Pack.Correct.fromBytes

-- A scalar signed zero point of -3 is recoded to 125.
def shifted : Recode :=
  ⟨17, .u8, 2, 2, 1, 0x7f0080ff, 0xfd, 0xff80007f, 0x7d⟩
example : shifted.Correct := Recode.sound (by decide +kernel)
example : ({shifted with unsignedZ := 0x7e} : Recode).valid = false := by decide +kernel
example : ¬SignFlip.Exact 4 0x7f0080ff 0xfe80007f :=
  SignFlip.reject (i := 3) (by decide +kernel) (by decide +kernel)

#print axioms SignFlip.flip_iff
#print axioms Recode.sound

-- One half, unsigned output. The output zero point is added after RNE.
def halfOutput : Scale := ⟨.u8, 127, 1, 2, 1073741824, 31⟩
example : Scale.Correct miniQuery halfOutput :=
  Scale.Valid.correct (by decide +kernel) (by decide +kernel)
example : (halfOutput.lane (w32 1) false).toNat = 128 ∧
    (halfOutput.lane (w32 1) true).toNat = 127 := by decide +kernel
example : (halfOutput.lane (w32 (-3)) true).toNat = 125 := by decide +kernel
example : (halfOutput.lane (w32 257) true).toNat = 255 := by decide +kernel
example : ¬({halfOutput with num := 3} : Scale).Valid miniQuery := by decide +kernel
example : ¬halfOutput.Valid (dynamicAttention 33025) := by decide +kernel
#print axioms Scale.Valid.correct
