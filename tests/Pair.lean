import Quantization.Pair

open Quantization.Pair

-- First unmasked query mismatch on BANKING77. Correct for this specific lane.
example : madd 136 255 (-26) (-127) = -32768 := by decide +kernel
example : defect 136 255 (-26) (-127) = 3153 := by decide +kernel
example : excess (-26) (-127) = -25 := by decide +kernel
example : (madd 136 255 (-26) (-102) + 255 * (-25)) = -35921 := by decide +kernel

example : Safe 127 1 ∧ Safe (-128) 0 ∧ Safe 127 (-128) := by decide +kernel
example : ¬ Safe 127 2 ∧ ¬ Safe (-128) (-1) := by decide +kernel
example : madd 128 128 (-128) (-128) = -32768 := by decide +kernel
example : madd 129 129 (-128) (-128) ≠ 129*(-128) + 129*(-128) := by decide +kernel

-- Different pairs can cancel on a test row without being safe.
def cancellation : List Block := [⟨255,254,127,2⟩, ⟨254,255,-1,-128⟩]

example : corrected 136 0 rawPair cancellation = ideal 136 0 cancellation := by decide +kernel
example : lower (cancellation.map Block.weights) = -128 ∧
    upper (cancellation.map Block.weights) = 127 := by decide +kernel

example (z : Int) (ts : List Block) (v : Valid ts) :
    corrected z 0 sparse.value ts = ideal z 0 ts :=
  sparse_legal.ideal_eq v z 0

-- Two zeros in a Qwen down projection. Compensation comes too late.
example : zeroContribution 253 (-7) (-127) = 1134 := by decide +kernel
example : zeroContribution 244 (-7) (-127) = 0 ∧
    zeroContribution 245 (-7) (-127) = 62 := by decide +kernel

-- A reduced fixture with the observed nonzero contribution and pair.
example : Packed.Claim 2 0xfdfdfdfe 0x81f90006 253 6 1140 ∧
    exposed (Packed.blocks 2 0xfdfdfdfe 0x81f90006) = [⟨253,253,-7,-127⟩] := by
  apply Packed.verify_single <;> decide +kernel

example : corrected 1 0 rawPair
    ((Packed.blocks 2 0xfdfdfdfe 0x81f90006).map (shiftBlock 252)) = 6 := by decide +kernel
