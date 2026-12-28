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
