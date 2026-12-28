import Quantization.Score

open Quantization.Score

-- Exact values in least-subnormal units.
example : decode 1 = 1 ∧ decode (sign + 1) = -1 := by decide +kernel
example : decode (bin - 1) = bin - 1 ∧ decode bin = bin := by decide +kernel
example : decode 0x3ff0000000000000 = 2^1074 := by decide +kernel
example : decode 0xbfe0000000000000 = -(2^1073) := by decide +kernel
example : finite 0x7fefffffffffffff ∧ finite 0xffefffffffffffff := by decide +kernel
example : ¬finite 0x7ff0000000000000 ∧ ¬finite 0xfff0000000000000 ∧
    ¬finite 0x7ff8000000000001 ∧ ¬finite 0xfff0000000000001 ∧ ¬finite (2^64) := by
  decide +kernel

#print axioms decode_le_iff
