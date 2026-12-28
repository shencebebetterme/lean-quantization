import Quantization.Lite

open Quantization Quantization.Lite

-- The first rounding can create a tie even at an exact quarter.
example : highMul 1 1073741824 = 1 ∧ requantize 1 1073741824 1 = 1 ∧
    applyScale32 1 1073741824 32 = 0 ∧ visible 1 1073741824 0 (-128) 127 1 = true := by
  decide +kernel

-- Negative high product rounded to zero. The input-sign and high-sign
-- adjustments differ internally but the quotient is the same.
example : highMul (-1) 1073741824 = 0 ∧ requantize (-1) 1073741824 1 = 0 ∧
    doubleRound (-1) 1073741824 1 = 0 := by decide +kernel

-- A negative tie is visible at zero output offset and hidden by ReLU.
example : visible (-2) 1073741824 0 (-128) 127 1 = true ∧
    visible (-2) 1073741824 (-128) (-128) 127 1 = false ∧
    visible 1 1073741824 127 (-128) 127 1 = false := by decide +kernel

-- Full signed int32 is legal for shift 62, but the split has a tighter
-- first-stage bound than the extension. Do not use it indiscriminately.
example : Valid32 (-2147483648) 2147483647 62 ∧
    ¬Valid32 (-2147483648) 2147483647 31 ∧
    requantize (-2147483648) 2147483647 31 = -1 ∧
    (doubleWord (-2147483648) 2147483647 31).toInt = -1 ∧
    requantize 2147483647 2147483647 31 = 1 := by decide +kernel

example : Valid32 (applyScale32 1073741823 2147483647 31) 1073741824 31 :=
  second_valid (r := 1) (by decide) (by decide) (by decide)
