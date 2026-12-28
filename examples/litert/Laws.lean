import Quantization.LiteGraph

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

-- The signed path restores the tie that the ReLU specialization can ignore.
example : portable (-2) 1073741824 0 (-128) 127 1 = -1 ∧
    signedInput (applyScale32 (-1073741824) 2147483647 31) = -1073741824 := by
  decide +kernel

-- No spare bit. An i32 proof alone would have allowed this shape.
example : (Conv.mk 65536 1 0 0 0 0).shape.Safe ∧
    ¬(Conv.mk 65536 1 0 0 0 0).Safe := by decide +kernel

example : ¬(Scale.mk 1073741824 32).Valid ∧ ¬(Scale.mk (-1) 5).Valid ∧
    ¬(Conv.mk 27 32 0 128 0 0).Safe := by decide +kernel

private def residual : Residual.Add :=
  ⟨⟨1073741824, 0⟩, ⟨1610612736, 1⟩, ⟨1073741824, 18⟩, 0, 0, 0⟩

example : residual.Valid ∧ residual.eval 5 (-2) = 4 ∧
    residual.lower .extension 5 (-2) = 4 ∧ residual.lower .core 5 (-2) = 4 := by
  decide +kernel

example : Mean.sourceSum [3, -2, 9, 8] (-1) = 22 ∧
    Mean.targetSum [3, -2, 9, 8] (-1) = 22 := by decide +kernel

open Quantization.Lite.Graph

-- A 4×4 stride-two convolution has only a bottom and right halo.
private def tiny : Filter := ⟨⟨0, 4, 1, -1⟩, 1, 3, 2, false, ⟨9, 1, -1, 0, 0, 0⟩⟩
private def ones : Parameters := fun _ _ => ⟨fun _ => store 1, 0, ⟨1073741824, 0⟩⟩
private def input : Memory := fun _ _ => store 1

example : verify [tiny.input] [.conv tiny] = true ∧
    tiny.out = ⟨1, 2, 1, 0⟩ ∧ tiny.leadingPad = 0 ∧
    tiny.eval ones .source input ⟨0, 0, 0⟩ = 9 ∧
    tiny.eval ones .source input ⟨1, 1, 0⟩ = 4 ∧
    tiny.eval ones (.tosa .core) input ⟨1, 1, 0⟩ = 4 ∧
    tiny.eval ones (.tosa .extension) input ⟨1, 1, 0⟩ = 4 := by decide +kernel

-- The input of the second channel cannot leak through depthwise filtering.
private def depth : Filter := ⟨⟨0, 3, 2, -1⟩, 1, 3, 1, true, ⟨9, 2, -1, 0, 0, 0⟩⟩

example : depth.Valid ∧ depth.leadingPad = 1 ∧
    depth.load (fun i => store i.channel) ⟨0, 0, 1⟩ 0 = none ∧
    depth.load (fun i => store i.channel) ⟨0, 0, 1⟩ 4 = some (store 1) ∧
    depth.load (fun i => store i.channel) ⟨0, 0, 0⟩ 4 = some (store 0) := by decide +kernel

-- Missing producer, reused slot, inconsistent input, wrong reduction size.
example : verify [] [.conv tiny] = false ∧
    verify [tiny.input] [.conv tiny, .conv tiny] = false ∧
    verify [⟨0, 4, 1, 0⟩] [.conv tiny] = false ∧
    verify [depth.input] [.conv {depth with depthwise := false}] = false := by decide +kernel
