import Quantization.ArgMax

open Quantization Quantization.ArgMax

/-- Emit the complete, duplicate-free witness list proved by
`mem_changedPairs` and `changedPairs_nodup`. -/
def main : IO Unit := do
  for (a, b) in changedPairs do
    IO.println s!"{a},{b},{pair (half 0 0).onnx a b},{pair (half 0 0).tosa a b},{pair (half 0 0).repaired a b}"
