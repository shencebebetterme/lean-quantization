import Quantization.Pair.Order

open Quantization.Order

private def usage :=
  "qorder ORIGINAL.s8 REWRITTEN.s8 ORDER.txt\n" ++
  "Both matrices must be row-major signed K×N bytes. Provide K N followed by K indices.\n" ++
  "Matrices with equal K may be concatenated over N to certify a shared layout."

def main (args : List String) : IO UInt32 := do
  let [original, candidate, plan] := args | IO.eprintln usage; return 2
  try
    let words := ((← IO.FS.readFile plan).splitToList Char.isWhitespace).filter (!·.isEmpty)
    let some (k :: n :: ids) := words.mapM String.toNat? | IO.eprintln usage; return 2
    if k == 0 || k > 16384 || k % 2 != 0 || n == 0 || ids.length != k then
      IO.eprintln usage
      return 2
    let w ← IO.FS.readBinFile original
    let v ← IO.FS.readBinFile candidate
    if w.size != k*n || v.size != k*n then
      IO.eprintln "matrix size mismatch"
      return 2
    let m := k/2
    let indices := ids.toArray
    let p := fun i => indices.getD i 0
    if !verify w v m n p then
      IO.println "{\"accepted\":false}"
      return 1
    IO.println ("{\"accepted\":true,\"k\":" ++ toString k ++ ",\"n\":" ++ toString n ++
      ",\"initial\":" ++ toString (initial w m n) ++ ",\"remaining\":0,\"moved\":" ++
      toString (moved m p) ++ ",\"lower_bound\":" ++ toString (permutationBound w m n) ++ "}")
    return 0
  catch e =>
    IO.eprintln e
    return 2
