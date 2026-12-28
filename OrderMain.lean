import Quantization.Pair.Isolated
import Quantization.Pair.ByteShift
import Quantization.Linear.Bytes

open Quantization.Order

private def usage :=
  "qorder [--clean] ORIGINAL.s8 REWRITTEN.s8 ORDER.txt\n" ++
  "qorder --shift ORIGINAL.s8 RECODED.u8\n" ++
  "qorder --isolated ORIGINAL.s8 K N ROW RECORDS.bin\n" ++
  "Both matrices must be row-major signed K×N bytes. Provide K N followed by K indices.\n" ++
  "Matrices with equal K may be concatenated over N to certify a shared layout.\n" ++
  "By default the order must attain the simple movement bound. --clean checks exactness only."

def main (args : List String) : IO UInt32 := do
  try
    if let ["--shift", a, b] := args then
      let w ← IO.FS.readBinFile a
      let v ← IO.FS.readBinFile b
      let ok := w.size != 0 && Quantization.ByteShift.check w v
      IO.println ("{\"accepted\":" ++ toString ok ++ ",\"bytes\":" ++ toString w.size ++ "}")
      return if ok then 0 else 1
    if let ["--isolated", a, sk, sn, sr, file] := args then
      let some [k,n,r] := [sk,sn,sr].mapM String.toNat? | IO.eprintln usage; return 2
      let w ← IO.FS.readBinFile a
      let data ← IO.FS.readBinFile file
      if k == 0 || k > 16384 || k % 2 != 0 || r ≥ k || n == 0 ||
          w.size != k*n || data.size != 6*k then
        IO.eprintln usage
        return 2
      let val := Quantization.Linear.Radix.readLE data 0 data.size
      let ok := Isolated.verify w (k/2) n r val
      IO.println ("{\"accepted\":" ++ toString ok ++ ",\"row\":" ++ toString r ++
        ",\"partners\":" ++ toString (k-1) ++ "}")
      return if ok then 0 else 1
    let clean := args.head? == some "--clean"
    let [original, candidate, plan] := if clean then args.drop 1 else args
      | IO.eprintln usage; return 2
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
    let check := if clean then verifyClean else verify
    if !check w v m n p then
      IO.println "{\"accepted\":false}"
      return 1
    IO.println ("{\"accepted\":true,\"k\":" ++ toString k ++ ",\"n\":" ++ toString n ++
      ",\"initial\":" ++ toString (initial w m n) ++ ",\"remaining\":0,\"moved\":" ++
      toString (moved m p) ++ ",\"lower_bound\":" ++ toString (permutationBound w m n) ++ "}")
    return 0
  catch e =>
    IO.eprintln e
    return 2
