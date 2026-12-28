import Quantization.Pair.Head

open Quantization.Head

private def usage : String :=
  "qpool HIDDEN.f32 MASK.u8 CENTERS.f64 PRED.u8 [TOKENS WIDTH CLASSES]\n" ++
  "Little-endian, row-major. Defaults: 64 tokens, width 384, 77 classes.\n" ++
  "One unsigned predicted class id per row. Input sizes must be exact."

private def dimensions (args : List String) : Option (Nat × Nat × Nat) := do
  if args.isEmpty then return (64, 384, 77)
  let [l, w, c] := args | none
  return (← l.toNat?, ← w.toNat?, ← c.toNat?)

def main (args : List String) : IO UInt32 := do
  let hidden :: masks :: centers :: claims :: shape := args | IO.eprintln usage; return 2
  let some (len, width, count) := dimensions shape | IO.eprintln usage; return 2
  try
    let d : Data := ⟨← IO.FS.readBinFile hidden, ← IO.FS.readBinFile masks,
                     ← IO.FS.readBinFile centers, ← IO.FS.readBinFile claims⟩
    let s : Shape := ⟨d.claims.size, len, width, count-1⟩
    if count == 0 || !decide (s.fits d) then
      IO.eprintln usage
      return 2
    let verified := check s d
    IO.println ("{\"rows\":" ++ toString s.rows ++ ",\"width\":" ++ toString width ++
      ",\"tokens\":" ++ toString len ++ ",\"classes\":" ++ toString count ++
      ",\"accepted\":" ++ toString verified ++ "}")
    return if verified then 0 else 1
  catch e =>
    IO.eprintln e
    return 2
