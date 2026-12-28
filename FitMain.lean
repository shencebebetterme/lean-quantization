import Quantization.Fit
import Lean.Data.Json

open Quantization Quantization.Fit Lean

private def usage : String :=
  "qfit ratio NUMERATOR DENOMINATOR INPUT_ZP OUTPUT_ZP\n" ++
  "qfit table INPUT_ZP OUTPUT_ZP < outputs.txt\n" ++
  "  Fixed signed-byte zero points. Search all positive scale32 SINGLE_ROUND profiles.\n" ++
  "  ratio gives an exact rational source with nearest-even rounding.\n" ++
  "  table takes 256 whitespace-separated signed-byte outputs for x=-128,...,127.\n" ++
  "  Exit 0: feasible. Exit 1: impossible. Exit 2: invalid arguments."

private def bad (msg : String) : IO UInt32 := do
  IO.eprintln s!"qfit: {msg}"
  return 2

private def zeros (i o : String) : Option (Int × Int) := do
  let iz ← i.toInt?
  let oz ← o.toInt?
  guard (Int8Value iz ∧ Int8Value oz)
  return (iz, oz)

private def intervalJson (pair : Nat × Interval) : Json :=
  Json.mkObj [("shift", toJson pair.1), ("min_multiplier", toJson pair.2.lo),
              ("max_multiplier", toJson pair.2.hi)]

private def run (source : Json) (want : Int → Int) (iz oz : Int) : IO UInt32 := do
  let ranges := solve want iz oz
  let picked := candidate ranges
  let candidateJson := picked.map fun (s, m) =>
    Json.mkObj [("shift", toJson s), ("multiplier", toJson m)]
  let count := ranges.foldl (fun n it => n + it.2.hi - it.2.lo + 1) (0 : Int)
  let status := if picked.isSome then "exact" else "impossible"
  let report := Json.mkObj [
    ("source", source), ("input_zero_point", toJson iz), ("output_zero_point", toJson oz),
    ("input_count", toJson bytes.length), ("status", toJson status),
    ("candidate", toJson candidateJson), ("parameter_pairs", toJson count),
    ("intervals", toJson (ranges.map intervalJson))]
  IO.println report.compress
  return if picked.isSome then 0 else 1

def main (args : List String) : IO UInt32 := do
  match args with
  | ["-h"] | ["--help"] => IO.println usage; return 0
  | ["ratio", as, bs, i, o] =>
    let some (iz, oz) := zeros i o | return ← bad "zero points must be signed bytes"
    let some a := as.toInt? | return ← bad "invalid numerator"
    let some b := bs.toInt? | return ← bad "invalid denominator"
    if a ≤ 0 || b ≤ 0 then return ← bad "numerator and denominator must be positive"
    let src := Json.mkObj [("kind", toJson "ratio"), ("numerator", toJson a), ("denominator", toJson b)]
    run src (ratio a b iz oz) iz oz
  | ["table", i, o] =>
    let some (iz, oz) := zeros i o | return ← bad "zero points must be signed bytes"
    let text ← (← IO.getStdin).readToEnd
    let words := (text.splitToList Char.isWhitespace).filter (!·.isEmpty)
    let some ys := words.mapM String.toInt? | return ← bad "non-integer table value"
    if ys.length != 256 || !ys.all (fun y => decide (Int8Value y)) then
      return ← bad "expected 256 signed bytes in ascending input order"
    let values := ys.toArray
    run (Json.mkObj [("kind", toJson "table")]) (fun x => values.getD (x + 128).toNat 0) iz oz
  | _ => bad usage
