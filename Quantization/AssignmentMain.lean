import Quantization.Assignment
import Lean.Data.Json

open Quantization.Assignment Lean

private def usage : String :=
  "qassign WEIGHTS.bin CERT.txt\n" ++
  "  WEIGHTS.bin contains K × N row-major int8 bytes.\n" ++
  "  CERT.txt has four lines of space-separated integers.\n" ++
  "  First K N, then the zero-based permutation, then the left and right potentials."

private def tokens (line : String) : List String :=
  (line.splitToList Char.isWhitespace).filter (!·.isEmpty)

private def parseNat (s : String) : Except String Nat :=
  match s.toNat? with
  | some x => .ok x
  | none => .error "expected a nonnegative decimal integer"

private def parseInt (s : String) : Except String Int :=
  match s.toInt? with
  | some x => .ok x
  | none => .error "expected an integer potential"

private def parse (txt : String) : Except String (Nat × Nat × Certificate) := do
  let [dims, p, u, v] := txt.trimAscii.toString.splitOn "\n"
    | throw "expected exactly four lines"
  let [ks, ns] := tokens dims | throw "expected K N on the first line"
  let k ← parseNat ks
  let n ← parseNat ns
  if k == 0 || k % 2 != 0 || n == 0 then
    throw "K must be even and positive, N must be positive"
  let s : Certificate := ⟨(← (tokens p).mapM parseNat).toArray,
    (← (tokens u).mapM parseInt).toArray, (← (tokens v).mapM parseInt).toArray⟩
  return (k / 2, n, s)

private def check (w : ByteArray) (txt : String) : IO UInt32 := do
  match parse txt with
  | .error msg => IO.eprintln s!"qassign: {msg}"; return 2
  | .ok (m, n, s) =>
    unless Shape w m n s do
      IO.eprintln s!"qassign: expected {2*m*n} bytes and three vectors of length {m}"
      return 2
    unless accept w m n s do
      IO.eprintln "qassign: invalid permutation, selected-edge equality or dual bound"
      return 1
    let c := edge w n
    IO.println (Json.mkObj [
      ("k", toJson (2*m)), ("n", toJson n), ("identity_cost", toJson (total m c id)),
      ("cost", toJson (total m c s.p)), ("dual", toJson (dual m s.u s.v)),
      ("optimal", toJson true)]).compress
    return 0

def main (args : List String) : IO UInt32 := do
  match args with
  | ["--help"] | ["-h"] => IO.println usage; return 0
  | [weights, certificate] =>
    try
      check (← IO.FS.readBinFile weights) (← IO.FS.readFile certificate)
    catch e =>
      IO.eprintln s!"qassign: {e}"
      return 2
  | _ => IO.eprintln usage; return 2
