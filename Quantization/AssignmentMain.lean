import Quantization.AssignmentMatching
import Lean.Data.Json

open Quantization.Assignment Lean

private def usage : String :=
  "qassign WEIGHTS.bin CERT.txt\n" ++
  "  WEIGHTS.bin contains K × N row-major int8 bytes.\n" ++
  "  CERT.txt has four lines of space-separated integers.\n" ++
  "  First K N, then the zero-based permutation, then the left and right potentials.\n" ++
  "qassign --general WEIGHTS.bin CERT.txt\n" ++
  "  First K N D, then K row indices in pair order and K vertex potentials.\n" ++
  "  Each remaining line gives a nonnegative price and a K-bit mask for an odd cut."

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

private def pairs : List Nat → Matching.Pairs
  | i :: j :: rest => (i, j) :: pairs rest
  | _ => []

private def parseCut (line : String) : Except String Matching.Cut := do
  let [price, bits] := tokens line | throw "expected PRICE and a K-bit cut mask"
  let flags ← bits.toList.mapM fun c => match c with
    | '1' => pure true
    | '0' => pure false
    | _ => throw "a cut mask may contain only 0 and 1"
  return ⟨← parseNat price, flags.toArray⟩

private def parseGeneral (txt : String) : Except String (Nat × Nat × Matching.Certificate) := do
  let dims :: order :: vertex :: cuts := txt.trimAscii.toString.splitOn "\n"
    | throw "expected dimensions, row order, potentials and optional odd cuts"
  let [ks, ns, ds] := tokens dims | throw "expected K N D on the first line"
  let k ← parseNat ks
  let n ← parseNat ns
  let d ← parseNat ds
  let rows ← (tokens order).mapM parseNat
  if k % 2 != 0 || rows.length != k then throw "expected exactly K indices, K even"
  return (k, n, ⟨pairs rows, d, (← (tokens vertex).mapM parseInt).toArray, ← cuts.mapM parseCut⟩)

private def checkGeneral (w : ByteArray) (txt : String) : IO UInt32 := do
  match parseGeneral txt with
  | .error msg => IO.eprintln s!"qassign: {msg}"; return 2
  | .ok (k, n, s) =>
    unless Matching.Shape w k n s do
      IO.eprintln "qassign: check positive K, N, D, weight byte count and K-wide vectors"
      return 2
    unless Matching.accept w k n s do
      IO.eprintln "qassign: invalid perfect matching, odd cut, objective equality or edge bound"
      return 1
    IO.println (Json.mkObj [
      ("k", toJson k), ("n", toJson n), ("identity_cost", toJson (total (k/2) (edge w n) id)),
      ("cost", toJson (Matching.total (pairEdge w n) s.pairs)),
      ("scale", toJson s.scale), ("scaled_dual", toJson (Matching.dual k s.potential s.cuts)),
      ("odd_cuts", toJson s.cuts.length), ("order", toJson (Matching.endpoints s.pairs)),
      ("optimal", toJson true)]).compress
    return 0

private def run (verify : ByteArray → String → IO UInt32)
    (weights certificate : String) : IO UInt32 := do
  try
    verify (← IO.FS.readBinFile weights) (← IO.FS.readFile certificate)
  catch e =>
    IO.eprintln s!"qassign: {e}"
    return 2

def main (args : List String) : IO UInt32 := do
  match args with
  | ["--help"] | ["-h"] => IO.println usage; return 0
  | [weights, certificate] => run check weights certificate
  | ["--general", weights, certificate] => run checkGeneral weights certificate
  | _ => IO.eprintln usage; return 2
