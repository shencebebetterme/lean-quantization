import Quantization.Pair.OrderDual
import Lean.Data.Json

open Lean Quantization.Order Quantization.Assignment.Matching

private def usage : String :=
  "qorderdual ORIGINAL.s8 REWRITTEN.s8 PROOF.json\n" ++
  "qorderdual --refute ORIGINAL.s8 PROOF.json\n" ++
  "Matrices are row-major signed int8. See examples/assignment/ORDER.md."

private structure JsonCut where
  price : Nat
  members : List Nat
  deriving FromJson

private structure Proof where
  k : Nat
  n : Nat
  scale : Nat
  vertex : List (Nat × Int)
  cuts : List JsonCut
  moves : List (Nat × Nat)
  deriving FromJson

private def updates {α : Type} (initial : Array α) (entries : List (Nat × α)) :
    Except String (Array α) := do
  let mut seen := Array.replicate initial.size false
  let mut out := initial
  for (i, x) in entries do
    if i ≥ initial.size then throw "index out of range"
    if seen.getD i false then throw "duplicate index"
    seen := seen.setIfInBounds i true
    out := out.setIfInBounds i x
  return out

private def parse (text : String) :
    Except String (Nat × Nat × Dual.Certificate × Array Nat) := do
  let s : Proof ← fromJson? (← Json.parse text)
  if s.k = 0 || s.n = 0 || s.k > 16384 || s.k % 2 != 0 then
    throw "expected positive N and even K between 2 and 16384"
  if s.scale = 0 && !s.moves.isEmpty then throw "infeasibility proof cannot contain an order"
  let y ← updates (Array.replicate s.k (0 : Int)) s.vertex
  let cuts ← s.cuts.mapM fun c => do
    let flags ← updates (Array.replicate s.k false) (c.members.map fun i => (i, true))
    return (⟨c.price, flags⟩ : Cut)
  let order ← updates (Array.range s.k) s.moves
  return (s.k / 2, s.n, ⟨s.scale, y, cuts⟩, order)

private def check (original : String) (candidate : Option String) (proof : String) :
    IO UInt32 := do
  match parse (← IO.FS.readFile proof) with
  | .error e => IO.eprintln s!"qorderdual: {e}"; return 2
  | .ok (m, n, s, order) =>
    let w ← IO.FS.readBinFile original
    if w.size != 2*m*n || (s.scale == 0) != candidate.isNone then
      IO.eprintln "qorderdual: inconsistent mode or source dimensions"
      return 2
    let p := fun i => order.getD i 0
    let accepted ← match candidate with
      | none => pure (Dual.refute w m n s)
      | some path => do pure (Dual.verify w (← IO.FS.readBinFile path) m n s p)
    if !accepted then
      IO.eprintln "qorderdual: invalid certificate or rewritten bytes"
      return 1
    let requiredPairs := required w m n
    let common := [("k", toJson (2*m)), ("n", toJson n), ("initial", toJson (initial w m n)),
      ("bad_pairs", toJson requiredPairs),
      ("permutation_bound", toJson (if requiredPairs = 1 then 2 else requiredPairs)),
      ("scale", toJson s.scale), ("scaled_dual", toJson (s.value m)),
      ("odd_cuts", toJson s.cuts.length)]
    let verdict := match candidate with
      | none => [("status", toJson "infeasible")]
      | some _ => [("status", toJson "optimal"), ("moved", toJson (moved m p)),
                   ("remaining", toJson 0), ("order", toJson order)]
    IO.println (Json.mkObj (common ++ verdict)).compress
    return 0

def main (args : List String) : IO UInt32 := do
  try
    match args with
    | ["--help"] | ["-h"] => IO.println usage; return 0
    | ["--refute", original, proof] => check original none proof
    | [original, candidate, proof] => check original (some candidate) proof
    | _ => IO.eprintln usage; return 2
  catch e =>
    IO.eprintln s!"qorderdual: {e}"
    return 2
