import Quantization.Pair.OrderClauses
import Lean.Data.Json

open Lean Quantization.Order Quantization.Assignment.Matching

private def usage : String :=
  "qorderdual ORIGINAL.s8 REWRITTEN.s8 PROOF.json\n" ++
  "qorderdual --refute ORIGINAL.s8 PROOF.json\n" ++
  "qorderdual --cover SITES.s8 PROOF.json\n" ++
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

private structure JsonClause where
  labels : List Nat
  chain : List Nat
  row : Nat
  restricted : Bool
  deriving FromJson

private structure Collection where
  k : Nat
  sites : List (Nat × Nat)
  tables : List (List (Nat × Nat))
  star : Option (Nat × Nat)
  clauses? : Option (Nat × List JsonClause) := none
  deriving FromJson

private structure Parsed where
  m : Nat
  sites : List Cover.Site
  orders : List (Array Nat)
  star : Option Cover.Star
  extra : Option (Nat × List Cover.Clause)

private def parseCollection (data : ByteArray) (text : String) : Except String Parsed := do
  let s : Collection ← fromJson? (← Json.parse text)
  if s.k = 0 || s.k > 16384 || s.k % 2 != 0 then
    throw "expected an even K between 2 and 16384"
  let mut offset := 0
  let mut sites := []
  for (n, owner) in s.sites do
    let stop := offset + s.k*n
    if n = 0 || data.size < stop then throw "missing weight bytes or empty site"
    sites := (⟨data.extract offset stop, n, owner⟩ : Cover.Site) :: sites
    offset := stop
  if offset != data.size then throw "trailing weights"
  let orders ← s.tables.mapM (updates (Array.range s.k))
  let star := s.star.map fun (center, row) => (⟨center, row⟩ : Cover.Star)
  if star.isSome && s.clauses?.isSome then throw "expected either a star or clauses"
  let extra := s.clauses?.map fun (d, cs) =>
    (d, cs.map fun c => (⟨c.labels, c.chain, c.row, c.restricted⟩ : Cover.Clause))
  return ⟨s.k / 2, sites.reverse, orders, star, extra⟩

private def checkCollection (src proof : String) : IO UInt32 := do
  match parseCollection (← IO.FS.readBinFile src) (← IO.FS.readFile proof) with
  | .error e => IO.eprintln s!"qorderdual: {e}"; return 2
  | .ok ⟨m, sites, orders, star, extra⟩ =>
    let tables : List Cover.Table := orders.map fun t i => t.getD i 0
    let accepted := match extra with
      | none => Cover.accept m sites tables star
      | some (d, cs) => Cover.verify m sites tables cs d
    if !accepted then
      IO.eprintln "qorderdual: invalid assignment, order, obstruction or optimality claim"
      return 1
    let report := [("status", toJson "optimal"), ("k", toJson (2*m)),
      ("sites", toJson sites.length), ("orders", toJson orders),
      ("moved", toJson (Cover.cost m tables)), ("star", toJson star.isSome)]
    let details := match extra with
      | none => []
      | some (d, cs) => [("depth", toJson d), ("clauses", toJson cs.length)]
    IO.println (Json.mkObj (report ++ details)).compress
    return 0

def main (args : List String) : IO UInt32 := do
  try
    match args with
    | ["--help"] | ["-h"] => IO.println usage; return 0
    | ["--cover", original, proof] => checkCollection original proof
    | ["--refute", original, proof] => check original none proof
    | [original, candidate, proof] => check original (some candidate) proof
    | _ => IO.eprintln usage; return 2
  catch e =>
    IO.eprintln s!"qorderdual: {e}"
    return 2
