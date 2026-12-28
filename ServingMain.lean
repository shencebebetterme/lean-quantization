import Quantization.Serving

/-! Read a normalized decoder plan. Files are extracted by
    examples/deploy/chain.py from two immutable ONNX exports. -/

open Quantization.Deployment System

def parseNode (line : String) : Option Node := do
  match line.splitOn " " with
  | ["O", code] =>
    guard (!code.isEmpty)
    return .opaqueOp code
  | ["P", id, wires] =>
    guard (!wires.isEmpty)
    return .project (← id.toNat?) wires
  | _ => none

def readNodes (path : FilePath) : IO (List Node) := do
  let some ns := (← IO.FS.lines path).toList.mapM parseNode
    | throw (IO.userError "invalid node trace")
  return ns

def readSite (dir : FilePath) (line : String) : IO Site := do
  let some [index, k, n, mode] := (line.splitOn " ").mapM String.toNat?
    | throw (IO.userError "invalid projection descriptor")
  if k == 0 || k % 2 != 0 || k > 16384 || n == 0 || mode > 1 then
    throw (IO.userError "invalid projection geometry or route")
  let file := fun (suffix : String) => dir / (toString index ++ "." ++ suffix)
  let route ← if mode == 1 then pure Route.unsigned else do
    let words := ((← IO.FS.readFile (file "order")).trimAscii.toString).splitOn " "
    let some ns := words.mapM String.toNat? | throw (IO.userError "invalid gather")
    pure (Route.signed ns.toArray)
  return ⟨index, k/2, n, ← IO.FS.readBinFile (file "s8"),
    ← IO.FS.readBinFile (file "out"), ← IO.FS.readBinFile (file "zero"),
    ← IO.FS.readBinFile (file "target-zero"), route⟩

def main (args : List String) : IO UInt32 := do
  let [folder] := args | IO.eprintln "usage: qserve directory"; return 2
  try
    let dir : FilePath := folder
    let ns ← readNodes (dir / "source.trace")
    let out ← readNodes (dir / "target.trace")
    let sites ← (← IO.FS.lines (dir / "catalog")).toList.mapM (readSite dir)
    let plan : Plan := ⟨ns, out, sites⟩
    if !plan.check then
      IO.println "{\"accepted\":false}"
      return 1
    let unsigned := sites.countP fun s => match s.route with
      | .unsigned => true
      | .signed _ => false
    let bytes := (sites.map fun s => s.w.size).sum
    let zeros := (sites.map fun s => s.oldZ.size).sum
    IO.println ("{\"accepted\":true,\"nodes\":" ++ toString ns.length ++
      ",\"signed\":" ++ toString (sites.length - unsigned) ++
      ",\"unsigned\":" ++ toString unsigned ++
      ",\"weights\":" ++ toString bytes ++ ",\"zero_points\":" ++ toString zeros ++ "}")
    return 0
  catch e =>
    IO.eprintln e
    return 2
