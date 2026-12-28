import Pipeline
import LayoutCase
import Lean.Data.Json
import Quantization.Half

/-!
Executable witness for the small checkpoint produced by demo.py.
shlo-check emits LayoutCase.lean from layout.json and Lean checks the result.
-/

open Deployment StableHLO Quantization Lean

private def plan : Arrow.Plan := [⟨1, 258⟩, ⟨1, 256⟩]

private def load (file : System.FilePath) : IO Source := do
  let .ok r ← SafeTensors.inspectFile file | throw (IO.userError "invalid checkpoint")
  let some t := r.tensors.attach.find? (fun t => t.val.name == "codes")
    | throw (IO.userError "missing codes")
  if h : t.val.dtype = .I8 then
    let bytes ← IO.FS.readBinFile file
    let a := bytes.extract (8 + r.headerBytes) bytes.size
    if same : a.size = r.dataBytes then
      return ⟨r, a, same, t.val, t.property, h⟩
    throw (IO.userError "payload length changed")
  throw (IO.userError "expected I8")

def main (args : List String) : IO Unit := do
  let [file] := args | throw (IO.userError "expected one demo fixture")
  let f ← load file
  let .ok _ := f.view.check | throw (IO.userError "unexpected Arrow error")
  let .ok q := rewrite.lower | throw (IO.userError "invalid rewrite pair")
  let .equivalent _ := q.before.check q.after 0 | throw (IO.userError "unproven rewrite")
  unless rewrite.input.prod == (f.selected plan).length do
    throw (IO.userError "the slice does not fit the tensor shape")
  let params := fun _ : Index q.output => half 0 0
  let js := (List.finRange q.output.prod).map (Index.decode q.output)
  let input := f.fromView plan rewrite.input
  let cols := js.map fun j =>
    let i := q.after.pull j
    Json.arr #[toJson ((f.selected plan).offset + i.encode.val), toJson (input i).toInt,
      toJson (f.baseline plan q.before params j), toJson (f.direct plan q.after params j),
      toJson (f.optimized plan q.after params j)]
  IO.println (toJson cols).compress
