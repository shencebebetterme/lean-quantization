import Quantization
import Lean.Data.Json

open Quantization Lean

private def usage : String :=
  "qaudit [demo | scan M SHIFT INPUT_ZP OUTPUT_ZP | check M SHIFT INPUT_ZP OUTPUT_ZP | check-rvv M SHIFT INPUT_ZP OUTPUT_ZP | rows M SHIFT INPUT_ZP OUTPUT_ZP]\n" ++
  "  signed int8 DQ -> Q vs. TOSA scale32 SINGLE_ROUND, exact ratio M / 2^SHIFT\n" ++
  "  scan prints JSON, check also exits 1 on any mismatch, rows prints CSV\n" ++
  "  check-rvv compares RNE and RNU bytes and sticky vxsat, exit 1 on a difference\n" ++
  "  1 <= M <= 2147483647, 2 <= SHIFT <= 62, signed-byte zero points\n" ++
  "  all centered inputs must fit the TOSA shift-dependent domain"

private def parse (ms ss izs ozs : String) : Except String Params := do
  let some m := ms.toInt? | throw "M must be an integer"
  let some s := ss.toNat? | throw "SHIFT must be a natural number"
  let some iz := izs.toInt? | throw "INPUT_ZP must be an integer"
  let some oz := ozs.toInt? | throw "OUTPUT_ZP must be an integer"
  if m < 1 || 2147483647 < m then throw "M must be in [1, 2147483647]"
  if s < 2 || 62 < s then throw "SHIFT must be in [2, 62]"
  if ¬ Int8Value iz ∨ ¬ Int8Value oz then throw "zero points must be in [-128, 127]"
  let p : Params := ⟨m, s, iz, oz⟩
  if !p.valid then throw "some centered inputs fall outside [-2^(SHIFT-1), 2^(SHIFT-1))"
  return p

private def header := "x,onnx,tosa,corrected,rvv_rne,rvv_rnu"

private def row (p : Params) (x : Int) : String :=
  String.intercalate "," ([x, p.onnx x, p.tosa x, p.repaired x, p.rvv .rne x, p.rvv .rnu x].map toString)

private def witnessJson (p : Params) (x : Int) : Json := Json.mkObj [
  ("x", toJson x), ("onnx", toJson (p.onnx x)), ("tosa", toJson (p.tosa x)),
  ("corrected", toJson (p.repaired x))]

private def report (p : Params) : Json :=
  let diffs := p.mismatches
  let corrected := bytes.filter fun x => p.onnx x != p.repaired x
  let rne := bytes.filter fun x => p.onnx x != p.rvv .rne x
  let rnu := bytes.filter fun x => p.tosa x != p.rvv .rnu x
  let ties := bytes.filter fun x => decide (evenTie (p.product x) (2 ^ p.s))
  Json.mkObj [
    ("input_type", toJson "int8"), ("output_type", toJson "int8"),
    ("multiplier", toJson p.m), ("shift", toJson p.s),
    ("input_zero_point", toJson p.iz), ("output_zero_point", toJson p.oz),
    ("input_count", toJson bytes.length), ("equivalent", toJson p.accept),
    ("mismatches", toJson diffs.length), ("mismatch_inputs", toJson diffs),
    ("first_mismatch", toJson (diffs.head?.map (witnessJson p))),
    ("hidden_by_saturation", toJson (ties.length - diffs.length)),
    ("corrected_mismatches", toJson corrected.length),
    ("rvv_rne_vs_onnx_mismatches", toJson rne.length),
    ("rvv_rnu_vs_tosa_mismatches", toJson rnu.length)]

private def flagWitness (p : Params) (x : Int) : Json :=
  let b := BitVec.ofInt 8 x
  let e := RvvPipeline.lane p .rne b
  let u := RvvPipeline.lane p .rnu b
  Json.mkObj [
    ("x", toJson x), ("rne", toJson e.fst.toInt), ("rnu", toJson u.fst.toInt),
    ("rne_saturated", toJson e.snd), ("rnu_saturated", toJson u.snd)]

private def flagReport (p : Params) : Json :=
  let diffs := RvvPipeline.witnesses p
  let sticky (path : RvvPipeline.Path) :=
    (RvvPipeline.run p path false (bytes.map (BitVec.ofInt 8))).snd
  Json.mkObj [
    ("observations", toJson ["signed_int8", "vxsat"]),
    ("multiplier", toJson p.m), ("shift", toJson p.s),
    ("input_zero_point", toJson p.iz), ("output_zero_point", toJson p.oz),
    ("input_count", toJson bytes.length), ("equivalent", toJson (RvvPipeline.accept p)),
    ("byte_equivalent", toJson p.accept),
    ("mismatches", toJson diffs.length), ("mismatch_inputs", toJson diffs),
    ("first_mismatch", toJson (diffs.head?.map (flagWitness p))),
    ("vxsat_after_sweep", Json.mkObj [
      ("rne", toJson (sticky .rne)), ("rnu", toJson (sticky .rnu)),
      ("repaired", toJson (sticky .repaired))])]

private def demo : IO Unit := do
  let p := half 0 0
  IO.println "signed int8 | exact scale ratio 1/2 | both zero points 0"
  IO.println "ONNX nearest-even vs. TOSA SINGLE_ROUND (m=1073741824, shift=31)"
  IO.println header
  for x in [0, 1, 2, 3, 5, -1, -3] do
    IO.println (row p x)
  let corrected := bytes.filter fun x => p.onnx x != p.repaired x
  IO.println s!"mismatches: {p.mismatches.length}/{bytes.length} (x mod 4 = 1)"
  IO.println s!"after pre-saturation correction: {corrected.length}/{bytes.length}"
  IO.println "Run qaudit scan 1073741824 31 0 0 for all counterexamples."

def main (args : List String) : IO UInt32 := do
  match args with
  | [] | ["demo"] => demo; return 0
  | ["-h"] | ["--help"] => IO.println usage; return 0
  | [cmd, m, s, iz, oz] =>
    if cmd != "scan" && cmd != "check" && cmd != "check-rvv" && cmd != "rows" then
      IO.eprintln usage
      return 2
    match parse m s iz oz with
    | .error err => IO.eprintln s!"qaudit: {err}"; return 2
    | .ok p =>
      if cmd == "check-rvv" then
        IO.println (flagReport p).compress
        return if RvvPipeline.accept p then 0 else 1
      if cmd == "rows" then
        IO.println header
        for x in bytes do
          IO.println (row p x)
      else
        IO.println (report p).compress
      return if cmd == "check" && !p.accept then 1 else 0
  | _ => IO.eprintln usage; return 2
