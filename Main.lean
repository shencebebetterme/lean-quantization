import Quantization
import Lean.Data.Json

open Quantization Lean

private def usage : String :=
  "qaudit [demo | (scan | check | check-rvv | probes | rows | argmax) M SHIFT INPUT_ZP OUTPUT_ZP]\n" ++
  "  signed int8 DQ -> Q vs. TOSA scale32 SINGLE_ROUND, exact ratio M / 2^SHIFT\n" ++
  "  scan prints JSON, check also exits 1 on any mismatch, rows prints CSV\n" ++
  "  check-rvv compares RNE and RNU bytes and sticky vxsat, exit 1 on a difference\n" ++
  "  probes checks a pure right shift at up to two signed inputs, same exit policy as check-rvv\n" ++
  "  argmax reads one nonempty JSON array of signed bytes per line, exit 1 on a changed winner\n" ++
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

private def probes (p : Params) : IO UInt32 := do
  let some h := Probes.step? p | do
    IO.eprintln "qaudit: probes requires an exact ratio 1/2^k with k ≥ 1, use check-rvv for other ratios"
    return 2
  let values := Probes.witness p h false
  let flags := Probes.witness p h true
  let inputs := [p.iz + h, p.iz - 3 * h].filter fun x => decide (Int8Value x)
  let result := Json.mkObj [
    ("multiplier", toJson p.m), ("shift", toJson p.s),
    ("input_zero_point", toJson p.iz), ("output_zero_point", toJson p.oz),
    ("denominator", toJson (2 * h)), ("probe_inputs", toJson inputs),
    ("byte_equivalent", toJson values.isNone), ("equivalent", toJson flags.isNone),
    ("byte_witness", toJson (values.map (witnessJson p))),
    ("rvv_witness", toJson (flags.map (flagWitness p)))]
  IO.println result.compress
  return if flags.isNone then 0 else 1

private def decision (p : Params) (row : Nat) (line : String) : Except String (Json × Bool) := do
  -- Only integer tokens are accepted. Avoid exponent expansion on untrusted input.
  unless line.toList.all (fun c => c.isDigit || c.isWhitespace || "[],-".contains c) do
    throw "expected a JSON array of signed byte integers"
  let xs : Array Int ← fromJson? (← Json.parse line)
  unless xs.all (fun x => decide (Int8Value x)) do
    throw "score outside [-128, 127]"
  match h : xs.size with
  | 0 => throw "expected at least one class"
  | n + 1 =>
    let input := fun i : Fin (n + 1) => xs[i.val]'(by omega)
    let a := ArgMax.audit p input
    let changed := a.direct != a.reference
    let mismatches := xs.foldl (fun count x =>
        if p.onnx x != p.tosa x then count + 1 else count) 0
    return (Json.mkObj [
      ("row", toJson row), ("class_count", toJson xs.size),
      ("onnx", toJson a.reference.val), ("tosa", toJson a.direct.val),
      ("corrected", toJson a.corrected.val), ("robust", toJson a.robust),
      ("winner_changed", toJson changed), ("mismatching_codes", toJson mismatches)], changed)

private def decisions (p : Params) : IO UInt32 := do
  let stdin ← IO.getStdin
  let mut index := 0
  let mut anyChanged := false
  repeat
    let line ← stdin.getLine
    if line.isEmpty then break
    match decision p index line with
    | .error e =>
      IO.eprintln s!"qaudit: row {index}: {e}"
      return 2
    | .ok (entry, changed) =>
      IO.println entry.compress
      anyChanged := anyChanged || changed
      index := index + 1
  if index == 0 then
    IO.eprintln "qaudit: no score rows on stdin"
    return 2
  return if anyChanged then 1 else 0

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
    unless ["scan", "check", "check-rvv", "probes", "rows", "argmax"].contains cmd do
      IO.eprintln usage
      return 2
    match parse m s iz oz with
    | .error err => IO.eprintln s!"qaudit: {err}"; return 2
    | .ok p =>
      if cmd == "argmax" then return ← decisions p
      if cmd == "probes" then return ← probes p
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
