import Quantization.Greedy

open Quantization.Greedy

private def usage : String :=
  "qgreedy [--config VOCAB LIMIT EOS_A EOS_B] LOGITS.f32 TOKEN0 [TOKEN1 ...]\n" ++
  "qgreedy --rows LOGITS.f32 IDS.i32 [VOCAB [BLOCK_ROWS]]\n" ++
  "Supply one little-endian binary32 vocabulary row per claimed token.\n" ++
  "Defaults are 151936 words per row, up to 16 rows, stop IDs 151643 and 151645.\n" ++
  "With --rows, stream blocks of 128 rows and signed little-endian i32 predictions.\n" ++
  "In this mode there are no stop tokens or length limits."

private def parse (args : List String) : Option (Config × String × Array Nat) := do
  let (cfg, rest) ← match args with
    | "--config" :: v :: n :: a :: b :: xs => do
      pure (⟨← v.toNat?, ← n.toNat?, ← a.toNat?, ← b.toNat?⟩, xs)
    | xs => pure (qwen, xs)
  let path :: ids := rest | none
  if ids.isEmpty then none else pure (cfg, path, (← ids.mapM String.toNat?).toArray)

private def readUpTo (h : IO.FS.Handle) (size : Nat) : IO ByteArray := do
  let mut buf ← h.read size.toUSize
  while buf.size < size do
    let more ← h.read (size - buf.size).toUSize
    if more.isEmpty then break
    buf := buf ++ more
  return buf

private def verifyRows (logits ids : IO.FS.Handle) (vocab block : Nat) : IO UInt32 := do
  let mut rows := 0
  let mut blocks := 0
  let mut ok := false
  repeat
    let pred ← readUpTo ids (4*block)
    if pred.isEmpty then
      ok := rows > 0 && (← logits.read 1).isEmpty
      break
    let n := pred.size / 4
    if pred.size % 4 != 0 then break
    let a ← readUpTo logits (4*vocab*n)
    if !Rows.check a pred vocab n then break
    rows := rows + n
    blocks := blocks + 1
  IO.println ("{\"accepted\":" ++ toString ok ++ ",\"rows\":" ++ toString rows ++
    ",\"vocab\":" ++ toString vocab ++ ",\"blocks\":" ++ toString blocks ++ "}")
  return if ok then 0 else 1

private def sizes : List String → Option (Nat × Nat)
  | [] => some (qwen.vocab, 128)
  | [v] => do pure (← v.toNat?, 128)
  | [v, b] => do pure (← v.toNat?, ← b.toNat?)
  | _ => none

def main (args : List String) : IO UInt32 := do
  try
    if let "--rows" :: logits :: ids :: rest := args then
      let some (vocab, block) := sizes rest | IO.eprintln usage; return 2
      unless 0 < vocab && vocab ≤ 2^31 && 0 < block && 4*vocab*block < USize.size do
        IO.eprintln usage
        return 2
      return ← IO.FS.withFile logits .read fun a =>
        IO.FS.withFile ids .read fun p => verifyRows a p vocab block
    let some (cfg, path, tokens) := parse args | IO.eprintln usage; return 2
    let logits ← IO.FS.readBinFile path
    let ok := check cfg logits tokens
    IO.println ("{\"accepted\":" ++ toString ok ++ ",\"rows\":" ++ toString tokens.size ++
      ",\"vocab\":" ++ toString cfg.vocab ++ ",\"budget\":" ++ toString cfg.budget ++
      ",\"tokens\":" ++ toString tokens.toList ++ "}")
    return if ok then 0 else 1
  catch e =>
    IO.eprintln e
    return 2
