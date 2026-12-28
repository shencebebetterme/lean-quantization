import Quantization.Greedy

open Quantization.Greedy

private def usage : String :=
  "qgreedy [--config VOCAB LIMIT EOS_A EOS_B] LOGITS.f32 TOKEN0 [TOKEN1 ...]\n" ++
  "Supply one little-endian binary32 vocabulary row per claimed token.\n" ++
  "Defaults are 151936 words per row, up to 16 rows, stop IDs 151643 and 151645."

private def parse (args : List String) : Option (Config × String × Array Nat) := do
  let (cfg, rest) ← match args with
    | "--config" :: v :: n :: a :: b :: xs => do
      pure (⟨← v.toNat?, ← n.toNat?, ← a.toNat?, ← b.toNat?⟩, xs)
    | xs => pure (qwen, xs)
  let path :: ids := rest | none
  if ids.isEmpty then none else pure (cfg, path, (← ids.mapM String.toNat?).toArray)

def main (args : List String) : IO UInt32 := do
  let some (cfg, path, tokens) := parse args | IO.eprintln usage; return 2
  try
    let logits ← IO.FS.readBinFile path
    let ok := check cfg logits tokens
    IO.println ("{\"accepted\":" ++ toString ok ++ ",\"rows\":" ++ toString tokens.size ++
      ",\"vocab\":" ++ toString cfg.vocab ++ ",\"budget\":" ++ toString cfg.budget ++
      ",\"tokens\":" ++ toString tokens.toList ++ "}")
    return if ok then 0 else 1
  catch e =>
    IO.eprintln e
    return 2
