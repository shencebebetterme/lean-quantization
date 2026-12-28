import Quantization.Probes

open Quantization

-- An execution check of the two-probe implementation, independent of the
-- universal proofs. Use -129 only as an out-of-domain "no witness" marker.
def main : IO Unit := do
  let stdout ← IO.getStdout
  for iz in bytes do
    let mut row := ""
    for oz in bytes do
      let p := half iz oz
      let b := (Probes.witness p 1 false).getD (-129)
      let f := (Probes.witness p 1 true).getD (-129)
      row := row ++ s!"{b} {f} "
    stdout.putStrLn row
