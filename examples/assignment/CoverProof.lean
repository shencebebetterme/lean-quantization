import Quantization.Pair.OrderCover

/-!
Two four-row projections of Qwen3-0.6B. Both sites need changes in
the same two pairs. Each admits a different unique legal matching.
No number of tables permits fewer than four total moved entries.
-/

namespace CoverProof

open Quantization Quantization.Order

/-- Rows [510, 511, 964, 965], columns [3024, 3539, 3981, 4033]
of the column join of nodes [115, 119, 123]. -/
def left : ByteArray := ⟨(#[
  16, -58,  34,  29,
  77,  11, 104,   1,
  53,  -9, -41, -94,
  -5, -77, -13, -52] : Array Int).map (·.toInt8.toUInt8)⟩

/-- Same rows, columns [3397, 3570, 3580, 3788]
of the column join of nodes [621, 625, 629]. -/
def right : ByteArray := ⟨(#[
  -49,  19,  58,  31,
   43,  -1,  83, -73,
  -80, -47, -23,  -8,
   -5, -88, -33, -81] : Array Int).map (·.toInt8.toUInt8)⟩

def sites : List Cover.Site := [⟨left, 4, 0⟩, ⟨right, 4, 1⟩]
def tables : List Cover.Table :=
  [fun i => #[0, 2, 1, 3].getD i 0, fun i => #[0, 3, 2, 1].getD i 0]

theorem accepted : Cover.accept 2 sites tables (some ⟨0, 0⟩) = true := by decide +kernel

theorem gap : Cover.baseBound 2 sites = 2 ∧ Cover.cost 2 tables = 4 := by decide +kernel

theorem minimum {z : Int} (hz : Pair.U8 z) {other : List Cover.Table}
    (ok : Cover.ExactCover 2 sites other z) : 4 ≤ Cover.cost 2 other := by
  rw [← gap.2]
  exact (Cover.optimal_exact accepted hz).2 other ok

end CoverProof

#print axioms CoverProof.minimum

def main (args : List String) : IO Unit := do
  let [out] := args | throw (IO.userError "expected an output directory")
  let dir : System.FilePath := out
  IO.FS.createDirAll dir
  IO.FS.writeBinFile (dir / "left.s8") CoverProof.left
  IO.FS.writeBinFile (dir / "right.s8") CoverProof.right
