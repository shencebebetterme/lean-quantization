import Quantization.Pair.OrderClauses

/-!
Two matrices built from Helium-1-preview-2B columns. Both demand
changes at the same two original pairs. They cannot share an order.
The first also needs a donor from a pair that is safe in both sites.
-/

namespace ClauseProof

open Quantization Quantization.Order

/-- Original rows [358, 359, 824, 825, 1986, 1987]. The pairs
(activation anchor, column in the column join) are
(1583, 2386), (297, 2613), (1163, 721), (2318, 3436). -/
def first : ByteArray := ⟨(#[
  -56, 127, -56, -80,
    2,  17,  -1, -15,
    3,  15,   2,   7,
  127,  -1, 121, -50,
    0,  -8,  12,   7,
   -2,   0,   1,   0] : Array Int).map (·.toInt8.toUInt8)⟩

/-- Same rows, columns [297, 3918] at activation anchor 428. -/
def second : ByteArray := ⟨(#[
   -3, -127,
    1,  -13,
    6,  -14,
  127,   23,
    1,    6,
    3,    4] : Array Int).map (·.toInt8.toUInt8)⟩

def sites : List Cover.Site := [⟨first, 4, 0⟩, ⟨second, 2, 1⟩]
def tables : List Cover.Table :=
  [fun i => #[0, 4, 2, 1, 3, 5].getD i 0, fun i => #[0, 3, 2, 1, 4, 5].getD i 0]

def proof : List Cover.Clause :=
  [⟨[0], [0, 1], 3, false⟩, ⟨[1], [0, 1], 3, false⟩, ⟨[], [0], 3, true⟩]

theorem accepted : Cover.verify 3 sites tables proof 3 = true := by decide +kernel

theorem gap : Cover.baseBound 3 sites = 2 ∧ Cover.cost 3 tables = 5 := by decide +kernel

theorem minimum {z : Int} (hz : Pair.U8 z) {other : List Cover.Table}
    (ok : Cover.ExactCover 3 sites other z) : 5 ≤ Cover.cost 3 other := by
  rw [← gap.2]
  exact (Cover.verify_optimal accepted hz).2 other ok

end ClauseProof

#print axioms ClauseProof.minimum

def main (args : List String) : IO Unit := do
  let [out] := args | throw (IO.userError "expected an output directory")
  let dir : System.FilePath := out
  IO.FS.createDirAll dir
  IO.FS.writeBinFile (dir / "first.s8") ClauseProof.first
  IO.FS.writeBinFile (dir / "second.s8") ClauseProof.second
