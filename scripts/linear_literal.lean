import Quantization.Linear.Pack
import Lean

/-!
Read a local little-endian buffer into a balanced tree of numerals.
The kernel then checks arithmetic on this literal. As with ONNX parsing,
file I/O and the conversion to a numeral must be checked separately.
-/

namespace LinearPacked
open Lean Elab Term Quantization.Linear

-- Short literals keep lean4export's decimal conversion scalable.
-- The tree above them uses the same split as the logical reader.
private def readExpr (data : ByteArray) (base size : Nat) : Expr :=
  if small : size ≤ 512 then mkRawNatLit (Radix.readLE data base size)
  else
    let left := size / 2
    mkApp2 (mkConst ``Nat.add) (readExpr data base left)
      (mkApp2 (mkConst ``Nat.shiftLeft) (readExpr data (base+left) (size-left))
        (mkRawNatLit (8*left)))
termination_by size
decreasing_by all_goals omega

elab "packedBytes% " path:str count:num : term => do
  let source : System.FilePath := ← getFileName
  let data ← IO.FS.readBinFile (source.parent.getD "." / path.getString)
  unless data.size == count.getNat do throwError "unexpected size of {path}"
  pure <| readExpr data 0 data.size

set_option maxHeartbeats 10000000
