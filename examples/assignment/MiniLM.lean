import Quantization.Assignment

/-!
An 8 × 8 slice of `onnx::MatMul_977_quantized` from all-MiniLM-L6-v2,
zero-based rows [0, 8) and columns [260, 268). The adjacent-pair cost
is 3. The minimum across the even/odd split is 1, although **each row
and each column** of the cost matrix contains a zero. With unrestricted
pairings a cost of 0 is possible on the same weights.
-/

open Quantization.Assignment

namespace MiniLM

def weights : ByteArray := ⟨(#[
   94,  42, -53,   -5,  36, -50, -55,  54,
  -74,  51,  56, -127,  44, -36, -66, -51,
  -34,  45,  51,  -64, -21,  63, -13, -26,
   20,  -6, -44,  -14, -27,  27, -37, -32,
   50,  63,  67,    9, -20, -58,  34, -12,
  -18,  -3,   5,  -31,   5, -29, -40,   9,
  -22, -31,  25, -104,  27,  43,   7,   8,
   25,  35,  31,   30,  59, 127, -30, 122] : Array Int).map (·.toInt8.toUInt8)⟩

def cert : Certificate := ⟨#[0, 2, 3, 1], #[1, 1, 0, 1], #[0, -1, -1, 0]⟩

theorem accepted : accept weights 4 8 cert = true := by decide +kernel

theorem adjacent : total 4 (corrections weights 8) id = 3 := by decide +kernel

theorem chosen : total 4 (corrections weights 8) cert.p = 1 := by decide +kernel

theorem minimum (p : Nat → Nat) (h : Permutation 4 p) :
    1 ≤ total 4 (corrections weights 8) p := by
  rw [← chosen]
  exact (accept_optimal accepted).2 p h

/-- An explicit counterexample to extending this guarantee to all pairings. -/
def unrestricted : List (Nat × Nat) := [(0, 2), (1, 7), (3, 5), (4, 6)]

theorem unrestricted_zero :
    (unrestricted.flatMap fun e => [e.1, e.2]).Perm (List.range 8) ∧
    (unrestricted.map fun e => pairCost weights 8 e.1 e.2).sum = 0 := by
  decide +kernel

end MiniLM

#print axioms MiniLM.minimum
#print axioms MiniLM.unrestricted_zero

/-- Export exactly the bytes and vectors that were checked by the kernel. -/
def main (args : List String) : IO Unit := do
  let [out] := args | throw (IO.userError "expected an output directory")
  let dir : System.FilePath := out
  IO.FS.createDirAll dir
  IO.FS.writeBinFile (dir / "weights.bin") MiniLM.weights
  let line {α : Type} [ToString α] (xs : Array α) :=
    String.intercalate " " (xs.toList.map toString)
  let s := MiniLM.cert
  IO.FS.writeFile (dir / "certificate.txt")
    s!"8 8\n{line s.permutation}\n{line s.left}\n{line s.right}\n"
