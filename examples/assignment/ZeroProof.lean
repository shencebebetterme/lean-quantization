import Quantization.Pair.OrderDual

/-!
Two projections of real ONNX matrices. The first requires strictly
more moved slots than Order.permutationBound. In the second, every
row has two legal partners but no permutation eliminates all errors.
-/

namespace ZeroProof

open Quantization Quantization.Assignment Quantization.Order

/-- Qwen2.5-0.5B-Instruct, node 343, rows [0, 1, 622, 623, 686, 687],
columns [285, 459], in that order. -/
def qwen : ByteArray := ⟨(#[
    5,    9,
   -2,   -2,
   27,   -9,
  117,   52,
  -25,  -29,
   30, -125] : Array Int).map (·.toInt8.toUInt8)⟩

def candidate : ByteArray := ⟨(#[
    5,    9,
  117,   52,
   27,   -9,
  -25,  -29,
   -2,   -2,
   30, -125] : Array Int).map (·.toInt8.toUInt8)⟩

def p (i : Nat) := #[0, 3, 2, 4, 1, 5].getD i 0

def qcert : Dual.Certificate :=
  ⟨2, #[0, 0, 1, 1, 1, 1],
   [⟨1, #[false, false, true, true, true, false]⟩,
    ⟨1, #[false, false, false, false, false, true]⟩]⟩

theorem rewritten : Dual.verify qwen candidate 3 2 qcert p = true := by decide +kernel

theorem strict :
    permutationBound qwen 3 2 = 2 ∧ moved 3 p = 3 ∧ Order.accept qwen 3 2 p = false := by
  decide +kernel

theorem minimum {z : Int} (hz : Pair.U8 z) :
    Permutation 6 p ∧ Dual.Exact qwen 3 2 p z ∧
    ∀ q, Permutation 6 q → Dual.Exact qwen 3 2 q z → 3 ≤ moved 3 q := by
  obtain ⟨hp, he, lower⟩ := Dual.optimal_exact (Dual.verify_spec rewritten).1 hz
  rw [strict.2.1] at lower
  exact ⟨hp, he, lower⟩

/-- all-MiniLM-L6-v2 VNNI, node 269, rows 0 through 5,
columns [234, 153, 193, 8, 78], in that order. -/
def mini : ByteArray := ⟨(#[
    -4, -98, 38, -17,   3,
   -50,  34, 87, -40,  48,
   -60, -15, 14, 106,  72,
  -127,  15,  7, -12,  60,
     4, -45, 66,  24, -37,
     9, -33, 44,  -8,  58] : Array Int).map (·.toInt8.toUInt8)⟩

def mcert : Dual.Certificate :=
  ⟨0, #[0, 0, 0, 0, 0, 0], [⟨1, #[true, true, true, false, false, false]⟩]⟩

theorem obstruction : Dual.refute mini 3 5 mcert = true := by decide +kernel

theorem impossible (q : Nat → Nat) (hq : Permutation 6 q) {z : Int} (hz : Pair.U8 z) :
    ¬Dual.Exact mini 3 5 q z := by
  rw [Dual.exact_iff (m := 3) hq (by decide) hz]
  exact Dual.impossible obstruction hq

/-- Two disjoint triangles admit a fractional solution with weight 1/2
on each internal edge. No choice of vertex prices alone proves infeasibility. -/
theorem needs_cut (y : Array Int) (h : Dual.Feasible mini 3 5 ⟨0, y, []⟩) :
    (Dual.Certificate.mk 0 y []).value 3 ≤ 0 := by
  have free (i j : Nat) (hi : i < 6) (hj : j < 6) (hn : i ≠ j)
      (hz : pairEdge mini 5 i j = 0) :
      y.getD i 0 + y.getD j 0 ≤ 0 := by
    simpa [Dual.Certificate.price, Dual.Certificate.y, Assignment.Matching.bound, Dual.fee]
      using h.2 i hi j hj hn ((zero_iff ..).mp hz)
  have h01 := free 0 1 (by decide) (by decide) (by decide) (by decide +kernel)
  have h02 := free 0 2 (by decide) (by decide) (by decide) (by decide +kernel)
  have h12 := free 1 2 (by decide) (by decide) (by decide) (by decide +kernel)
  have h34 := free 3 4 (by decide) (by decide) (by decide) (by decide +kernel)
  have h35 := free 3 5 (by decide) (by decide) (by decide) (by decide +kernel)
  have h45 := free 4 5 (by decide) (by decide) (by decide) (by decide +kernel)
  change y.getD 0 0 + (y.getD 1 0 + (y.getD 2 0 + (y.getD 3 0 +
    (y.getD 4 0 + (y.getD 5 0 + 0))))) + 0 ≤ 0
  omega

end ZeroProof

#print axioms ZeroProof.minimum
#print axioms ZeroProof.impossible
#print axioms ZeroProof.needs_cut

def main (args : List String) : IO Unit := do
  let [out] := args | throw (IO.userError "expected an output directory")
  let dir : System.FilePath := out
  IO.FS.createDirAll dir
  IO.FS.writeBinFile (dir / "qwen.s8") ZeroProof.qwen
  IO.FS.writeBinFile (dir / "candidate.s8") ZeroProof.candidate
  IO.FS.writeBinFile (dir / "mini.s8") ZeroProof.mini
