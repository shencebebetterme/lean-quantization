import Quantization.AssignmentMatching

/-!
An odd cut can prove a stronger bound than any vertex potentials alone.
The first three rows and the last three rows each form a zero-cost triangle.
Every cross edge has its own column with two weights equal to 100.
-/

open Quantization.Assignment.Matching
open Quantization.Assignment (pairCost)

namespace OddCut

def weights : ByteArray := ⟨#[
  100,100,100,   0,  0,  0,   0,  0,  0,
    0,  0,  0, 100,100,100,   0,  0,  0,
    0,  0,  0,   0,  0,  0, 100,100,100,
  100,  0,  0, 100,  0,  0, 100,  0,  0,
    0,100,  0,   0,100,  0,   0,100,  0,
    0,  0,100,   0,  0,100,   0,  0,100]⟩

def cert : Certificate :=
  ⟨[(0,1), (2,3), (4,5)], 1, #[0, 0, 0, 0, 0, 0],
   [⟨1, #[true, true, true, false, false, false]⟩]⟩

theorem accepted : accept weights 6 9 cert = true := by decide +kernel

theorem minimum (p : Pairs) (hp : Perfect 6 p) :
    1 ≤ total (pairCost weights 9) p := by
  have value : total (pairCost weights 9) cert.pairs = 1 := by decide +kernel
  rw [← value]
  exact (accept_optimal accepted).2 p hp

/-- With only vertex potentials, summing the three inequalities inside
each triangle gives twice the dual objective, which must be nonpositive. -/
theorem vertex_only {d : Nat} {y : Nat → Int} (h : Feasible 6 d (pairCost weights 9) y []) :
    dual 6 y [] ≤ 0 := by
  have free (i j : Nat) (hi : i < 6) (hj : j < 6) (hn : i ≠ j)
      (hz : pairCost weights 9 i j = 0) : y i + y j ≤ 0 := by
    simpa [bound, hz] using h.2 i hi j hj hn
  have h01 := free 0 1 (by decide) (by decide) (by decide) (by decide +kernel)
  have h02 := free 0 2 (by decide) (by decide) (by decide) (by decide +kernel)
  have h12 := free 1 2 (by decide) (by decide) (by decide) (by decide +kernel)
  have h34 := free 3 4 (by decide) (by decide) (by decide) (by decide +kernel)
  have h35 := free 3 5 (by decide) (by decide) (by decide) (by decide +kernel)
  have h45 := free 4 5 (by decide) (by decide) (by decide) (by decide +kernel)
  change y 0 + (y 1 + (y 2 + (y 3 + (y 4 + (y 5 + 0))))) + 0 ≤ 0
  omega

end OddCut

#print axioms OddCut.minimum
#print axioms OddCut.vertex_only
#print axioms accept_sparse_minimum
