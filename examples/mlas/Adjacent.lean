import Quantization.Pair.Column

/-!
The only unsafe pair in layer 3's down projection is in column 62.
Transposing K positions 2247 and 2248 changes the two displayed pairs.
This local calculation holds with arbitrary other pairs and compensation.
-/

namespace Quantization.Mlas.Adjacent
open Linear Pair

def before (x y u v : Int) : List Block := [⟨x,y,-7,-127⟩, ⟨u,v,3,0⟩]
def after (x y u v : Int) : List Block := [⟨x,u,-7,3⟩, ⟨y,v,-127,0⟩]

theorem difference (left right : List Block) (z bias : Int) {x y u v : Int}
    (hx : U8 x) (hy : U8 y) (hu : U8 u) (hv : U8 v) :
    corrected z bias rawPair (left ++ before x y u v ++ right) -
      corrected z bias rawPair (left ++ after x y u v ++ right) =
        defect x y (-7) (-127) := by
  have columns : col ((left ++ before x y u v ++ right).flatMap Block.lanes) =
      col ((left ++ after x y u v ++ right).flatMap Block.lanes) := by
    simp only [col, before, after, List.flatMap_append, List.flatMap_cons,
      List.flatMap_nil, Block.lanes, List.map_append, List.sum_append, List.map_cons,
      List.sum_cons, List.map_nil, List.sum_nil]
    omega
  rw [corrected, corrected, columns, Int.add_sub_add_right]
  have a : madd u v 3 0 = u*3 + v*0 :=
    safe_madd hu hv (by decide) (by decide) (by decide)
  have b : madd x u (-7) 3 = x*(-7) + u*3 :=
    safe_madd hx hu (by decide) (by decide) (by decide)
  have c : madd y v (-127) 0 = y*(-127) + v*0 :=
    safe_madd hy hv (by decide) (by decide) (by decide)
  simp only [before, after, List.map_append, List.sum_append, List.map_cons,
    List.sum_cons, List.map_nil, List.sum_nil, rawPair, defect, a, b, c]
  omega

/-- The four activations all represent zero. Only the first pair clips. -/
theorem at_zero (left right : List Block) :
    ideal 253 0 (before 253 253 253 253) = 0 ∧
    unbounded ⟨253,253,-7,-127⟩ = -33902 ∧
    rawPair ⟨253,253,-7,-127⟩ = -32768 ∧
    corrected 253 0 rawPair (left ++ before 253 253 253 253 ++ right) -
      corrected 253 0 rawPair (left ++ after 253 253 253 253 ++ right) = 1134 := by
  refine ⟨by decide +kernel, by decide +kernel, by decide +kernel, ?_⟩
  rw [difference left right 253 0 (by decide) (by decide) (by decide) (by decide)]
  decide +kernel

end Quantization.Mlas.Adjacent

open Quantization.Mlas.Adjacent Quantization.Pair in
def main : IO Unit := do
  let a := before 253 253 253 253
  let b := after 253 253 253 253
  IO.println (reprStr ([253, ideal 253 0 a, corrected 253 0 rawPair a, corrected 253 0 rawPair b] ++
    a.flatMap (fun t => [t.x, t.y]) ++ a.flatMap (fun t => [t.b, t.c]) : List Int))
