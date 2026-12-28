import Quantization.Pair.Scalar

/-!
# Exact defects for arbitrary columns

The extrema over a free U8 row are constructive, even when different pairs
saturate in opposite directions. A column with a zero error on a particular
row need not be universally safe. These statements are independent of the
activation zero point and the integer bias.
-/

namespace Quantization.Pair
open Linear

abbrev Weights := Int × Int

structure Block where
  x : Int
  y : Int
  b : Int
  c : Int
  deriving Repr, DecidableEq

def Block.weights (t : Block) : Weights := (t.b, t.c)
def Block.lanes (t : Block) : List Lane := [(t.x,t.b), (t.y,t.c)]
def Block.valid (t : Block) : Prop := U8 t.x ∧ U8 t.y ∧ S8 t.b ∧ S8 t.c
def Valid (ts : List Block) : Prop := ∀ t ∈ ts, t.valid
def Signed (ws : List Weights) : Prop := ∀ w ∈ ws, S8 w.1 ∧ S8 w.2

def params (z bias : Int) : Params := ⟨.u8, .s8, z, 0, bias⟩

def ideal (z bias : Int) (ts : List Block) : Int :=
  reference (params z bias) (ts.flatMap Block.lanes)

def rawPair (t : Block) := madd t.x t.y t.b t.c
def unbounded (t : Block) := t.x*t.b + t.y*t.c

def corrected (z bias : Int) (f : Block → Int) (ts : List Block) : Int :=
  (ts.map f).sum + (bias - z * col (ts.flatMap Block.lanes))

def errorAt (t : Block) := defect t.x t.y t.b t.c
def peak (w : Weights) := defect 255 255 w.1 w.2
def lower (ws : List Weights) := (ws.map fun w => min 0 (peak w)).sum
def upper (ws : List Weights) := (ws.map fun w => max 0 (peak w)).sum

theorem unbounded_sum (ts : List Block) :
    (ts.map unbounded).sum = raw (ts.flatMap Block.lanes) := by
  induction ts with
  | nil => rfl
  | cons t ts ih =>
    simp only [List.map_cons, List.sum_cons, unbounded, raw, List.flatMap_cons, Block.lanes,
      List.cons_append, List.nil_append] at ih ⊢
    omega

theorem corrected_unbounded (z bias : Int) (ts : List Block) :
    corrected z bias unbounded ts = ideal z bias ts := by
  rw [corrected, unbounded_sum, ideal, ← folded_eq]
  simp [folded, adjusted, params, foldedBias, centeredCol]

theorem error_sum (z bias : Int) (ts : List Block) :
    corrected z bias rawPair ts - ideal z bias ts = (ts.map errorAt).sum := by
  rw [← corrected_unbounded, corrected, corrected, Int.add_sub_add_right]
  induction ts with
  | nil => rfl
  | cons t ts ih =>
    simp only [List.map_cons, List.sum_cons]
    change rawPair t + _ - (unbounded t + _) = rawPair t - unbounded t + _
    omega

theorem error_bounds (z bias : Int) {ts : List Block} (h : Valid ts) :
    lower (ts.map Block.weights) ≤ corrected z bias rawPair ts - ideal z bias ts ∧
    corrected z bias rawPair ts - ideal z bias ts ≤ upper (ts.map Block.weights) := by
  rw [error_sum]
  induction ts with
  | nil => simp [lower, upper]
  | cons t ts ih =>
    have ⟨hx, hy, hb, hc⟩ := h t (by simp)
    have head := defect_bounds hx hy hb hc
    have tail := ih fun u hu => h u (by simp [hu])
    simp only [lower, upper, List.map_cons, List.sum_cons, peak, Block.weights, errorAt] at tail ⊢
    omega

/-- Choose either all ones (0xff) or all zeros for both lanes of each pair. -/
def extreme (highSide : Bool) (w : Weights) : Block :=
  let x := if (if highSide then 0 < peak w else peak w < 0) then 255 else 0
  ⟨x, x, w.1, w.2⟩

theorem attain (z bias : Int) (highSide : Bool) {ws : List Weights} (h : Signed ws) :
    ∃ ts, Valid ts ∧ ts.map Block.weights = ws ∧
      corrected z bias rawPair ts - ideal z bias ts =
        (if highSide then upper ws else lower ws) := by
  refine ⟨ws.map (extreme highSide), ?_, ?_, ?_⟩
  · intro t ht
    obtain ⟨w, hw, rfl⟩ := List.mem_map.mp ht
    obtain ⟨hb, hc⟩ := h w hw
    simp only [Block.valid, extreme]
    split <;> split <;> exact ⟨by decide, by decide, hb, hc⟩
  · simp [List.map_map, Function.comp_def, Block.weights, extreme]
  · rw [error_sum, List.map_map]
    have first (w : Weights) :
        errorAt (extreme highSide w) = if highSide then max 0 (peak w) else min 0 (peak w) := by
      have zero : defect 0 0 w.1 w.2 = 0 := by simp [defect, madd, saturate]; decide
      cases highSide <;> simp only [extreme, errorAt, Bool.false_eq_true, ↓reduceIte] <;>
        split <;> unfold peak at * <;> omega
    cases highSide <;> simp [Function.comp_def, first, lower, upper]

theorem signs (ws : List Weights) : lower ws ≤ 0 ∧ 0 ≤ upper ws := by
  induction ws with
  | nil => simp [lower, upper]
  | cons w ws ih =>
    simp only [lower, upper, List.map_cons, List.sum_cons] at *
    omega

theorem no_error_iff (ws : List Weights) :
    lower ws = 0 ∧ upper ws = 0 ↔ ∀ w ∈ ws, Safe w.1 w.2 := by
  induction ws with
  | nil => simp [lower, upper]
  | cons w ws ih =>
    rw [List.forall_mem_cons, ← ih]
    have h := signs ws
    have head : peak w = 0 ↔ Safe w.1 w.2 := by
      unfold peak defect
      rw [Int.sub_eq_zero, endpoint]
    rw [← head]
    simp only [lower, upper, List.map_cons, List.sum_cons] at h ⊢
    omega

/-- The zero-point term cancels, so the exact legality condition for a full
    column is the conjunction of the pair tests, even with mixed error signs. -/
theorem column_iff (z bias : Int) {ws : List Weights} (h : Signed ws) :
    (∀ ts, Valid ts → ts.map Block.weights = ws →
      corrected z bias rawPair ts = ideal z bias ts) ↔ ∀ w ∈ ws, Safe w.1 w.2 := by
  rw [← no_error_iff]
  constructor
  · intro exactOn
    obtain ⟨l, vl, wl, el⟩ := attain z bias false h
    obtain ⟨u, vu, wu, eu⟩ := attain z bias true h
    simpa [exactOn l vl wl, exactOn u vu wu, eq_comm] using And.intro el eu
  · intro hz ts ht hw
    have hb := error_bounds z bias ht
    rw [hw] at hb
    omega

end Quantization.Pair
