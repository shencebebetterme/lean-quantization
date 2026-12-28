import Quantization.ArgMax
import Quantization.Pair.Column

/-!
# First-index argmax before and after restricting the vocabulary

An answer list need not follow the order of the corresponding vocabulary
IDs. Both selectors favor the first index in their own order. When the
vocabulary winner is a legal answer, a different forced answer therefore
certifies a tie with reversed order. This applies to integer scores obtained
by decoding finite binary32 logits in units of 2⁻¹⁴⁹.
-/

namespace OneDNN.ChoiceScope
open Quantization.ArgMax

variable {v n : Nat}
variable (f g : Fin (v+1) → Int) (c : Fin (n+1) → Fin (v+1))

/-- The chosen answer index, in answer order. -/
def forced := first fun j => f (c j)

theorem tie {i : Fin (n+1)} (legal : first f = c i)
    (disagree : c (forced f c) ≠ first f) :
    forced f c < i ∧ c i < c (forced f c) ∧ f (c (forced f c)) = f (c i) := by
  have a := first_spec f (c (forced f c))
  rw [legal] at a disagree
  have b := first_spec (fun j => f (c j)) i
  change f (c i) ≤ f (c (forced f c)) ∧ (i < forced f c → f (c i) < f (c (forced f c))) at b
  have ne : forced f c ≠ i := fun h => disagree (congrArg c h)
  omega

/-- An earlier tying answer can have a larger token ID. -/
theorem disagree_iff (distinct : Function.Injective c) {i : Fin (n+1)}
    (legal : first f = c i) :
    c (forced f c) ≠ first f ↔ ∃ j < i, f (c j) = f (c i) := by
  constructor
  · intro disagree
    obtain ⟨h, _, eq⟩ := tie f c legal disagree
    exact ⟨_, h, eq⟩
  · rintro ⟨j, earlier, same⟩ h
    have eq := distinct (h.trans legal)
    have spec := first_spec (fun k => f (c k)) j
    change _ ∧ (j < forced f c → f (c j) < f (c (forced f c))) at spec
    rw [eq] at spec
    exact (Int.ne_of_lt (spec.2 earlier)) same

/-- The exact obstruction includes a vocabulary winner outside the answer list. -/
theorem classify (distinct : Function.Injective c) :
    c (forced f c) ≠ first f ↔
      (∀ i, first f ≠ c i) ∨
      ∃ i, first f = c i ∧ ∃ j < i, f (c j) = f (c i) := by
  constructor
  · intro disagree
    by_cases h : ∃ i, first f = c i
    · obtain ⟨i, legal⟩ := h
      exact .inr ⟨i, legal, (disagree_iff f c distinct legal).mp disagree⟩
    exact .inl fun i legal => h ⟨i, legal⟩
  · rintro (outside|⟨_, legal, earlier⟩)
    · exact Ne.symm (outside _)
    exact (disagree_iff f c distinct legal).mpr earlier

/-- Without either obstruction on either path, the two change sets coincide. -/
theorem changes (distinct : Function.Injective c)
    (before : ∃ i, first f = c i ∧ ∀ j < i, f (c j) < f (c i))
    (after : ∃ i, first g = c i ∧ ∀ j < i, g (c j) < g (c i)) :
    forced f c ≠ forced g c ↔ first f ≠ first g := by
  have agree (x : Fin (v+1) → Int)
      (best : ∃ i, first x = c i ∧ ∀ j < i, x (c j) < x (c i)) :
      first x = c (forced x c) := by
    obtain ⟨i, legal, strict⟩ := best
    apply Eq.symm
    apply Classical.byContradiction
    intro disagree
    obtain ⟨j, earlier, eq⟩ := (disagree_iff x c distinct legal).mp disagree
    exact (Int.ne_of_lt (strict j earlier)) eq
  rw [agree f before, agree g after]
  exact ⟨fun h eq => h (distinct eq), fun h eq => h (congrArg c eq)⟩

end OneDNN.ChoiceScope

/-!
## Testing a single projection cell

Fix every other input to the downstream graph. Its result is an arbitrary
deterministic function of this projection's output. The same argument applies
in either direction of the experiment, with either branch as the baseline.
-/
namespace OneDNN.Intervention
open Quantization.Pair

variable {ι α : Type} [DecidableEq ι]
variable (base other : ι → Int) (observe : (ι → Int) → α)

def toggle (i j : ι) := if j = i then other j else base j

theorem toggle_eq (i : ι) : toggle base other i = base ↔ base i = other i := by
  constructor
  · intro same
    simpa [toggle] using (congrFun same i).symm
  · intro eq
    funext j
    by_cases h : j = i <;> simp [toggle, h, eq]

/-- Omitting every cell where the branches agree preserves the complete ordered
list of indices whose individual switch changes the downstream result. -/
theorem prune [DecidableEq α] (cells : List ι) :
    let changes := fun i => decide (observe (toggle base other i) ≠ observe base)
    (cells.filter fun i => decide (base i ≠ other i)).filter changes = cells.filter changes := by
  dsimp only
  rw [List.filter_filter]
  apply List.filter_congr
  intro i _
  by_cases eq : base i = other i
  · simp [eq, (toggle_eq base other i).mpr eq]
  · simp [eq]

/-- A changed downstream decision implies a real word overflow on these inputs.
Several overflows in a single dot may still cancel. -/
theorem requires_clip (i : ι) (z bias : Int) (ts : List Block)
    (branch :
      (base i = ideal z bias ts ∧ other i = corrected z bias rawPair ts) ∨
      (other i = ideal z bias ts ∧ base i = corrected z bias rawPair ts))
    (changed : observe (toggle base other i) ≠ observe base) :
    ∃ t ∈ ts, unbounded t < -32768 ∨ 32767 < unbounded t := by
  apply Classical.byContradiction
  intro none
  have same : ts.map rawPair = ts.map unbounded := by
    apply List.map_congr_left
    intro t ht
    apply (saturate_eq_iff (unbounded t)).mpr
    exact ⟨Int.le_of_not_gt (fun h => none ⟨t, ht, .inl h⟩),
           Int.le_of_not_gt (fun h => none ⟨t, ht, .inr h⟩)⟩
  have equal : corrected z bias rawPair ts = ideal z bias ts := by
    rw [← corrected_unbounded, corrected, corrected, same]
  apply changed
  apply congrArg observe
  rw [toggle_eq]
  rcases branch with h|h <;> omega

end OneDNN.Intervention

/-!
## Repeated centered-zero rows

The Qwen2.5 down projection has one exceptional pair in one column. For
any number of otherwise safe pairs the error on a zero row is determined
by the activation zero point alone. Equal errors at two positions need
not have equal effects after the projection.
-/
namespace OneDNN.Intervention
open Quantization.Pair Quantization.Linear

def zeroBlocks (z : Int) (ws : List Weights) : List Block :=
  ws.map fun w => ⟨z, z, w.1, w.2⟩

theorem centered_zero (z : Int) (ws : List Weights) :
    ideal z 0 (zeroBlocks z ws) = 0 := by
  induction ws with
  | nil => rfl
  | cons w ws ih =>
    simpa [ideal, reference, dot, params, zeroBlocks, Block.lanes] using ih

private theorem stable (z : Int) (hz : U8 z) (ws : List Weights)
    (safe : ∀ w ∈ ws, S8 w.1 ∧ S8 w.2 ∧ Safe w.1 w.2) :
    ((zeroBlocks z ws).map errorAt).sum = 0 := by
  induction ws with
  | nil => rfl
  | cons w ws ih =>
    obtain ⟨hb, hc, h⟩ := safe w (by simp)
    specialize ih (fun v hv => safe v (by simp [hv]))
    simpa [zeroBlocks, errorAt, defect, safe_madd hz hz hb hc h] using ih

theorem exceptional (z : Int) (hz : U8 z) (before after : List Weights)
    (safe : ∀ w ∈ before ++ after, S8 w.1 ∧ S8 w.2 ∧ Safe w.1 w.2) :
    let ts := zeroBlocks z (before ++ (-7, -127) :: after)
    ideal z 0 ts = 0 ∧
    corrected z 0 rawPair ts = max 0 (134*z - 32768) ∧
    (corrected z 0 rawPair ts ≠ 0 ↔ 245 ≤ z) := by
  have l := stable z hz before fun w hw => safe w (by simp [hw])
  have r := stable z hz after fun w hw => safe w (by simp [hw])
  have eq := error_sum z 0 (zeroBlocks z (before ++ (-7, -127) :: after))
  rw [centered_zero, Int.sub_zero] at eq
  simp only [zeroBlocks, List.map_append, List.map_cons, List.sum_append,
    List.sum_cons] at l r eq
  rw [l, r, Int.zero_add, Int.add_zero] at eq
  refine ⟨centered_zero _ _, ?_⟩
  simp only [zeroBlocks, List.map_append, List.map_cons, eq, errorAt, defect, madd, saturate]
  unfold U8 at hz
  omega

variable {ι α : Type} [DecidableEq ι]

/-- If two equal-valued corrections have different downstream answers,
exchanging those positions is not a symmetry of this continuation. -/
theorem position_sensitive (base other : ι → Int) (observe : (ι → Int) → α)
    (i j : ι) (same : base i = base j) (same' : other i = other j)
    (diff : observe (toggle base other i) ≠ observe (toggle base other j)) :
    ¬ ∀ f : ι → Int, observe f = observe
      (fun k => if k = i then f j else if k = j then f i else f k) := by
  intro invariant
  apply diff
  refine (invariant _).trans (congrArg observe ?_)
  funext k
  by_cases e : i = j
  · subst j
    by_cases h : k = i <;> simp [toggle, h]
  by_cases h : k = i
  · subst k
    simp [toggle, e, Ne.symm e, same]
  by_cases t : k = j
  · subst k
    simp [toggle, h, same']
  simp [toggle, h, t]

end OneDNN.Intervention
