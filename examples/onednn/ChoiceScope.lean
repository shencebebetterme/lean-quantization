import Quantization.ArgMax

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
