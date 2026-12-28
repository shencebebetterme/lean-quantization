import Quantization.Greedy

/-!
# Text-only Whisper generation

A masked logit is the finite sentinel used by our binary32 row checker.
The theorem relates an accepted row to its **original eligible scores**,
given the correspondence between the supplied mask and the bytes.
-/

namespace ASR
open Quantization

/-- A suppressed index cannot win, and ties among eligible indices are
    resolved by the original vocabulary order, including signed zero ties. -/
theorem admitted {n rows i : Nat} {logits predictions : ByteArray}
    (ok : Greedy.Rows.check logits predictions (n+1) rows = true) (hi : i < rows)
    (allowed : Fin (n+1) → Bool) (score : Fin (n+1) → Int) (sentinel : Int)
    (existsToken : ∃ j, allowed j = true)
    (above : ∀ j, allowed j = true → sentinel < score j)
    (mask : ∀ j : Fin (n+1), Head.decode32 (Head.le32 logits ((i*(n+1)+j.val)*4)) =
      if allowed j then score j else sentinel) :
    ∃ t : Fin (n+1), t.val = Head.le32 predictions (i*4) ∧ allowed t = true ∧
      ∀ j, allowed j = true → score j ≤ score t ∧ (j < t → score j < score t) := by
  let f : Fin (n+1) → Int := fun j =>
    Head.decode32 (Head.le32 logits ((i*(n+1)+j.val)*4))
  have accepted := ((Greedy.Rows.check_iff.mp ok).2 i hi).2
  let t := ArgMax.first f
  have bound (j : Fin (n+1)) (h : allowed j = true) :
      score j ≤ f t ∧ (j < t → score j < f t) := by
    have e : f j = score j := (mask j).trans (ite_eq_left h)
    rw [← e]
    exact ArgMax.first_spec f j
  have legal : allowed t = true := by
    obtain ⟨j, hj⟩ := existsToken
    have high := Int.lt_of_lt_of_le (above j hj) (bound j hj).1
    by_cases h : allowed t = true
    · exact h
    have e : f t = sentinel := (mask t).trans (ite_eq_right h)
    omega
  refine ⟨t, accepted, legal, ?_⟩
  have e : f t = score t := (mask t).trans (ite_eq_left legal)
  intro j hj
  rw [← e]
  exact bound j hj

#print axioms admitted
end ASR
