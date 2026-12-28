import Quantization.Linear.Matrix

/-!
# Small certificates for models with many integer projections

A graph index is a label supplied by the extractor. Each entry checks the
reported accumulator bound and quantifies over all compatible activations,
weights, zero points and biases. Dynamic K is explicitly bounded.
-/

namespace Quantization.Linear

structure Entry where
  index : Nat
  shape : Shape
  bound : Nat

def Entry.valid (e : Entry) : Bool := decide (e.shape.Safe ∧ e.shape.limit = e.bound)

def Entry.Correct (e : Entry) : Prop :=
  e.shape.Safe ∧ e.shape.limit = e.bound ∧ e.shape.Verified ∧ e.shape.Family

theorem Entry.sound {e : Entry} (h : e.valid = true) : e.Correct := by
  obtain ⟨hs, hl⟩ := of_decide_eq_true h
  exact ⟨hs, hl, hs.verified, hs.family⟩

def Certified (es : List Entry) : Prop := ∀ e ∈ es, e.Correct

theorem certify {es : List Entry} (h : es.all Entry.valid = true) : Certified es :=
  fun e he => Entry.sound (List.all_eq_true.mp h e he)

end Quantization.Linear
