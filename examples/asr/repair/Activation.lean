import Quantization.Pair.Head

/-!
# What a captured activation and a positive binary32 scale determine

All comparisons are on the exact integers encoded by finite binary32
words in units of 2⁻¹⁴⁹. The strict half-step bounds deliberately exclude
ties. The kernel need not model an implementation of floating division.
-/

namespace WhisperActivation
open Quantization

theorem unique {value scale code : Int} (positive : 0 < scale)
    (inside : 2 * (code * scale) - scale < 2 * value ∧
              2 * value < 2 * (code * scale) + scale) (other : Int) (ne : other ≠ code) :
    (value - code * scale).natAbs < (value - other * scale).natAbs := by
  have hs : 0 ≤ scale := by omega
  by_cases lower : other < code
  · have h := Int.mul_le_mul_of_nonneg_right (show other + 1 ≤ code by omega) hs
    rw [Int.add_mul, Int.one_mul] at h
    omega
  · have h := Int.mul_le_mul_of_nonneg_right (show code + 1 ≤ other by omega) hs
    rw [Int.add_mul, Int.one_mul] at h
    omega

structure Sample where
  value : Nat
  scale : Nat
  zero : Nat
  code : Nat

def Sample.err (x : Sample) (q : Int) :=
  (Head.decode32 x.value - (q - x.zero) * Head.decode32 x.scale).natAbs

def Sample.inside (x : Sample) : Bool :=
  let s := Head.decode32 x.scale
  let y := Head.decode32 x.value
  let mid := 2 * (((x.code : Int) - x.zero) * s)
  decide (Head.finite32 x.value ∧ Head.finite32 x.scale ∧ 0 < s ∧
          x.zero < 256 ∧ 0 < x.code ∧ x.code < 255 ∧ mid - s < 2*y ∧ 2*y < mid + s)

def Sample.Closest (x : Sample) : Prop :=
  Head.finite32 x.value ∧ Head.finite32 x.scale ∧ 0 < Head.decode32 x.scale ∧
  x.zero < 256 ∧ 0 < x.code ∧ x.code < 255 ∧
  ∀ q : Int, q ≠ x.code → x.err x.code < x.err q

theorem Sample.closest {x : Sample} (ok : x.inside = true) : x.Closest := by
  simp [inside] at ok
  obtain ⟨a,b,c,d,e,f,g,h⟩ := ok
  refine ⟨a,b,c,d,e,f,?_⟩
  intro q ne
  exact unique c ⟨g,h⟩ (q - x.zero) (by omega)

structure Change where
  index : Nat
  host : Sample
  guest : Sample

def Change.valid (v : Change) : Bool :=
  v.host.inside && v.guest.inside &&
    decide (v.index < 1500*384 ∧ v.host.zero = v.guest.zero ∧
            (v.host.code + 1 = v.guest.code ∨ v.guest.code + 1 = v.host.code))

def Change.Crossing (v : Change) : Prop :=
  v.index < 1500*384 ∧ v.host.Closest ∧ v.guest.Closest ∧ v.host.zero = v.guest.zero ∧
  (v.host.code + 1 = v.guest.code ∨ v.guest.code + 1 = v.host.code)

theorem strict (vs : List Change) (checked : vs.all Change.valid = true) :
    ∀ v ∈ vs, v.Crossing := by
  intro v hv
  have h := List.all_eq_true.mp checked v hv
  simp only [Change.valid, Bool.and_eq_true, decide_eq_true_eq] at h
  exact ⟨h.2.1, Sample.closest h.1.1, Sample.closest h.1.2, h.2.2⟩

/-- Positive score gaps measured in units of 2⁻²⁰, on the same token prefix. -/
def Reversal (a b c d left right : Nat) : Prop :=
  Head.finite32 a ∧ Head.finite32 b ∧ Head.finite32 c ∧ Head.finite32 d ∧
  0 < left ∧ 0 < right ∧
  Head.decode32 a - Head.decode32 b = (left : Int) * 2^129 ∧
  Head.decode32 d - Head.decode32 c = (right : Int) * 2^129

#print axioms strict
end WhisperActivation
