import Quantization.Pair.Scalar
import Quantization.Pair.Head

/-!
# A delayed ASR decision and a minimum number of perturbed reads

This file treats the integer pairs, cache words and scores as observations.
It does not infer floating-point projection semantics from an integer sum.
-/

namespace ASR.Cell
open Quantization

/-- The 384 unsigned-by-signed products are grouped into 192 adjacent
    pair sums *before* zero-point compensation or saturation. -/
structure Dot where
  pairs : List Int
  zero : Int
  columnSum : Int
  ideal : Int
  measured : Int

def Saturated (d : Dot) (p : Nat) (before after : Int) : Prop :=
  d.pairs.length = 192 ∧ 0 ≤ d.zero ∧ d.zero ≤ 255 ∧
  d.pairs[p]? = some before ∧ Pair.saturate before = after ∧
  d.pairs.countP (fun a => decide (Pair.saturate a ≠ a)) = 1 ∧
  d.pairs.sum - d.zero * d.columnSum = d.ideal ∧
  (d.pairs.map Pair.saturate).sum - d.zero * d.columnSum = d.measured ∧
  d.ideal - d.measured = before - after ∧ d.ideal ≠ d.measured

def update (cache : Nat → Nat) (i value j : Nat) := if j = i then value else cache j

def Single (position old new : Nat) : Prop :=
  position < 4*6*1500*64 ∧ Head.finite32 old ∧ Head.finite32 new ∧
    ∀ cache, cache position = old → ∀ j, update cache position new j ≠ cache j ↔ j = position

theorem single (position old new : Nat)
    (h : position < 4*6*1500*64 ∧ Head.finite32 old ∧ Head.finite32 new ∧ old ≠ new) :
    Single position old new := by
  refine ⟨h.1, h.2.1, h.2.2.1, ?_⟩
  intro cache hcache j
  by_cases eq : j = position
  · subst j
    simp [update, hcache, Ne.symm h.2.2.2]
  · simp [update, eq]

/-- The winning token overtakes a different winner. Values are the stored
    finite binary32 words interpreted exactly in units of 2⁻¹⁴⁹. -/
def Overtake (aa ab ba bb : Nat) : Prop :=
  Head.finite32 aa ∧ Head.finite32 ab ∧ Head.finite32 ba ∧ Head.finite32 bb ∧
    Head.decode32 aa > Head.decode32 ab ∧ Head.decode32 ba < Head.decode32 bb

def Legal (n : Nat) (reads : List Nat) : Prop :=
  ∀ t ∈ reads, 1 ≤ t ∧ t ≤ n

/-- Quantify over any response function agreeing on the observed empty
    schedule, the singletons, and the selected pair. There is no monotonicity
    assumption about schedules and no claim that the pair is unique. -/
def MinimumTwo (base : Nat) (singles : List Nat) (i j pair : Nat) : Prop :=
  i < j ∧ Legal singles.length [i, j] ∧ pair > base ∧
  ∀ output : List Nat → Nat,
    output [] = base →
    (∀ t, 1 ≤ t → t ≤ singles.length → output [t] = singles[t-1]?.getD base) →
    output [i, j] = pair →
    output [i, j] > base ∧ ∀ reads, Legal singles.length reads →
      output reads > base → 2 ≤ reads.length

theorem minimal (base : Nat) (singles : List Nat) (i j pair : Nat)
    (h : 1 ≤ i ∧ i < j ∧ j ≤ singles.length ∧ pair > base ∧
         singles.all (fun k => decide (k ≤ base)) = true) :
    MinimumTwo base singles i j pair := by
  obtain ⟨hi, hij, hj, hp, hs⟩ := h
  refine ⟨hij, ?_, hp, ?_⟩
  · intro t ht
    simp at ht
    rcases ht with rfl | rfl <;> omega
  intro f empty singletons hit
  refine ⟨by omega, ?_⟩
  rintro (_|⟨a, _|⟨b, rest⟩⟩) legal increased
  · omega
  · have bound := legal a (by simp)
    have gap : a-1 < singles.length := by omega
    rw [singletons a bound.1 bound.2, List.getElem?_eq_getElem gap] at increased
    have limit := List.all_eq_true.mp hs _ (List.getElem_mem gap)
    have := of_decide_eq_true limit
    simp only [Option.getD_some] at increased
    omega
  · simp

#print axioms minimal
#print axioms single
end ASR.Cell
