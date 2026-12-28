import Quantization.RvvPipeline

/-!
The masked decrement in the RV64V repair writes a destination that the
next, unmasked, instruction reads. Model the architectural choice for a
body element whose mask bit is zero. Tail elements are not part of the
result and do not appear here. See V 1.0, vector tail and mask policy.
-/

namespace Quantization.RvvPipeline

inductive Policy where
  | mu  -- mask-undisturbed
  | ma  -- mask-agnostic
  deriving DecidableEq, Repr

/-- Behavior permitted by a masked `vadd.vi vd, vd, -1, v0.t` on a body
element of `vd`. The all-ones bit pattern is signed -1 at SEW 64. -/
def MaskedWrite (policy : Policy) (prod : BitVec 64) (s : Nat) (after : BitVec 64) : Prop :=
  let old := shifted .rnu prod s
  if maskedLow prod (s + 1) = 2 ^ (s - 1) then
    after = old + BitVec.ofInt 64 (-1)
  else
    after = old ∨ (policy = .ma ∧ after = BitVec.ofInt 64 (-1))

/-- The full body-lane observation, including the subsequent unmasked add
and narrowing. The second component records a fresh saturation event. -/
def Possible (policy : Policy) (p : Params) (x : BitVec 8) (out : BitVec 8 × Bool) : Prop :=
  ∃ y, MaskedWrite policy (product x (BitVec.ofInt 8 p.iz) p.m) p.s y ∧
    out = pack (y + BitVec.ofInt 64 p.oz)

theorem write_mu_iff (prod : BitVec 64) (s : Nat) (after : BitVec 64) :
    MaskedWrite .mu prod s after ↔ after = shifted .repaired prod s := by
  simp [MaskedWrite, shifted]
  split <;> simp_all

theorem possible_mu_iff (p : Params) (x : BitVec 8) (out : BitVec 8 × Bool) :
    Possible .mu p x out ↔ out = lane p .repaired x := by
  simp only [Possible, write_mu_iff, lane, exists_eq_left]

private theorem centered_zero (p : Params) :
    product (BitVec.ofInt 8 p.iz) (BitVec.ofInt 8 p.iz) p.m = BitVec.ofInt 64 0 := by
  rw [product_eq, Int.sub_self, Int.zero_mul]

private theorem endpoint_ne {z : Int} (hz : Int8Value z) :
    observe (z - 1) ≠ observe z := by
  by_cases he : z = -128
  · subst z
    decide +kernel
  have hl : -128 ≤ z - 1 := by unfold Int8Value at hz; omega
  have hu : z - 1 ≤ 127 := by unfold Int8Value at hz; omega
  intro eq
  have h := congrArg (fun r => BitVec.toInt r.1) eq
  simp only [observe, clip_eq_self hl hu, clip_eq_self hz.1 hz.2,
    BitVec.toInt_ofInt_eq_self (w := 8) (by decide) hl (by omega),
    BitVec.toInt_ofInt_eq_self (w := 8) (by decide) hz.1 (by have := hz.2; omega)] at h
  omega

/-- A witness for *every* legal profile. At x = input zero point the scaled
value is zero and the decrement is disabled. An agnostic write of all ones
moves the output down one code. At output zero point -128 only the flag
changes, because both results clip to the same endpoint. -/
theorem ma_witness {p : Params} (hp : p.Legal) :
    Possible .ma p (BitVec.ofInt 8 p.iz) (observe (p.oz - 1)) ∧
    observe (p.oz - 1) ≠ lane p .rne (BitVec.ofInt 8 p.iz) := by
  have hs := hp.shift
  obtain ⟨hl, hu⟩ := hp.2.2.1
  constructor
  · refine ⟨BitVec.ofInt 64 (-1), ?_, ?_⟩
    · rw [centered_zero]
      have h : maskedLow (BitVec.ofInt 64 0) (p.s + 1) ≠ 2 ^ (p.s - 1) := by
        rw [maskedLow_eq 0 (by omega), Int.zero_emod]
        have := pow2_pos (p.s - 1)
        omega
      simp only [MaskedWrite, ite_eq_right h]
      exact Or.inr (by simp)
    · rw [← BitVec.ofInt_add, pack_eq]
      have he : (-1 : Int) + p.oz = p.oz - 1 := by omega
      rw [he]
      unfold narrow observe
      rw [BitVec.toInt_ofInt_eq_self (by decide) (by omega) (by omega)]
      rfl
  · have hi := hp.2.1
    have hx : (BitVec.ofInt 8 p.iz).toInt = p.iz :=
      BitVec.toInt_ofInt_eq_self (by decide) hi.1 (by have := hi.2; omega)
    have hz : target .rne 0 p.s = 0 := by
      have := pow2_pos p.s
      unfold target nearestEven
      simp only [Int.zero_ediv, Int.zero_emod]
      split <;> omega
    rw [lane_eq hp, Params.product, hx, Int.sub_self, Int.zero_mul, hz, Int.zero_add]
    exact endpoint_ne hp.2.2.1

/-- Exact policy criterion for this sequence when both bytes and saturation
are observable, quantifying over all permitted inactive body writes. -/
theorem policy_safe_iff {p : Params} (hp : p.Legal) (policy : Policy) :
    (∀ x out, Possible policy p x out → out = lane p .rne x) ↔ policy = .mu := by
  cases policy with
  | mu =>
    refine ⟨fun _ => rfl, fun _ x out h => ?_⟩
    rw [(possible_mu_iff p x out).mp h, lane_eq hp, lane_eq hp]
    rfl
  | ma =>
    have h := ma_witness hp
    exact ⟨fun safe => (h.2 (safe _ _ h.1)).elim, fun e => by cases e⟩

end Quantization.RvvPipeline
