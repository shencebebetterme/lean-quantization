import Quantization.Lite

/-!
A lowering for TOSA PRO-INT without EXT-DOUBLEROUND. Channels with a
nonzero negative range need a sign adjustment between the two rescales.
The sign adjustment is omitted at a lower clamp such as unsigned ReLU.
-/

namespace Quantization.Lite

/-- Arithmetic shift by 31 without rounding, then ADD. -/
def signedInput (h : Int) : Int := h + (h >>> 31)

theorem signedInput_eq {x m : Int} (h : Valid32 x m 31) :
    signedInput (applyScale32 x m 31) =
      highMul x m - if highMul x m < 0 then 1 else 0 := by
  have hb := result_bounds h
  rw [signedInput, shift_as_ediv, first_eq]
  rw [first_eq] at hb
  split <;> omega

/-- At the most negative input the high multiply is still strictly
    above -2^30, so the extra minus one does not violate the next bound. -/
theorem signedInput_valid {x m : Int} {r : Nat} (h : Valid32 x m 31)
    (hr : 0 < r) (hu : r ≤ 31) :
    Valid32 (signedInput (applyScale32 x m 31)) 1073741824 (30 + r) := by
  have hs := second_valid h hr hu
  have hpow := second_min hr
  rw [signedInput_eq h, highMul_eq]
  rw [first_eq, highMul_eq] at hs
  unfold Valid32 at *
  have hx := Int.mul_le_mul_of_nonneg_right (by omega : -1073741824 ≤ x) h.2.2.1
  split <;> omega

/-- Two rescales plus a shift and an add implement both tie rules,
    without an assumption on saturation or the output zero point. -/
theorem signed_eq {x m : Int} {r : Nat} (h : Valid32 x m 31)
    (hr : 0 < r) (hu : r ≤ 31) :
    applyScale32 (signedInput (applyScale32 x m 31)) 1073741824 (30 + r)
      = requantize x m r := by
  rw [signedInput_eq h, second_eq _ hr, requantize, divide_eq _ hr hu]
  apply congrArg (· / ((2 : Int) ^ r))
  omega

/-- When the last shift is zero, only the high multiplication remains.
    Some residual-ADD inputs take this path. -/
theorem no_shift (x m : Int) : applyScale32 x m 31 = requantize x m 0 := by
  rw [first_eq, requantize, divide, maskedLow_eq _ (by decide), shift_as_ediv, shift_as_ediv]
  dsimp
  split <;> omega

/-- Scalar specialization of the graph selector. It assumes the channel
    group has the same output zero point and clamp. For per-axis groups
    the zero-shift shortcut is taken only on uniform zero shifts. -/
def portable (x m z lo hi : Int) (r : Nat) : Int :=
  let h := applyScale32 x m 31
  let a := if z ≤ lo then h else signedInput h
  let q := if r = 0 then h else applyScale32 a 1073741824 (30 + r)
  clip lo hi (q + z)

theorem portable_eq {x m : Int} (z lo hi : Int) {r : Nat} (h : Valid32 x m 31)
    (hu : r ≤ 31) :
    portable x m z lo hi r = clip lo hi (requantize x m r + z) := by
  unfold portable
  dsimp only
  by_cases hr : r = 0
  · subst r
    rw [ite_eq_left rfl, no_shift]
  rw [ite_eq_right hr]
  split
  · exact split_eq _ _ _ (by assumption) (by omega) hu
  · rw [signed_eq h (by omega) hu]

/-- The first-stage bound implies validity for a direct TOSA operation
    at the original scale, including shift 31. -/
theorem direct_valid {x m : Int} {r : Nat} (h : Valid32 x m 31) (hu : r ≤ 31) :
    Valid32 x m (31 + r) := by
  by_cases hr : r = 0
  · subst r; exact h
  have hb := Int.pow_lt_pow_of_lt (b := 30) (c := 31 + r - 1)
    (by decide : (1 : Int) < 2) (by omega)
  unfold Valid32 at *
  omega

/-- A nonnegative Q31 multiplier followed by a right shift. The last
    shift may be zero for a scalar residual input. -/
structure Scale where
  m : Int
  r : Nat
  deriving Repr

def Scale.Valid (q : Scale) : Prop := 0 ≤ q.m ∧ q.m < 2147483648 ∧ q.r ≤ 31

instance (q : Scale) : Decidable q.Valid := by unfold Scale.Valid; infer_instance

inductive Target
  | extension
  | core
  deriving Repr

def Scale.eval (q : Scale) (v z lo hi : Int) : Int :=
  clip lo hi (requantize v q.m q.r + z)

def Scale.lower (q : Scale) (target : Target) (v z lo hi : Int) : Int :=
  match target with
  | .extension =>
    let t := if q.r = 0 then applyScale32 v q.m 31 else doubleRound v q.m q.r
    clip lo hi (t + z)
  | .core => portable v q.m z lo hi q.r

def InRange (v : Int) : Prop := -1073741824 ≤ v ∧ v < 1073741824

instance (v : Int) : Decidable (InRange v) := by unfold InRange; infer_instance

/-- All helper preconditions for both target graphs, covering either
    choice of the signed intermediate on the core profile. -/
structure Legal (v : Int) (q : Scale) : Prop where
  first : Valid32 v q.m 31
  direct : Valid32 v q.m (31 + q.r)
  second : 0 < q.r → Valid32 (applyScale32 v q.m 31) 1073741824 (30 + q.r)
  signed : 0 < q.r →
    Valid32 (signedInput (applyScale32 v q.m 31)) 1073741824 (30 + q.r)

theorem Scale.Valid.legal {v : Int} {q : Scale} (h : q.Valid) (hv : InRange v) :
    Legal v q := by
  have h₀ : Valid32 v q.m 31 := by unfold Valid32; unfold InRange at hv; unfold Scale.Valid at h; omega
  exact ⟨h₀, direct_valid h₀ h.2.2, fun hr => second_valid h₀ hr h.2.2,
    fun hr => signedInput_valid h₀ hr h.2.2⟩

theorem Legal.correct {v : Int} {q : Scale} (h : Legal v q) (t : Target) (z lo hi : Int) :
    q.lower t v z lo hi = q.eval v z lo hi := by
  have hu : q.r ≤ 31 := by have := h.direct; unfold Valid32 at this; omega
  cases t with
  | core => exact portable_eq _ _ _ h.first hu
  | extension =>
    unfold Scale.lower Scale.eval
    dsimp only
    split
    · rename_i hz
      rw [hz, no_shift]
    · rw [double_eq h.first.2.2.1 (by omega) hu]

end Quantization.Lite
