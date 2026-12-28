import Quantization.Half
import Quantization.RvvPipeline

/-!
# Two probes for exact right shifts

Suppose the ratio is 1/(2h), h > 0. Among the ties with an even lower
neighbour, the closest to the input zero point have centered inputs h
and -3h. All later ties on the same side are farther from the byte range
and move the unbounded output farther toward saturation.
-/

namespace Quantization.Probes

/-- Recognize an exact ratio of 1/(2h) from the original multiplier and shift. -/
def step? (p : Params) : Option Int :=
  let h := (2 : Int) ^ p.s / (2 * p.m)
  if 0 < h ∧ (2 : Int) ^ p.s = 2 * (h * p.m) then some h else none

theorem step_iff {p : Params} (hp : p.Legal) (h : Int) :
    step? p = some h ↔ 0 < h ∧ (2 : Int) ^ p.s = 2 * (h * p.m) := by
  constructor
  · intro e
    unfold step? at e
    dsimp only at e
    split at e
    · cases e
      assumption
    · contradiction
  · rintro ⟨hh, he⟩
    have hq : (2 : Int) ^ p.s / (2 * p.m) = h := by
      rw [he, Int.mul_comm h p.m, ← Int.mul_assoc, Int.mul_ediv_cancel_left _ (by have := hp.1; omega)]
    simp only [step?, hq, ite_eq_left (And.intro hh he)]

def lo (flag : Bool) : Int := if flag then -129 else -128
def hi (flag : Bool) : Int := if flag then 127 else 126

/-- Return a distinguishing signed input if one exists. No enumeration.
    With the flag enabled the test also observes saturation on this input. -/
def witness (p : Params) (h : Int) (flag : Bool) : Option Int :=
  if p.iz + h ≤ 127 ∧ p.oz ≤ hi flag then some (p.iz + h)
  else if -128 ≤ p.iz - 3 * h ∧ lo flag ≤ p.oz - 2 then some (p.iz - 3 * h)
  else none

def issue (p : Params) (flag : Bool) (x : Int) : Prop :=
  let d := (2 : Int) ^ p.s
  let y := p.product x / d + p.oz
  evenTie (p.product x) d ∧ lo flag ≤ y ∧ y ≤ hi flag

private theorem tie_data {p : Params} {h : Int} (hp : p.Legal) (hs : step? p = some h) :
    let d := (2 : Int) ^ p.s
    (evenTie (p.product (p.iz + h)) d ∧ p.product (p.iz + h) / d = 0) ∧
    (evenTie (p.product (p.iz - 3 * h)) d ∧ p.product (p.iz - 3 * h) / d = -2) := by
  have ⟨hh, he⟩ := (step_iff hp h).mp hs
  have hx := Int.mul_pos hh hp.1
  have hd := pow2_pos p.s
  have up : p.product (p.iz + h) = h * p.m := by
    rw [Params.product, show p.iz + h - p.iz = h by omega]
  have dn : p.product (p.iz - 3 * h) = -(3 * (h * p.m)) := by
    unfold Params.product
    rw [show p.iz - 3 * h - p.iz = -(3 * h) by omega, Int.neg_mul, Int.mul_assoc]
  have a := (Int.ediv_emod_unique (a := h * p.m) (r := h * p.m) (q := 0) hd).mpr (by omega)
  have b := (Int.ediv_emod_unique (a := -(3 * (h * p.m))) (r := h * p.m) (q := -2) hd).mpr (by omega)
  simp only [evenTie, up, dn]
  omega

variable {p : Params} {h : Int}

theorem witness_sound (hp : p.Legal) (hs : step? p = some h) {flag : Bool} {x : Int}
    (e : witness p h flag = some x) : Int8Value x ∧ issue p flag x := by
  have input := hp.2.1
  have output := hp.2.2.1
  have hh := ((step_iff hp h).mp hs).1
  have h₀ : lo flag ≤ -128 := by cases flag <;> decide
  have h₁ : 126 ≤ hi flag := by cases flag <;> decide
  have ⟨⟨te, eq⟩, ⟨tn, en⟩⟩ := tie_data hp hs
  unfold Int8Value at *
  unfold witness at e
  split at e
  · cases e
    exact ⟨by omega, te, by omega, by omega⟩
  · split at e
    · cases e
      exact ⟨by omega, tn, by omega, by omega⟩
    · contradiction

/-- No other input can witness a discrepancy when both probes fail. -/
theorem witness_complete (hp : p.Legal) (hs : step? p = some h) (flag : Bool) :
    witness p h flag = none ↔ ∀ x, Int8Value x → ¬ issue p flag x := by
  constructor
  · intro e x hx bad
    have ⟨⟨tie, parity⟩, lower, upper⟩ := bad
    have hd := pow2_pos p.s
    have scale := ((step_iff hp h).mp hs).2
    have he := Int.ediv_mul_add_emod (p.product x) (2 ^ p.s)
    have absent : ¬ (p.iz + h ≤ 127 ∧ p.oz ≤ hi flag) ∧
        ¬ (-128 ≤ p.iz - 3 * h ∧ lo flag ≤ p.oz - 2) := by
      unfold witness at e
      split at e
      · contradiction
      · split at e
        · contradiction
        · exact ⟨by assumption, by assumption⟩
    unfold Int8Value at hx
    -- Even floor quotients are either nonnegative or at most −2.
    by_cases pos : 0 ≤ p.product x / 2 ^ p.s
    · have := Int.mul_nonneg pos (Int.le_of_lt hd)
      have le : h * p.m ≤ p.product x := by omega
      have := Int.le_of_mul_le_mul_right le hp.1
      omega
    · have neg : p.product x / 2 ^ p.s ≤ -2 := by omega
      have := Int.mul_le_mul_of_nonneg_right neg (Int.le_of_lt hd)
      have le : p.product x ≤ -3 * h * p.m := by rw [Int.mul_assoc]; omega
      have := Int.le_of_mul_le_mul_right le hp.1
      omega
  · intro good
    cases e : witness p h flag with
    | none => rfl
    | some x =>
      have ⟨hx, bad⟩ := witness_sound hp hs e
      exact False.elim (good x hx bad)

theorem byte_issue (hp : p.Legal) (x : Int) :
    issue p false x ↔ p.onnx x ≠ p.tosa x := by
  rw [Params.mismatch_iff hp]
  simp only [issue, lo, hi, Bool.false_eq_true, ite_false]
  exact and_congr_right fun _ => and_congr_right fun _ => by omega

theorem flag_issue (hp : p.Legal) (x : Int) (hx : Int8Value x) :
    issue p true x ↔ RvvPipeline.lane p .rne (BitVec.ofInt 8 x) ≠
                     RvvPipeline.lane p .rnu (BitVec.ofInt 8 x) := by
  rw [RvvPipeline.mismatch_with_flag hp,
      BitVec.toInt_ofInt_eq_self (by decide) hx.1 (by have := hx.2; omega)]
  rfl

/-- Same verdict as the exhaustive ONNX/TOSA byte gate. -/
theorem byte_accept (hp : p.Legal) (hs : step? p = some h) :
    witness p h false = none ↔ p.accept = true := by
  rw [witness_complete hp hs, Params.accept_iff, and_iff_right hp]
  simp [byte_issue hp]

/-- Same verdict as the RVV gate for every active input list and initial vxsat. -/
theorem flag_accept (hp : p.Legal) (hs : step? p = some h) :
    witness p h true = none ↔ RvvPipeline.accept p = true := by
  rw [witness_complete hp hs, RvvPipeline.accept, Bool.and_eq_true, Params.valid_iff,
      and_iff_right hp, List.isEmpty_iff, RvvPipeline.witnesses_empty]
  constructor
  · intro good x
    have hx : Int8Value x.toInt := by
      have := BitVec.le_toInt x
      have := BitVec.toInt_lt (x := x)
      unfold Int8Value
      omega
    have h' := good _ hx
    rw [flag_issue hp _ hx, BitVec.ofInt_toInt] at h'
    exact Decidable.byContradiction h'
  · intro good x hx
    rw [flag_issue hp _ hx]
    exact fun bad => bad (good _)

/-- Five signed-byte zero-point pairs admit direct half-scale substitution. -/
theorem half_bytes {iz oz : Int} (hi' : Int8Value iz) (ho : Int8Value oz) :
    (half iz oz).accept = true ↔
    (iz = 127 ∧ oz ≤ -127) ∨ (iz ≤ -126 ∧ oz = 127) := by
  have hp := half_legal hi' ho
  rw [← byte_accept hp (h := 1) ((step_iff hp _).mpr (by simp only [half]; decide))]
  unfold Int8Value at *
  simp only [witness, half, lo, hi, Bool.false_eq_true, ite_false]
  split
  · simp
    omega
  · split <;> simp <;> omega

/-- Only one of those five pairs preserves vxsat on every active input list. -/
theorem half_flags {iz oz : Int} (hi' : Int8Value iz) (ho : Int8Value oz) :
    RvvPipeline.accept (half iz oz) = true ↔ iz = 127 ∧ oz = -128 := by
  have hp := half_legal hi' ho
  rw [← flag_accept hp (h := 1) ((step_iff hp _).mpr (by simp only [half]; decide))]
  unfold Int8Value at *
  simp only [witness, half, lo, hi, ite_true]
  split
  · simp
    omega
  · split <;> simp <;> omega

end Quantization.Probes
