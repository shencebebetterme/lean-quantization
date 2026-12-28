import Quantization.Rvv

/-!
Signed int8 DQ→Q and RESCALE, per tensor or in one channel. `onnx`
uses the exact ratio of the two real scales. It models an implementation
only when the intermediate dequantization and division are exact (or
independently known to preserve the same rounding decisions).
-/

namespace Quantization

def Int8Value (x : Int) : Prop := -128 ≤ x ∧ x ≤ 127

instance (x : Int) : Decidable (Int8Value x) := by
  unfold Int8Value
  infer_instance

/-- DequantizeLinear-23 in units of a common positive scale. -/
def dequantize (x a iz : Int) : Int := (x - iz) * a

/-- QuantizeLinear-23 to a signed byte, with exact division by a positive scale. -/
def quantize (y b oz : Int) : Int := clip (-128) 127 (nearestEven y b + oz)

theorem quantize_dequantize (x z : Int) {a : Int} (hx : Int8Value x) (ha : 0 < a) :
    quantize (dequantize x a z) a z = x := by
  have hn : a ≠ 0 := by omega
  unfold quantize dequantize nearestEven
  rw [Int.mul_ediv_cancel _ hn, Int.mul_emod_left]
  unfold Int8Value at hx
  dsimp
  unfold clip
  split <;> omega

/-- One signed int8→int8 channel. The exact scale ratio is m / 2^s. -/
structure Params where
  m : Int
  s : Nat
  iz : Int
  oz : Int
  deriving Repr, DecidableEq

namespace Params

/-- For a DQ→Q pair we additionally require a positive ratio. -/
def Legal (p : Params) : Prop :=
  0 < p.m ∧ Int8Value p.iz ∧ Int8Value p.oz ∧
    ∀ x, Int8Value x → Valid32 (x - p.iz) p.m p.s

/-- Check the two centered endpoints. The CLI checks the shift range before
    constructing any large powers. -/
def valid (p : Params) : Bool :=
  decide (0 < p.m ∧ p.m < 2147483648 ∧ 2 ≤ p.s ∧ p.s ≤ 62 ∧
          Int8Value p.iz ∧ Int8Value p.oz) &&
  decide (-(2 ^ (p.s - 1) : Int) ≤ -128 - p.iz ∧ 127 - p.iz < 2 ^ (p.s - 1))

theorem valid_iff (p : Params) : p.valid = true ↔ p.Legal := by
  simp only [valid, Bool.and_eq_true, decide_eq_true_eq]
  unfold Legal Int8Value Valid32
  constructor
  · intro h
    refine ⟨by omega, by omega, by omega, ?_⟩
    intro x hx
    omega
  · rintro ⟨hp, hi, ho, h⟩
    have l := h (-128) (by decide)
    have u := h 127 (by decide)
    omega

theorem Legal.shift {p : Params} (h : p.Legal) : 0 < p.s ∧ p.s ≤ 62 := by
  have hs := h.2.2.2 0 (by decide)
  unfold Valid32 at hs
  omega

def product (p : Params) (x : Int) : Int := (x - p.iz) * p.m

def onnx (p : Params) (x : Int) : Int :=
  quantize (dequantize x p.m p.iz) (2 ^ p.s) p.oz

def tosa (p : Params) (x : Int) : Int :=
  clip (-128) 127 (applyScale32 (x - p.iz) p.m p.s + p.oz)

/-- Mask the low s+1 bits of the *product*. Apply the one-unit correction
    before the final saturating cast. -/
def repaired (p : Params) (x : Int) : Int :=
  let mask := maskedLow (BitVec.ofInt 64 (p.product x)) (p.s + 1)
  let scaled := applyScale32 (x - p.iz) p.m p.s
  let adj := if mask = 2 ^ (p.s - 1) then 1 else 0
  clip (-128) 127 (scaled - adj + p.oz)

def rvv (p : Params) (mode : Mode) (x : Int) : Int :=
  clip (-128) 127 (roundoff mode (p.product x) p.s + p.oz)

/-- Equality of scale ratios suffices, independently of how scales are normalized. -/
theorem onnx_of_ratio (p : Params) (x a : Int) {b : Int} (hb : 0 < b)
    (hr : b * p.m = (2 : Int) ^ p.s * a) :
    p.onnx x = quantize (dequantize x a p.iz) b p.oz := by
  unfold onnx quantize dequantize
  rw [← nearestEven_scale _ _ hb, ← nearestEven_scale ((x - p.iz) * a) b (pow2_pos p.s),
      Int.mul_left_comm b _ p.m, Int.mul_left_comm _ _ a, hr, Int.mul_comm b (2 ^ p.s)]

theorem result_fits {p : Params} (hp : p.Legal) {x : Int} (hx : Int8Value x) :
    let y := applyScale32 (x - p.iz) p.m p.s + p.oz
    (-2147483648 ≤ y ∧ y < 2147483648) := by
  have h := result_bounds (hp.2.2.2 x hx)
  obtain ⟨l, u⟩ := hp.2.2.1
  dsimp
  omega

/-- Equivalence criterion after zero-point addition and saturation. -/
theorem mismatch_iff {p : Params} (hp : p.Legal) (x : Int) :
    p.onnx x ≠ p.tosa x ↔
      evenTie (p.product x) (2 ^ p.s) ∧
      -128 ≤ p.product x / 2 ^ p.s + p.oz ∧ p.product x / 2 ^ p.s + p.oz < 127 := by
  unfold tosa
  rw [applyScale32_eq _ _ hp.shift.1]
  exact clipped_mismatch_iff _ _ _ _ (pow2_pos _)

theorem error {p : Params} (hp : p.Legal) (x : Int) :
    0 ≤ p.tosa x - p.onnx x ∧ p.tosa x - p.onnx x ≤ 1 := by
  unfold tosa
  rw [applyScale32_eq _ _ hp.shift.1]
  exact clipped_error _ _ _ _ (pow2_pos _)

theorem repaired_eq {p : Params} (hp : p.Legal) (x : Int) :
    p.repaired x = p.onnx x := by
  unfold repaired product
  rw [applyScale32_eq _ _ hp.shift.1]
  simp only [← evenTie_mask _ hp.shift.1 hp.shift.2]
  unfold onnx quantize dequantize
  rw [← corrected_eq _ (pow2_pos p.s)]
  rfl

theorem rvv_rne (p : Params) (x : Int) : p.rvv .rne x = p.onnx x := by
  unfold rvv
  rw [roundoff_eq]
  rfl

theorem rvv_rnu {p : Params} (hp : p.Legal) (x : Int) : p.rvv .rnu x = p.tosa x := by
  unfold rvv tosa
  rw [roundoff_eq, applyScale32_eq _ _ hp.shift.1]
  rfl

end Params
end Quantization
