import Quantization.Rvv

/-!
LiteRT's double-rounding, signed-32-bit multiplier path with shift `-r`,
`1 ≤ r ≤ 31`. The high product rounds towards +∞ at a tie. The second
rounding sends ties away from zero. The TOSA 1.0.2 target uses shift
`31 + r`. See examples/litert for the source files and the compiled graphs.
-/

namespace Quantization.Lite

/-- gemmlowp's signed high multiply. With nonnegative `m`, the exceptional
    saturating product INT_MIN × INT_MIN is unreachable. C++ divides
    towards zero, modelled here with `tdiv`. -/
def highMul (x m : Int) : Int :=
  let p := x * m
  (p + if 0 ≤ p then 1073741824 else 1 - 1073741824).tdiv 2147483648

/-- RoundingDivideByPOT. The low `r` bits are unchanged by sign extension. -/
def divide (h : Int) (r : Nat) : Int :=
  let rem := maskedLow (BitVec.ofInt 64 h) r
  let threshold := ((2 ^ r - 1 : Int) >>> 1) + if h < 0 then 1 else 0
  (h >>> r) + if threshold < rem then 1 else 0

def requantize (x m : Int) (r : Nat) : Int := divide (highMul x m) r

/-- TOSA §4.5.5, scale32=true, DOUBLE_ROUND, shift strictly above 31. -/
def doubleRound (x m : Int) (r : Nat) : Int :=
  let bias := 2 ^ (30 + r) + if x < 0 then -1073741824 else 1073741824
  (x * m + bias) >>> (31 + r)

theorem highMul_eq (x m : Int) :
    highMul x m = (x * m + 1073741824) / 2147483648 := by
  unfold highMul
  dsimp only
  split
  · exact Int.tdiv_eq_ediv_of_nonneg (by omega)
  · rw [show x * m + (1 - 1073741824) = -(1073741823 - x * m) by omega,
        Int.neg_tdiv, Int.tdiv_eq_ediv_of_nonneg (by omega)]
    omega

theorem divide_eq (h : Int) {r : Nat} (hr : 0 < r) (hu : r ≤ 31) :
    divide h r = (h + (2 ^ (r - 1) - if h < 0 then 1 else 0)) / 2 ^ r := by
  let k : Int := 2 ^ (r - 1) - if h < 0 then 1 else 0
  have hp := pow2_pos (r - 1)
  have he := pow2_double hr
  have h₀ : 0 ≤ k := by unfold k; split <;> omega
  have h₁ : k < 2 ^ r := by unfold k; split <;> omega
  change divide h r = (h + k) / 2 ^ r
  rw [Int.add_ediv_of_pos (pow2_pos r), Int.ediv_eq_zero_of_lt h₀ h₁,
      Int.emod_eq_of_lt h₀ h₁]
  unfold divide k
  rw [maskedLow_eq h (by omega), shift_as_ediv, shift_as_ediv]
  dsimp only
  split <;> split <;> split <;> omega

private theorem divide_sign {x m : Int} {r : Nat} (hm : 0 ≤ m)
    (hr : 0 < r) (hu : r ≤ 31) :
    requantize x m r =
      (highMul x m + (2 ^ (r - 1) - if x < 0 then 1 else 0)) / 2 ^ r := by
  rw [requantize, divide_eq _ hr hu, highMul_eq]
  by_cases hx : x < 0
  · have hx' := Int.mul_nonpos_of_nonpos_of_nonneg (Int.le_of_lt hx) hm
    rw [ite_eq_left hx]
    split
    · rfl
    · have h : (x * m + 1073741824) / 2147483648 = 0 := by omega
      rw [h]
      have hp := pow2_pos (r - 1)
      have he := pow2_double hr
      rw [Int.ediv_eq_zero_of_lt (by omega) (by omega), Int.ediv_eq_zero_of_lt (by omega) (by omega)]
  · have hx' := Int.mul_nonneg (by omega : 0 ≤ x) hm
    rw [ite_eq_right hx, ite_eq_right (by omega : ¬(x * m + 1073741824) / 2147483648 < 0)]

/-- The sign adjustment in a one-shot TOSA multiply implements the two
    distinct tie rules, even when a negative product first rounds to zero. -/
theorem double_eq {x m : Int} {r : Nat} (hm : 0 ≤ m)
    (hr : 0 < r) (hu : r ≤ 31) : doubleRound x m r = requantize x m r := by
  rw [divide_sign hm hr hu, highMul_eq, ← Int.add_mul_ediv_right _ _ (by decide),
      Int.ediv_ediv_of_nonneg (by decide)]
  unfold doubleRound
  rw [shift_as_ediv, Int.pow_add, Int.pow_add]
  have he := pow2_double hr
  apply congrArg (· / ((2 : Int) ^ 31 * 2 ^ r))
  rw [Int.sub_mul]
  split <;> omega

/-- TOSA fixed-width multiply-add and arithmetic shift before clipping. -/
def doubleWord (x m : Int) (r : Nat) : BitVec 64 :=
  let bias := 2 ^ (30 + r) + if x < 0 then -1073741824 else 1073741824
  (BitVec.ofInt 64 x * BitVec.ofInt 64 m + BitVec.ofInt 64 bias).sshiftRight (31 + r)

theorem doubleWord_exact {x m : Int} {r : Nat} (hr : 0 < r)
    (h : Valid32 x m (31 + r)) : (doubleWord x m r).toInt = requantize x m r := by
  have hp := product_bounds h
  have hu : 30 + r < 62 := by unfold Valid32 at h; omega
  have hb : (2 : Int) ^ (30 + r) ≤ 2 ^ 61 := by
    rcases Nat.eq_or_lt_of_le (by omega : 30 + r ≤ 61) with he | hl
    · rw [he]; exact Int.le_refl _
    · exact Int.le_of_lt (Int.pow_lt_pow_of_lt (by decide) hl)
  have hlo := pow2_pos (30 + r)
  rw [← double_eq h.2.2.1 hr (by omega)]
  unfold doubleWord doubleRound
  dsimp only
  rw [← BitVec.ofInt_mul, ← BitVec.ofInt_add, BitVec.toInt_sshiftRight]
  apply congrArg (fun y : Int => y >>> (31 + r))
  apply BitVec.toInt_ofInt_eq_self (by decide) <;> split <;> omega

/-- The reference nudge fits in int64, and the high product in int32. -/
theorem highMul_bounds {x m : Int} {s : Nat} (h : Valid32 x m s) :
    let p := x * m
    let n := p + if 0 ≤ p then 1073741824 else 1 - 1073741824
    (-9223372036854775808 ≤ n ∧ n < 9223372036854775808) ∧
    (-2147483648 ≤ highMul x m ∧ highMul x m < 2147483648) := by
  have hp := product_bounds h
  have hx := Int.mul_le_mul_of_nonneg_right (by unfold Valid32 at h; omega : x ≤ 2147483647)
    h.2.2.1
  have hm := h.2.2.2.1
  rw [highMul_eq]
  dsimp only
  split <;> omega

/-- A direct SINGLE_ROUND substitution can fail in a strip of width
    2^30 next to the rounding boundary, not only at exact ties.
    `q` is the single-round result with zero point, before clipping. -/
def visible (x m z lo hi : Int) (r : Nat) : Bool :=
  let b := x * m + 2 ^ (30 + r)
  let d : Int := 2 ^ (31 + r)
  let q := b / d + z
  let rem := b % d
  if x < 0 then decide (rem < 1073741824 ∧ lo < q ∧ q ≤ hi)
  else decide (d - 1073741824 ≤ rem ∧ lo ≤ q ∧ q < hi)

theorem visible_iff {x m : Int} (z lo hi : Int) {r : Nat} (hm : 0 ≤ m)
    (hr : 0 < r) (hu : r ≤ 31) :
    visible x m z lo hi r = true ↔
      clip lo hi (requantize x m r + z) ≠ clip lo hi (applyScale32 x m (31 + r) + z) := by
  have hd : (1073741824 : Int) < 2 ^ (31 + r) :=
    Int.pow_lt_pow_of_lt (b := 30) (by decide) (by omega)
  have hp := pow2_pos (31 + r)
  rw [← double_eq hm hr hu]
  unfold visible doubleRound applyScale32 clip
  dsimp only
  rw [shift_as_ediv, shift_as_ediv, show 31 + r - 1 = 30 + r by omega, ← Int.add_assoc]
  split
  · have he := Int.ediv_eq_neg_one_of_neg_of_le (by decide : (-1073741824 : Int) < 0)
      (by omega : -(-1073741824 : Int) ≤ 2 ^ (31 + r))
    have hx := Int.ediv_mul_add_emod (-1073741824) (2 ^ (31 + r))
    rw [he, Int.neg_one_mul] at hx
    rw [decide_eq_true_eq, Int.add_ediv_of_pos (b := -1073741824) hp, he]
    split <;> omega
  · rw [decide_eq_true_eq, Int.add_ediv_of_pos (b := 1073741824) hp,
        Int.ediv_eq_zero_of_lt (by decide) hd, Int.emod_eq_of_lt (by decide) hd]
    split <;> omega

/-- Two SINGLE_ROUND operations. The first writes a signed int32
    intermediate with zero point zero. Only the second may narrow. -/
def splitRound (x m : Int) (r : Nat) : Int :=
  applyScale32 (applyScale32 x m 31) 1073741824 (30 + r)

theorem first_eq (x m : Int) : applyScale32 x m 31 = highMul x m := by
  rw [highMul_eq, applyScale32, shift_as_ediv]
  rfl

theorem second_eq (h : Int) {r : Nat} (hr : 0 < r) :
    applyScale32 h 1073741824 (30 + r) = (h + 2 ^ (r - 1)) / 2 ^ r := by
  rw [applyScale32, shift_as_ediv, show 30 + r - 1 = 30 + (r - 1) by omega,
      Int.pow_add, Int.pow_add, Int.mul_comm h, show (1073741824 : Int) = 2 ^ 30 by decide,
      ← Int.mul_add, Int.mul_ediv_mul_of_pos _ _ (pow2_pos 30)]

theorem second_min {r : Nat} (hr : 0 < r) : (1073741824 : Int) ≤ 2 ^ (30 + r - 1) := by
  rcases Nat.eq_or_lt_of_le (by omega : 30 ≤ 30 + r - 1) with e | l
  · rw [← e]; decide
  · exact Int.le_of_lt (Int.pow_lt_pow_of_lt (b := 30) (by decide) l)

/-- The second TOSA helper's input bound also holds at r = 1, where
    a non-strict upper bound on the first result would be insufficient. -/
theorem second_valid {x m : Int} {r : Nat} (h : Valid32 x m 31)
    (hr : 0 < r) (hu : r ≤ 31) :
    Valid32 (applyScale32 x m 31) 1073741824 (30 + r) := by
  have he := result_bounds h
  have hpow := second_min hr
  unfold Valid32 at *
  have hx := Int.mul_le_mul_of_nonneg_right (by omega : x ≤ 1073741823) h.2.2.1
  rw [first_eq, highMul_eq] at he ⊢
  omega

/-- When the output zero point is at or below the lower clamp (e.g.
    ReLU6 with `zero_point = -128`), every negative disagreement in
    the second operation is invisible. No sign test is needed. -/
theorem split_eq {z lo : Int} (hi x m : Int) {r : Nat} (hz : z ≤ lo)
    (hr : 0 < r) (hu : r ≤ 31) :
    clip lo hi (splitRound x m r + z) = clip lo hi (requantize x m r + z) := by
  rw [splitRound, first_eq, second_eq _ hr, requantize, divide_eq _ hr hu]
  split
  · have he := pow2_double hr
    have hp := pow2_pos r
    have hl : (highMul x m + 2 ^ (r - 1)) / 2 ^ r ≤ 0 := by
      rw [Int.ediv_le_iff_le_mul hp, Int.zero_mul]
      omega
    have hu' : (highMul x m + (2 ^ (r - 1) - 1)) / 2 ^ r ≤ 0 := by
      rw [Int.ediv_le_iff_le_mul hp, Int.zero_mul]
      omega
    unfold clip
    omega
  · rw [Int.sub_zero]

/-- Without the clamp hypothesis this cheaper lowering can be unsound. -/
theorem split_counterexample :
    clip (-128) 127 (splitRound (-2) 1073741824 1) = 0 ∧
    clip (-128) 127 (requantize (-2) 1073741824 1) = -1 := by decide +kernel

/-- There is headroom for adding any int8 zero point in int32. -/
theorem requantize_bounds {x m : Int} {r : Nat} (hr : 0 < r)
    (h : Valid32 x m (31 + r)) :
    -1073741824 ≤ requantize x m r ∧ requantize x m r ≤ 1073741824 := by
  have he := pow2_double hr
  have hp := pow2_pos (r - 1)
  have hh := (highMul_bounds h).2
  have hu : r ≤ 31 := by unfold Valid32 at h; omega
  rw [requantize, divide_eq _ hr hu, Int.le_ediv_iff_mul_le (pow2_pos r),
      Int.ediv_le_iff_le_mul (pow2_pos r)]
  split <;> omega

/-- A portable lowering using two 64-bit multiply-add-shifts. -/
theorem splitWord_exact {x m z lo : Int} (hi : Int) {r : Nat} (hz : z ≤ lo)
    (h : Valid32 x m 31) (hr : 0 < r) (hu : r ≤ 31) :
    clip lo hi ((wordScale32 (wordScale32 x m 31).toInt 1073741824 (30 + r)).toInt + z)
      = clip lo hi (requantize x m r + z) := by
  rw [wordScale32_exact h, wordScale32_exact (second_valid h hr hu)]
  exact split_eq _ _ _ hz hr hu

end Quantization.Lite
