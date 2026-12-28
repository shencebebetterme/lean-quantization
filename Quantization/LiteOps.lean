import Quantization.LitePortable
import Quantization.Linear.Bounds

/-!
The remaining arithmetic in an integer MobileNetV2 trunk. ADD rescales
each signed byte *after* an exact 20-bit left shift, then rescales their
sum. Global MEAN folds the divisor into a supplied output multiplier.
-/

namespace Quantization.Lite

open Linear

private theorem centered {x z : Int} (hx : Code.s8.contains x) (hz : Code.s8.contains z) :
    -255 ≤ x - z ∧ x - z ≤ 255 := by
  simp only [Code.contains, Code.lo, Code.hi] at hx hz
  omega

namespace Residual

def expand (x z : Int) : Int := (x - z) * 1048576

theorem expand_exact {x z : Int} (hx : Code.s8.contains x) (hz : Code.s8.contains z) :
    Valid32 (x - z) 1073741824 10 ∧
      applyScale32 (x - z) 1073741824 10 = expand x z ∧
      -267386880 ≤ expand x z ∧ expand x z ≤ 267386880 := by
  have := centered hx hz
  rw [applyScale32, shift_as_ediv]
  unfold Valid32 expand
  omega

def branch (q : Scale) (x z : Int) : Int :=
  requantize (expand x z) q.m q.r

def lowerBranch (q : Scale) (t : Target) (x z : Int) : Int :=
  q.lower t (applyScale32 (x - z) 1073741824 10) 0 (-2147483648) 2147483647

theorem branch_bounds {q : Scale} (hq : q.Valid) {x z : Int}
    (hx : Code.s8.contains x) (hz : Code.s8.contains z) :
    -267386880 ≤ branch q x z ∧ branch q x z ≤ 267386880 := by
  obtain ⟨_, _, hl, hu⟩ := expand_exact hx hz
  obtain ⟨hm, hm', hr⟩ := hq
  have h₁ := Int.mul_le_mul_of_nonneg_right hl hm
  have h₂ := Int.mul_le_mul_of_nonneg_right hu hm
  have hh : -267386880 ≤ highMul (expand x z) q.m ∧
      highMul (expand x z) q.m ≤ 267386880 := by rw [highMul_eq]; omega
  unfold branch
  by_cases he : q.r = 0
  · rw [he, ← no_shift, first_eq]
    exact hh
  have hd := pow2_double (by omega : 0 < q.r)
  have hp := pow2_pos (q.r - 1)
  rw [requantize, divide_eq _ (by omega) hr, Int.le_ediv_iff_mul_le (pow2_pos q.r),
      Int.ediv_le_iff_le_mul (pow2_pos q.r)]
  split <;> omega

theorem lowerBranch_eq {q : Scale} (hq : q.Valid) (t : Target) {x z : Int}
    (hx : Code.s8.contains x) (hz : Code.s8.contains z) :
    lowerBranch q t x z = branch q x z := by
  obtain ⟨_, he, hl, hu⟩ := expand_exact hx hz
  have h := hq.legal (v := expand x z) (by unfold InRange; omega)
  have hb := branch_bounds hq hx hz
  rw [lowerBranch, he, h.correct, Scale.eval, Int.add_zero]
  exact clip_eq_self (x := branch q x z) (by omega) (by omega)

structure Add where
  left : Scale
  right : Scale
  out : Scale
  lz : Int
  rz : Int
  oz : Int
  deriving Repr

def Add.Valid (a : Add) : Prop :=
  a.left.Valid ∧ a.right.Valid ∧ a.out.Valid ∧
  Code.s8.contains a.lz ∧ Code.s8.contains a.rz ∧ Code.s8.contains a.oz

instance (a : Add) : Decidable a.Valid := by unfold Add.Valid; infer_instance

def Add.eval (a : Add) (x y : Int) : Int :=
  a.out.eval (branch a.left x a.lz + branch a.right y a.rz) a.oz (-128) 127

def Add.lower (a : Add) (t : Target) (x y : Int) : Int :=
  a.out.lower t (lowerBranch a.left t x a.lz + lowerBranch a.right t y a.rz) a.oz (-128) 127

theorem Add.Valid.correct {a : Add} (h : a.Valid) (t : Target) {x y : Int}
    (hx : Code.s8.contains x) (hy : Code.s8.contains y) :
    Legal (branch a.left x a.lz + branch a.right y a.rz) a.out ∧
    a.lower t x y = a.eval x y := by
  obtain ⟨hl, hr, ho, hlz, hrz, _⟩ := h
  have hb := branch_bounds hl hx hlz
  have hb' := branch_bounds hr hy hrz
  have hi : InRange (branch a.left x a.lz + branch a.right y a.rz) := by unfold InRange; omega
  rw [Add.lower, lowerBranch_eq hl t hx hlz, lowerBranch_eq hr t hy hrz]
  exact ⟨ho.legal hi, (ho.legal hi).correct _ _ _ _⟩

end Residual

namespace Mean

def sourceSum (xs : List Int) (z : Int) : Int := xs.sum - xs.length * z

def targetSum (xs : List Int) (z : Int) : Int :=
  (xs.map fun x => applyScale32 (x - z) 1073741824 30).sum

theorem centered_exact {x z : Int} (hx : Code.s8.contains x) (hz : Code.s8.contains z) :
    Valid32 (x - z) 1073741824 30 ∧
    applyScale32 (x - z) 1073741824 30 = x - z := by
  have := centered hx hz
  rw [applyScale32, shift_as_ediv]
  unfold Valid32
  omega

theorem sum_eq (xs : List Int) (z : Int) : targetSum xs z = sourceSum xs z := by
  induction xs with
  | nil => simp [targetSum, sourceSum]
  | cons x xs ih =>
    simp only [sourceSum, targetSum, List.map_cons, List.sum_cons, List.length_cons,
      Int.natCast_add, Int.cast_ofNat_Int, Int.add_mul, Int.one_mul] at ih ⊢
    rw [applyScale32, shift_as_ediv]
    omega

/-- Also applies to each subset or partial sum that meets this length bound. -/
theorem sum_range {xs : List Int} {z : Int} (hx : ∀ x ∈ xs, Code.s8.contains x)
    (hz : Code.s8.contains z) (hk : xs.length * 255 < 1073741824) : InRange (targetSum xs z) := by
  have hb : (targetSum xs z).natAbs ≤ xs.length * 255 := by
    apply sum_bound _ (Nat.le_refl _)
    intro x hm
    have := centered (hx x hm) hz
    rw [(centered_exact (hx x hm) hz).2]
    omega
  unfold InRange
  omega

/-- `q` is the multiplier *after* incorporating the number of elements. -/
theorem correct {q : Scale} (hq : q.Valid) (t : Target) (oz : Int) {xs : List Int} {z : Int}
    (hx : ∀ x ∈ xs, Code.s8.contains x) (hz : Code.s8.contains z)
    (hk : xs.length * 255 < 1073741824) :
    q.lower t (targetSum xs z) oz (-128) 127 = q.eval (sourceSum xs z) oz (-128) 127 := by
  rw [(hq.legal (sum_range hx hz hk)).correct, sum_eq]

end Mean
end Quantization.Lite
