import Quantization.Rescale

/-!
A TOSA-only repair for signed bytes. The 64-bit product inside RESCALE is
not an exposed tensor. Instead test a small bit field of the original input.
Only CAST, BITWISE_AND, EQUAL, SELECT, RESCALE, ADD, MINIMUM and MAXIMUM
are needed. The model below observes the signed result of the last CAST.
-/

namespace Quantization

theorem evenTie_scale (n d : Int) {k : Int} (hk : 0 < k) :
    evenTie (k * n) (k * d) ↔ evenTie n d := by
  unfold evenTie
  rw [Int.mul_ediv_mul_of_pos _ _ hk, Int.mul_emod_mul_of_pos _ _ hk,
      Int.mul_left_comm 2 k, Int.mul_eq_mul_left_iff (by omega : k ≠ 0)]

theorem evenTie_ratio (v m a : Int) {d b : Int} (hd : 0 < d) (hb : 0 < b)
    (hr : b * m = d * a) :
    evenTie (v * m) d ↔ evenTie (v * a) b := by
  rw [← evenTie_scale (v * m) d hb, ← evenTie_scale (v * a) b hd,
      Int.mul_left_comm b _ m, Int.mul_left_comm d _ a, hr, Int.mul_comm b d]

/-- For odd a, the low bits of v alone determine whether its product with
    a has exactly bit k set in positions 0 through k+1. The base case uses
    that every odd residue modulo four is its own multiplicative inverse. -/
theorem odd_product_residue {a : Int} (ha : a % 2 = 1) (v : Int) (k : Nat) :
    v * a % 2 ^ (k + 2) = 2 ^ k ↔ v % 2 ^ (k + 2) = 2 ^ k * (a % 4) := by
  induction k generalizing v with
  | zero =>
    change v * a % 4 = 1 ↔ v % 4 = 1 * (a % 4)
    rw [Int.mul_emod]
    have hr : a % 4 = 1 ∨ a % 4 = 3 := by omega
    rcases hr with h | h <;> rw [h] <;> omega
  | succ k ih =>
    have hp : (2 : Int) ^ (k.succ + 2) = 2 * 2 ^ (k + 2) := Int.pow_succ' _ _
    by_cases he : v % 2 = 0
    · have hv : ∃ b, v = 2 * b := ⟨v / 2, by omega⟩
      obtain ⟨b, rfl⟩ := hv
      rw [hp, Int.mul_assoc, Int.mul_emod_mul_of_pos _ _ (by decide : (0 : Int) < 2),
          Int.mul_emod_mul_of_pos _ _ (by decide : (0 : Int) < 2), Int.pow_succ' 2 k,
          Int.mul_assoc, Int.mul_eq_mul_left_iff (by decide : (2 : Int) ≠ 0),
          Int.mul_eq_mul_left_iff (by decide : (2 : Int) ≠ 0)]
      exact ih b
    · have hmod : (2 : Int) ∣ 2 ^ (k.succ + 2) := ⟨2 ^ (k + 2), hp⟩
      have hl := Int.emod_emod_of_dvd (v * a) hmod
      have hr := Int.emod_emod_of_dvd v hmod
      have hprod : (v * a) % 2 = 1 := by
        rw [Int.mul_emod, ha, Int.mul_one]
        omega
      have hu : (2 : Int) ^ k.succ % 2 = 0 := pow2_even (by omega)
      have hw : (2 : Int) ^ k.succ * (a % 4) % 2 = 0 := by
        rw [Int.mul_emod, hu, Int.zero_mul]
        decide
      constructor
      · intro heq
        rw [heq, hu, hprod] at hl
        contradiction
      · intro heq
        rw [heq, hw] at hr
        exact False.elim (he hr.symm)

/-- Pull the tie detector through the odd multiplier and input subtraction. -/
theorem tie_on_input {a : Int} (ha : a % 2 = 1) (x iz : Int) (k : Nat) :
    evenTie ((x - iz) * a) (2 ^ (k + 1)) ↔
      x % 2 ^ (k + 2) = (2 ^ k * (a % 4) + iz) % 2 ^ (k + 2) := by
  rw [evenTie_lowBits _ (by omega)]
  change (x - iz) * a % 2 ^ (k + 2) = 2 ^ k ↔ _
  rw [odd_product_residue ha]
  have hp := pow2_pos k
  have hu : (2 : Int) ^ k * (a % 4) < 2 ^ (k + 2) := by
    rw [Int.pow_add]
    exact Int.mul_lt_mul_of_pos_left (by omega) hp
  have hl := Int.mul_nonneg (Int.le_of_lt hp) (by omega : 0 ≤ a % 4)
  conv => rhs; lhs; rw [← Int.sub_add_cancel x iz]
  rw [Int.emod_add_cancel_right, Int.emod_eq_of_lt hl hu]

/-- The smallest possible absolute value of a centered input hitting a
    tie is half the reduced denominator. Signed bytes are at most 255 apart. -/
theorem no_wide_tie {a v : Int} (ha : a % 2 = 1) (hv : -255 ≤ v ∧ v ≤ 255)
    {k : Nat} (hk : 8 ≤ k) : ¬evenTie (v * a) (2 ^ (k + 1)) := by
  rw [evenTie_lowBits _ (by omega)]
  change ¬v * a % 2 ^ (k + 2) = 2 ^ k
  rw [odd_product_residue ha, Int.pow_add]
  have hp : (256 : Int) ≤ 2 ^ k :=
    Int.ofNat_le.mpr (Nat.pow_le_pow_right (by decide : 0 < 2) hk)
  have hr : a % 4 = 1 ∨ a % 4 = 3 := by omega
  by_cases hv₀ : 0 ≤ v
  · rw [Int.emod_eq_of_lt hv₀ (by omega)]
    rcases hr with h | h <;> rw [h] <;> omega
  · rw [Int.emod_eq_add_self_emod, Int.emod_eq_of_lt (by omega) (by omega)]
    rcases hr with h | h <;> rw [h] <;> omega

/-- Per-channel comparison constants. Width zero and residue one disables
    the correction. Width never exceeds nine, even when the TOSA shift is 62. -/
structure MaskPlan where
  width : Nat
  residue : Int
  deriving Repr, DecidableEq

namespace MaskPlan

/-- Exact reduced ratio a / 2^e. Require a odd unless e = 0. -/
def fromRatio (a : Int) (e : Nat) (iz : Int) : MaskPlan :=
  match e with
  | 0 => ⟨0, 1⟩
  | k+1 => if k < 8 then ⟨k+2, (2 ^ k * (a % 4) + iz) % 2 ^ (k + 2)⟩ else ⟨0, 1⟩

def detect (plan : MaskPlan) (x : Int) : Prop :=
  let field := BitVec.ofInt 32 x &&& BitVec.ofNat 32 (2 ^ plan.width - 1)
  (field.toNat : Int) = plan.residue

instance (plan : MaskPlan) (x : Int) : Decidable (plan.detect x) := by
  unfold detect
  infer_instance

theorem bounds (a : Int) (e : Nat) (iz : Int) :
    let plan := fromRatio a e iz
    plan.width ≤ 9 ∧ 0 ≤ plan.residue ∧ plan.residue ≤ 511 := by
  cases e with
  | zero => simp [fromRatio]
  | succ k =>
    simp only [fromRatio]
    split
    · rename_i hk
      have h : (2 : Int) ^ (k + 2) ≤ 512 :=
        Int.ofNat_le.mpr (Nat.pow_le_pow_right (by decide : 0 < 2) (by omega : k + 2 ≤ 9))
      have hp := pow2_pos (k+2)
      have hlo := Int.emod_nonneg (2 ^ k * (a % 4) + iz) (by omega : (2 : Int) ^ (k+2) ≠ 0)
      have hhi := Int.emod_lt_of_pos (2 ^ k * (a % 4) + iz) hp
      dsimp only
      omega
    · decide

theorem detect_iff {plan : MaskPlan} (hw : plan.width < 32) (x : Int) :
    plan.detect x ↔ x % 2 ^ plan.width = plan.residue := by
  have h := Nat.pow_lt_pow_of_lt (by decide : 1 < 2) hw
  have hd : (2 : Int) ^ plan.width ∣ 2 ^ 32 := by
    refine ⟨2 ^ (32 - plan.width), ?_⟩
    rw [← Int.pow_add, Nat.add_sub_of_le (by omega : plan.width ≤ 32)]
  unfold detect
  dsimp only
  rw [BitVec.toNat_and, BitVec.toNat_ofNat, Nat.mod_eq_of_lt (by omega : 2 ^ plan.width - 1 < 2 ^ 32),
      Nat.and_two_pow_sub_one_eq_mod, BitVec.toNat_ofInt, Int.natCast_emod,
      Int.toNat_of_nonneg (Int.emod_nonneg _ (by decide)), Int.natCast_pow, Int.natCast_pow]
  have hmod := Int.emod_emod_of_dvd x hd
  change (x % (2 : Int) ^ 32) % 2 ^ plan.width = _ ↔ _
  rw [hmod]

theorem detects_tie {p : Params} (hp : p.Legal) {x : Int} (hx : Int8Value x)
    {a : Int} {e : Nat} (hodd : 0 < e → a % 2 = 1)
    (hr : (2 : Int) ^ e * p.m = 2 ^ p.s * a) :
    (fromRatio a e p.iz).detect x ↔ evenTie (p.product x) (2 ^ p.s) := by
  have hw := (bounds a e p.iz).1
  rw [detect_iff (by omega)]
  unfold Params.product
  rw [evenTie_ratio _ _ _ (pow2_pos p.s) (pow2_pos e) hr]
  cases e with
  | zero => simp [fromRatio, evenTie]
  | succ k =>
    have ha := hodd (by omega)
    simp only [fromRatio]
    split
    · exact (tie_on_input ha x p.iz k).symm
    · rename_i hk
      have hi := hp.2.1
      have hv : -255 ≤ x - p.iz ∧ x - p.iz ≤ 255 := by
        unfold Int8Value at hi hx
        omega
      have h := no_wide_tie ha hv (by omega : 8 ≤ k)
      simpa using h

/-- The corrected TOSA graph's scalar data path. RESCALE produces int32
    with output zero point 0. SELECT chooses one of two int32 offsets.
    Saturate via MINIMUM/MAXIMUM before CAST because TOSA CLAMP excludes i32. -/
def lower (plan : MaskPlan) (p : Params) (x : Int) : BitVec 8 :=
  let scaled := BitVec.ofInt 32 (applyScale32 (x - p.iz) p.m p.s)
  let offset := if plan.detect x then p.oz - 1 else p.oz
  let biased := scaled + BitVec.ofInt 32 offset
  BitVec.ofInt 8 (clip (-128) 127 biased.toInt)

theorem lower_eq {p : Params} (hp : p.Legal) {x : Int} (hx : Int8Value x)
    {a : Int} {e : Nat} (hodd : 0 < e → a % 2 = 1)
    (hr : (2 : Int) ^ e * p.m = 2 ^ p.s * a) :
    ((fromRatio a e p.iz).lower p x).toInt = p.onnx x := by
  have hraw := result_bounds (hp.2.2.2 x hx)
  obtain ⟨hlo, hhi⟩ := hp.2.2.1
  let offset := if (fromRatio a e p.iz).detect x then p.oz - 1 else p.oz
  let sum := applyScale32 (x - p.iz) p.m p.s + offset
  have ho : -129 ≤ offset ∧ offset ≤ 127 := by
    unfold offset
    split <;> omega
  have hsum : (BitVec.ofInt 32 sum).toInt = sum := by
    unfold sum
    exact BitVec.toInt_ofInt_eq_self (by decide) (by omega) (by omega)
  have hc := clip_bounds (by decide : (-128 : Int) ≤ 127) sum
  have he : sum = nearestEven (p.product x) (2 ^ p.s) + p.oz := by
    unfold sum offset
    rw [applyScale32_eq _ _ hp.shift.1]
    have h := delta (p.product x) (pow2_pos p.s)
    simp only [detects_tie hp hx hodd hr]
    unfold Params.product at *
    by_cases ht : evenTie ((x - p.iz) * p.m) (2 ^ p.s) <;> simp [ht] at h ⊢ <;> omega
  unfold lower
  dsimp only
  rw [← BitVec.ofInt_add, hsum, BitVec.toInt_ofInt_eq_self (by decide) hc.1 (by omega), he]
  rfl

end MaskPlan
end Quantization
