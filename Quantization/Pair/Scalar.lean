import Quantization.Linear.Kernel

/-!
# Unsigned activations, signed weights and pairwise i16 saturation

The instruction consumes *uncentered* bytes. Zero-point compensation happens
after the i16 stage. No distributional assumption is made on the activations.
-/

namespace Quantization.Pair
open Linear

def U8 (x : Int) : Prop := 0 ≤ x ∧ x ≤ 255
def S8 (x : Int) : Prop := -128 ≤ x ∧ x ≤ 127
def Half (x : Int) : Prop := 0 ≤ x ∧ x ≤ 128
def Safe (b c : Int) : Prop := -128 ≤ b+c ∧ b+c ≤ 128

instance (x : Int) : Decidable (U8 x) := by unfold U8; infer_instance
instance (x : Int) : Decidable (S8 x) := by unfold S8; infer_instance
instance (b c : Int) : Decidable (Safe b c) := by unfold Safe; infer_instance

def saturate (p : Int) : Int := max (-32768) (min 32767 p)
def madd (x y b c : Int) : Int := saturate (x*b + y*c)

theorem saturate_eq_iff (p : Int) :
    saturate p = p ↔ -32768 ≤ p ∧ p ≤ 32767 := by
  unfold saturate
  omega

theorem envelope {x b m : Int} (hx : 0 ≤ x ∧ x ≤ m) :
    m * min 0 b ≤ x*b ∧ x*b ≤ m * max 0 b := by
  by_cases hb : 0 ≤ b
  · rw [Int.min_eq_left hb, Int.max_eq_right hb, Int.mul_zero]
    exact ⟨Int.mul_nonneg hx.1 hb, Int.mul_le_mul_of_nonneg_right hx.2 hb⟩
  · have hn : b ≤ 0 := by omega
    rw [Int.min_eq_right hn, Int.max_eq_left hn, Int.mul_zero]
    have h₁ := Int.mul_le_mul_of_nonneg_right hx.2 (Int.neg_nonneg_of_nonpos hn)
    have h₂ := Int.mul_nonneg hx.1 (Int.neg_nonneg_of_nonpos hn)
    simp only [Int.mul_neg] at h₁ h₂
    omega

theorem safe_madd {x y b c : Int} (hx : U8 x) (hy : U8 y)
    (hb : S8 b) (hc : S8 c) (hs : Safe b c) : madd x y b c = x*b + y*c := by
  apply (saturate_eq_iff _).mpr
  have h₁ := envelope (b := b) (m := 255) hx
  have h₂ := envelope (b := c) (m := 255) hy
  unfold S8 Safe at *
  omega

/-- A single endpoint test is complete, including pairs of opposite signs. -/
theorem endpoint (b c : Int) :
    madd 255 255 b c = 255*b + 255*c ↔ Safe b c := by
  unfold madd Safe
  rw [saturate_eq_iff]
  omega

theorem all_activations_iff {b c : Int} (hb : S8 b) (hc : S8 c) :
    (∀ x y, U8 x → U8 y → madd x y b c = x*b + y*c) ↔ Safe b c :=
  ⟨fun h => (endpoint b c).mp (h 255 255 (by decide) (by decide)),
   fun hs _ _ hx hy => safe_madd hx hy hb hc hs⟩

/-- The achievable error has these extrema. Values between them need not be
    attainable. The sign is implementation minus exact. -/
def defect (x y b c : Int) : Int := madd x y b c - (x*b + y*c)

theorem defect_bounds {x y b c : Int} (hx : U8 x) (hy : U8 y) (hb : S8 b) (hc : S8 c) :
    min 0 (defect 255 255 b c) ≤ defect x y b c ∧
    defect x y b c ≤ max 0 (defect 255 255 b c) := by
  have h₁ := envelope (b := b) (m := 255) hx
  have h₂ := envelope (b := c) (m := 255) hy
  unfold S8 at *
  unfold defect madd saturate
  omega

/-- Splitting the unsigned operand at 128 bounds each two-product sum,
    including the exactly representable lower endpoint -32768. -/
theorem half_madd {x y b c : Int} (hx : Half x) (hy : Half y)
    (hb : S8 b) (hc : S8 c) : madd x y b c = x*b + y*c := by
  apply (saturate_eq_iff _).mpr
  have h₁ := envelope (b := b) (m := 128) hx
  have h₂ := envelope (b := c) (m := 128) hy
  unfold S8 at *
  omega

def Decomposes (f g : Int → Int) : Prop :=
  ∀ x, U8 x → Half (f x) ∧ Half (g x) ∧ f x + g x = x

theorem clip_sub : Decomposes (fun x => min x 128) (fun x => x - min x 128) := by
  intro x hx
  unfold Half U8 at *
  dsimp only
  omega

def low (x : Int) : Int := ((BitVec.ofInt 8 x) &&& 127).toNat
def high (x : Int) : Int := ((BitVec.ofInt 8 x) &&& 128).toNat

theorem masks : Decomposes low high := by
  have bits : ∀ a : BitVec 8, Half ((a &&& 127).toNat) ∧
      Half ((a &&& 128).toNat) ∧
      (↑(a &&& 127).toNat : Int) + (a &&& 128).toNat = a.toNat := by
    unfold Half
    decide +kernel
  intro x hx
  have h := bits (BitVec.ofInt 8 x)
  have he : ((BitVec.ofInt 8 x).toNat : Int) = x := Code.decode_encode (c := .u8) hx
  rw [he] at h
  exact h

theorem split_madd {f g : Int → Int} (hs : Decomposes f g)
    {x y b c : Int} (hx : U8 x) (hy : U8 y) (hb : S8 b) (hc : S8 c) :
    madd (f x) (f y) b c + madd (g x) (g y) b c = x*b + y*c := by
  obtain ⟨hfx, hgx, ex⟩ := hs x hx
  obtain ⟨hfy, hgy, ey⟩ := hs y hy
  rw [half_madd hfx hfy hb hc, half_madd hgx hgy hb hc]
  conv => rhs; rw [← ex, ← ey, Int.add_mul, Int.add_mul]
  omega

/-- Leave the even lane alone. Minimize absolute weight moved to the side dot. -/
def excess (b c : Int) : Int := b+c - max (-128) (min 128 (b+c))

theorem excess_zero (b c : Int) : excess b c = 0 ↔ Safe b c := by
  unfold excess Safe
  omega

theorem repair_range {b c : Int} (hb : S8 b) (hc : S8 c) :
    S8 (c - excess b c) ∧ S8 (excess b c) ∧ Safe b (c - excess b c) ∧ Safe 0 (excess b c) := by
  unfold S8 Safe excess at *
  omega

theorem repair_minimum {b c b' c' : Int} (h : Safe b' c') :
    (excess b c).natAbs ≤ (b-b').natAbs + (c-c').natAbs := by
  unfold Safe excess at *
  omega

theorem sparse_madd {x y b c : Int} (hx : U8 x) (hy : U8 y) (hb : S8 b) (hc : S8 c) :
    madd x y b (c - excess b c) + y * excess b c = x*b + y*c := by
  obtain ⟨h₁, _, hs, _⟩ := repair_range hb hc
  rw [safe_madd hx hy hb h₁ hs, Int.mul_sub]
  omega

theorem residual_madd {x y b c : Int} (hx : U8 x) (hy : U8 y) (hb : S8 b) (hc : S8 c) :
    madd x y b (c - excess b c) + madd x y 0 (excess b c) = x*b + y*c := by
  obtain ⟨_, h₂, _, hs⟩ := repair_range hb hc
  rw [safe_madd hx hy (by decide) h₂ hs, Int.mul_zero, Int.zero_add]
  exact sparse_madd hx hy hb hc

theorem recode {b : Int} (hb : S8 b) : U8 (b + 128) ∧ b + 128 - 128 = b := by
  unfold U8 S8 at *
  omega

end Quantization.Pair
