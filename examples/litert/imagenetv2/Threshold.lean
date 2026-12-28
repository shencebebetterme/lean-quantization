import Quantization.LitePortable

/-!
Integer correction at the first-convolution cut. Two monotone threshold
families interlace when moving one code in either family is enough to
cross the other family's current threshold. This is a sufficient test
for replacing a full search by two adjacent GATHERs and two SELECTs.

The dyadic model below spells out the half-ULP inequalities used by the
table generator, including strict vs non-strict endpoints. Agreement with
FP32 hardware and with the LiteRT CPU delegate is measured separately.
-/

namespace MobileNet.ImageNetV2.Threshold

open Quantization

abbrev Cuts := Nat → Int

/-- Indices 0 and 256 are sentinels. Levels are in offset-binary space. -/
def AtLevel (t : Cuts) (x : Int) (q : Nat) : Prop :=
  q ≤ 255 ∧ ∀ j, j ≤ 256 → (j ≤ q ↔ t j ≤ x)

def Earlier (a b : Cuts) : Prop := ∀ j, j < 256 → a j ≤ b (j+1)

theorem one_step {a b : Cuts} {x : Int} {u v : Nat} (ha : AtLevel a x u)
    (hb : AtLevel b x v) (h : Earlier a b) : v ≤ u + 1 := by
  have bound := hb.1
  by_cases e : v = 0
  · omega
  have cut := (hb.2 v (by omega)).mp (by omega)
  have le := h (v-1) (by omega)
  rw [show v - 1 + 1 = v by omega] at le
  have := (ha.2 (v-1) (by omega)).mpr (Int.le_trans le cut)
  omega

/-- The exact two comparisons in the integer TOSA graph, before subtracting 128. -/
def repair (b : Cuts) (x : Int) (u : Nat) : Int :=
  if b (u+1) ≤ x then (u : Int) + 1 else if b u ≤ x then u else (u : Int) - 1

theorem repair_eq {a b : Cuts} {x : Int} {u v : Nat} (ha : AtLevel a x u)
    (hb : AtLevel b x v) (h : Earlier a b) (g : Earlier b a) :
    repair b x u = v := by
  have bound := ha.1
  have up := one_step ha hb h
  have down := one_step hb ha g
  simp only [repair, ← hb.2 (u+1) (by omega), ← hb.2 u (by omega)]
  split
  · omega
  split <;> omega

theorem gather_indices {c u : Nat} (hc : c < 32) (hu : u ≤ 255) :
    257 * c + u < 8224 ∧ 257 * c + u + 1 < 8224 := by omega

def search (b : Cuts) (x : Int) : Nat → Nat
  | 0 => 0
  | n+1 => if b (n+1) ≤ x then n+1 else search b x n

theorem earlier_le {b : Cuts} (h : Earlier b b) {i n : Nat} (hi : i ≤ n)
    (hn : n ≤ 256) : b i ≤ b n := by
  induction n with
  | zero => rw [show i = 0 by omega]; exact Int.le_refl _
  | succ n ih =>
    by_cases e : i = n+1
    · rw [e]; exact Int.le_refl _
    exact Int.le_trans (ih (by omega) (by omega)) (h n (by omega))

theorem search_prefix {b : Cuts} {x : Int} (h : Earlier b b) (hx : b 0 ≤ x)
    (n : Nat) (hn : n ≤ 255) :
    search b x n ≤ n ∧ ∀ j, j ≤ n → (j ≤ search b x n ↔ b j ≤ x) := by
  induction n with
  | zero =>
    simp only [search]
    exact ⟨by omega, fun j hj => by rw [show j = 0 by omega]; exact iff_of_true (by omega) hx⟩
  | succ n ih =>
    obtain ⟨bound, ok⟩ := ih (by omega)
    rw [search]
    split
    · rename_i hit
      exact ⟨by omega, fun j hj => iff_of_true hj (Int.le_trans (earlier_le h hj (by omega)) hit)⟩
    · rename_i miss
      refine ⟨by omega, ?_⟩
      intro j hj
      by_cases e : j = n+1
      · rw [e]; exact iff_of_false (by omega) miss
      exact ok j (by omega)

theorem search_level {b : Cuts} {x : Int} (h : Earlier b b) (lo : b 0 ≤ x)
    (hi : x < b 256) : AtLevel b x (search b x 255) := by
  obtain ⟨bound, ok⟩ := search_prefix h lo 255 (by decide)
  refine ⟨bound, ?_⟩
  intro j hj
  by_cases e : j = 256
  · rw [e]; exact iff_of_false (by omega) (by omega)
  exact ok j (by omega)

structure Channel where
  num : Int
  den : Int
  m : Int
  s : Nat

def sentinels (t : Cuts) (j : Nat) : Int :=
  if j = 0 then -1073741824 else if j = 256 then 1073741824 else t j

def ceilDiv (a d : Int) : Int := (a + d - 1) / d

theorem ceil_iff (a x : Int) {d : Int} (hd : 0 < d) :
    ceilDiv a d ≤ x ↔ a ≤ x * d := by
  rw [ceilDiv, Int.ediv_le_iff_le_mul hd]
  omega

def candidate (c : Channel) (x : Int) : Nat :=
  (clip 0 255 (applyScale32 x c.m c.s)).toNat

def fixed (c : Channel) : Cuts :=
  sentinels (fun j => ceilDiv (((j : Int) * 2 - 1) * 2 ^ (c.s - 1)) c.m)

theorem fixed_iff (x : Int) (j : Nat) {c : Channel} (hm : 0 < c.m) (hs : 0 < c.s) :
    (j : Int) ≤ applyScale32 x c.m c.s ↔
      ceilDiv (((j : Int) * 2 - 1) * 2 ^ (c.s - 1)) c.m ≤ x := by
  rw [applyScale32, shift_as_ediv, Int.le_ediv_iff_mul_le (pow2_pos c.s), ceil_iff _ _ hm,
      Int.sub_mul, Int.one_mul, Int.mul_assoc, Int.mul_comm 2 _, ← pow2_double hs]
  omega

theorem candidate_level {x : Int} {c : Channel} (hm : 0 < c.m) (hs : 0 < c.s)
    (lo : -1073741824 ≤ x) (hi : x < 1073741824) :
    AtLevel (fixed c) x (candidate c x) := by
  unfold candidate clip
  refine ⟨by omega, ?_⟩
  intro j hj
  rw [fixed, sentinels]
  split
  · omega
  split
  · omega
  rw [← fixed_iff _ _ hm hs]
  omega

/-- H = j - 1/2, multiplied by 2^26. -/
def midpoint (j : Nat) : Int := ((j : Int) * 2 - 1) * 33554432

/-- Half a binary32 spacing at H, multiplied by 2^26.
    For even j the lower and upper spacing coincide. -/
def radius (j : Nat) : Int := 2 ^ ((2 * j - 1).log2 + 1)

/-- The target dyadic comparison for reaching level j, for 1 ≤ j ≤ 255.
    Equality is excluded at the upper endpoint of an odd j. -/
def reaches (c : Channel) (x : Int) (j : Nat) : Prop :=
  if j % 2 = 1 then (midpoint j + radius j) * c.den < x * (c.num * 67108864)
  else (midpoint j - radius j) * c.den ≤ x * (c.num * 67108864)

def target (c : Channel) : Cuts :=
  sentinels fun j =>
    if j % 2 = 1 then (midpoint j + radius j) * c.den / (c.num * 67108864) + 1
    else ceilDiv ((midpoint j - radius j) * c.den) (c.num * 67108864)

theorem target_iff {c : Channel} (x : Int) {j : Nat} (h : 0 < c.num)
    (lo : 1 ≤ j) (hi : j ≤ 255) : target c j ≤ x ↔ reaches c x j := by
  have hd : 0 < c.num * 67108864 := by omega
  rw [target, sentinels, ite_eq_right (by omega : j ≠ 0), ite_eq_right (by omega : j ≠ 256),
    reaches]
  by_cases e : j % 2 = 1
  · simp only [e, ite_true, ← Int.lt_iff_add_one_le, Int.ediv_lt_iff_lt_mul hd]
  · simp only [e, ite_false, ceil_iff _ _ hd]

/-- An executable sufficient condition for every accumulator in the signed interval. -/
def calibrated (c : Channel) : Bool :=
  decide (0 < c.num ∧ 0 < c.den ∧ 0 < c.m ∧ c.m < 2147483648 ∧ 32 ≤ c.s ∧ c.s ≤ 62) &&
  (List.range 256).all fun j =>
    decide (fixed c j ≤ target c (j+1) ∧ target c j ≤ fixed c (j+1) ∧
      target c j ≤ target c (j+1))

theorem calibration {c : Channel} (hc : calibrated c = true) :
    (0 < c.num ∧ 0 < c.den ∧ 0 < c.m ∧ c.m < 2147483648 ∧ 32 ≤ c.s ∧ c.s ≤ 62) ∧
    Earlier (fixed c) (target c) ∧ Earlier (target c) (fixed c) ∧ Earlier (target c) (target c) := by
  simp only [calibrated, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true,
    List.mem_range] at hc
  exact ⟨hc.1, fun j hj => (hc.2 j hj).1, fun j hj => (hc.2 j hj).2.1,
    fun j hj => (hc.2 j hj).2.2⟩

theorem legal {c : Channel} {x : Int} (hc : calibrated c = true)
    (lo : -1073741824 ≤ x) (hi : x < 1073741824) :
    Valid32 x c.m c.s ∧ candidate c x ≤ 255 := by
  obtain ⟨⟨_, _, hm, hu, hs, he⟩, _⟩ := calibration hc
  have hp := Int.pow_lt_pow_of_lt (b := 30) (c := c.s - 1) (by decide : (1 : Int) < 2)
    (by omega)
  refine ⟨?_, (candidate_level hm (by omega) lo hi).1⟩
  unfold Valid32
  omega

def corrected (c : Channel) (x : Int) : Int := repair (target c) x (candidate c x)

theorem corrected_eq {c : Channel} {x : Int} (hc : calibrated c = true)
    (lo : -1073741824 ≤ x) (hi : x < 1073741824) :
    corrected c x = search (target c) x 255 := by
  obtain ⟨⟨_, _, hm, _, hs, _⟩, h, g, sorted⟩ := calibration hc
  exact repair_eq (candidate_level hm (by omega) lo hi) (search_level sorted lo hi) h g

theorem corrected_iff {c : Channel} {x : Int} (hc : calibrated c = true)
    (lo : -1073741824 ≤ x) (hi : x < 1073741824) {j : Nat} (hl : 1 ≤ j) (hu : j ≤ 255) :
    (j : Int) ≤ corrected c x ↔ reaches c x j := by
  obtain ⟨⟨hn, _⟩, _, _, sorted⟩ := calibration hc
  have hx : target c 0 ≤ x := lo
  have hh : x < target c 256 := hi
  rw [corrected_eq hc lo hi, Int.ofNat_le, (search_level sorted hx hh).2 j (by omega),
    target_iff x hn hl hu]

end MobileNet.ImageNetV2.Threshold
