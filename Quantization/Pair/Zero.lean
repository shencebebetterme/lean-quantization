import Quantization.Pair.Order

/-! # Quantized zeros under saturation and exact row translation -/

namespace Quantization.Pair
open Linear

def zeroContribution (z b c : Int) := madd z z b c - z*(b+c)

theorem zeroContribution_eq (z b c : Int) :
    zeroContribution z b c = 0 ↔ -32768 ≤ z*(b+c) ∧ z*(b+c) ≤ 32767 := by
  unfold zeroContribution madd
  rw [Int.sub_eq_zero, Int.mul_add, saturate_eq_iff]

theorem zero_iff_half {z : Int} (hz : U8 z) :
    (∀ b c, S8 b → S8 c → zeroContribution z b c = 0) ↔ z ≤ 128 := by
  constructor
  · intro h
    have ht := (zeroContribution_eq _ _ _).mp (h (-128) (-128) (by decide) (by decide))
    omega
  · intro h b c hb hc
    have hh : Half z := ⟨hz.1, h⟩
    rw [zeroContribution, half_madd hh hh hb hc, Int.mul_add, Int.sub_self]

theorem qwen_zero (z : Int) (h : U8 z) :
    zeroContribution z (-7) (-127) = max 0 (134*z - 32768) := by
  unfold zeroContribution madd saturate
  unfold U8 at h
  omega

def shiftBlock (s : Int) (p : Block) : Block := ⟨p.x-s, p.y-s, p.b, p.c⟩

theorem corrected_cons (t : Block) (ts : List Block) (z b : Int) (f : Block → Int) :
    corrected z b f (t :: ts) = f t - z * (t.b + t.c) + corrected z b f ts := by
  simp only [corrected, col_eq, List.map_cons, List.sum_cons, Int.mul_add]
  omega

/-- A common translation of the row and its zero point preserves all
    centered products. This condition only needs to be checked once per
    activation row and works for every signed column. -/
theorem shift_correct {s z bias : Int} {ts : List Block} (ht : Valid ts)
    (hr : ∀ p ∈ ts, Half (p.x-s) ∧ Half (p.y-s)) :
    corrected (z-s) bias rawPair (ts.map (shiftBlock s)) = ideal z bias ts := by
  rw [← corrected_unbounded]
  induction ts with
  | nil => simp [corrected, col]
  | cons t ts ih =>
    have ⟨hx, hy⟩ := hr t (by simp)
    have ⟨_, _, hb, hc⟩ := ht t (by simp)
    rw [List.map_cons, corrected_cons, corrected_cons,
        ih (fun p hp => ht p (by simp [hp])) (fun p hp => hr p (by simp [hp]))]
    simp only [shiftBlock, rawPair, half_madd hx hy hb hc, unbounded, Int.sub_mul, Int.mul_add]
    omega

/-- The interval must accommodate one scalar zero point and every code.
    Choosing the lower endpoint attains the sharp width bound. -/
theorem translation_exists {lo hi : Int} (h : lo ≤ hi) :
    (∃ s, ∀ x : Int, lo ≤ x → x ≤ hi → Half (x-s)) ↔ hi-lo ≤ 128 := by
  constructor
  · rintro ⟨s, hs⟩
    have a := hs lo (Int.le_refl _) h
    have b := hs hi h (Int.le_refl _)
    unfold Half at *
    omega
  · exact fun hw => ⟨lo, fun x hx hy => by unfold Half; omega⟩

/-! ## Little-endian packed witnesses

At fixed size, one natural number represents a byte stream. Each recursive
step consumes two bytes. Prove a single, kernel-reducible computation equal
to the centered reference and the actual widened execution respectively.
-/

namespace Packed

def u (x : Nat) : Int := (x % 256 : Nat)
def s (x : Nat) : Int := if u x < 128 then u x else u x - 256
def pair (a w : Nat) : Block := ⟨u a, u (a/256), s w, s (w/256)⟩

theorem vu (x : Nat) : U8 (u x) := by unfold U8 u; omega
theorem vs (x : Nat) : S8 (s x) := by
  have h := vu x
  unfold U8 at h
  unfold S8 s
  split <;> omega

def blocks : Nat → Nat → Nat → List Block
  | 0, _, _ => []
  | k+1, a, w => pair a w :: blocks k (a/65536) (w/65536)

theorem profile (k a w : Nat) : Valid (blocks k a w) ∧ (blocks k a w).length = k := by
  induction k generalizing a w with
  | zero => simp [blocks, Valid]
  | succ k ih =>
    obtain ⟨hv, hl⟩ := ih (a/65536) (w/65536)
    rw [blocks]
    refine ⟨?_, by simp [hl]⟩
    intro t ht
    rcases List.mem_cons.mp ht with rfl | tail
    · simp only [Block.valid, pair]
      exact And.intro (vu a) (And.intro (vu (a/256)) (And.intro (vs w) (vs (w/256))))
    · exact hv _ tail

def sum (z : Int) (f : Block → Int) : Nat → Nat → Nat → Int
  | 0, _, _ => 0
  | k+1, a, w =>
    let p := pair a w
    f p - z * (p.b+p.c) + sum z f k (a/65536) (w/65536)

theorem sum_eq (z : Int) (f : Block → Int) (k a w : Nat) :
    sum z f k a w = corrected z 0 f (blocks k a w) := by
  induction k generalizing a w with
  | zero => simp [sum, blocks, corrected, col]
  | succ k ih =>
    rw [blocks, corrected_cons, sum, ← ih]

def Claim (k a w : Nat) (z e r : Int) : Prop :=
  ideal z 0 (blocks k a w) = e ∧
  ∀ ys : List Int, ys.Perm (pieces rawPass (blocks k a w)) →
    (execute z (blocks k a w) ys).toInt = r

theorem verify {k a w : Nat} {z e r : Int} (hk : k ≤ 8192) (hz : U8 z)
    (he : sum z unbounded k a w = e) (hr : sum z rawPair k a w = r) :
    Claim k a w z e r := by
  obtain ⟨hv, hl⟩ := profile k a w
  rw [sum_eq, corrected_unbounded] at he
  rw [sum_eq] at hr
  refine ⟨he, fun ys hp => ?_⟩
  have eq : rawPass.value = rawPair := funext fun _ => Int.add_zero _
  rw [execute_corr hv (by omega) hz (Order.raw_small _) hp, eq, hr]

end Packed

/-- Ignoring all safe pairs preserves the pointwise sum of hardware errors. -/
def exposed (ts : List Block) :=
  ts.filter fun t => decide (¬ Safe t.b t.c)

theorem exposed_error {ts : List Block} (h : Valid ts) :
    (ts.map errorAt).sum = ((exposed ts).map errorAt).sum := by
  induction ts with
  | nil => rfl
  | cons t ts ih =>
    have step := ih (fun p hp => h p (by simp [hp]))
    have ⟨hx, hy, hb, hc⟩ := h t (by simp)
    rw [List.map_cons, List.sum_cons, step]
    by_cases safe : Safe t.b t.c
    · have z : errorAt t = 0 := by
        rw [errorAt, defect, safe_madd hx hy hb hc safe, Int.sub_self]
      simp [exposed, safe, z]
    · simp [exposed, safe]

theorem one_zero_pair {ts : List Block} {z b c : Int} (hv : Valid ts)
    (h : exposed ts = [⟨z,z,b,c⟩]) :
    corrected z 0 rawPair ts = ideal z 0 ts + zeroContribution z b c := by
  have e := error_sum z 0 ts
  rw [exposed_error hv, h, List.map_singleton, List.sum_singleton] at e
  simp only [errorAt, defect, ← Int.mul_add] at e
  unfold zeroContribution
  omega

theorem Packed.verify_single {k a w : Nat} {z b c e r : Int} (hk : k ≤ 8192) (hz : U8 z)
    (he : Packed.sum z unbounded k a w = e)
    (hp : exposed (Packed.blocks k a w) = [⟨z,z,b,c⟩])
    (hr : e + zeroContribution z b c = r) :
    Packed.Claim k a w z e r ∧ exposed (Packed.blocks k a w) = [⟨z,z,b,c⟩] := by
  refine ⟨Packed.verify hk hz he ?_, hp⟩
  rw [Packed.sum_eq, corrected_unbounded] at he
  rw [Packed.sum_eq, one_zero_pair (Packed.profile ..).1 hp, he, hr]

end Quantization.Pair
