import Quantization.ScoreCohort

/-!
# Certifying score margins with two competitors per row

Before and after the first maximum, only the strongest competitor matters.
A competitor on the left may win a tie. A competitor on the right must
strictly improve the score. The checks here preserve that asymmetry.
-/

namespace Quantization.Score.Margin

inductive Path where
  | recode
  | raw

def Path.scores : Path → Row → Nat
  | .recode, r => r.recodeScores
  | .raw, r => r.rawScores

def Path.pick : Path → Row → Nat
  | .recode, r => r.recode
  | .raw, r => r.raw

theorem Path.first {n : Nat} {r : Row} (path : Path) (h : r.Valid n) :
    First n (path.scores r) (path.pick r) := by
  cases path
  · exact h.recodeFirst
  · exact h.rawFirst

/-- Express a dyadic rational numerator / 2^exp in exact score units.
The generated certificates use exp ≤ 1074 and emit the two components. -/
def dyadic (numerator exp : Nat) : Nat := numerator * 2^(1074-exp)

/-- Distances use the least subnormal as unit. "earlier" means some
minimum-gap competitor wins a tie at that gap. "failure" is the first
closed tolerance where finite binary64 scores can change a prediction. -/
structure Limits where
  gap : Nat
  earlier : Bool
  failure : Nat

def value (x j : Nat) : Int := decode (word x j)

/-- A large gap suffices directly. At a tight gap, guard keys l and h
lie strictly outside the permitted perturbations. The closest admissible
keys can be at most h-1 for the competitor and at least l+1 for the
candidate. At an extreme, ±limit serves as an exterior sentinel. -/
def Protected (s : Limits) (early : Bool) (a b : Int) (l h : Nat) : Prop :=
  2 * (s.failure : Int) ≤ a - b ∨
    (decode l ≤ a - s.failure ∨ key l ≤ -(limit : Int)) ∧
    (b + s.failure ≤ decode h ∨ (limit : Int) ≤ key h) ∧
    key h - 1 ≤ key l + 1 ∧ (early = true → key h - 1 < key l + 1)

instance (s : Limits) (early : Bool) (a b : Int) (l h : Nat) :
    Decidable (Protected s early a b l h) := by
  unfold Protected
  infer_instance

/-- Lower bound on the winning gap, including strictness on the left
if all minimum-gap competitors are later, and a binary64 guard. -/
structure Bound (s : Limits) (early : Bool) (a b : Int) : Prop where
  gap : s.gap ≤ a - b
  left : early = true → s.earlier = false → (s.gap : Int) < a - b
  guard : ∃ l h, Protected s early a b l h

variable {s : Limits} {early : Bool} {a b c : Int}

theorem Bound.weaken (h : Bound s early a b) (hc : c ≤ b) : Bound s early a c := by
  obtain ⟨hg, he, l, u, hp⟩ := h
  refine ⟨by omega, fun h₁ h₂ => by have := he h₁ h₂; omega, l, u, ?_⟩
  rcases hp with large|⟨hl, hu, rest⟩
  · exact .inl (by omega)
  · exact .inr ⟨hl, hu.imp_left (fun _ => by omega), rest⟩

private theorem key_finite {w : Nat} (h : finite w) :
    -(limit : Int) < key w ∧ key w < limit := by
  have := h.2
  unfold key
  split <;> omega

/-- Integer gaps between keys rule out a closer finite score even if
the real-valued separation is less than twice the tolerance. -/
theorem Bound.binary (h : Bound s early a b) {u v : Nat} (hu : finite u) (hv : finite v)
    (ha : a - decode u < s.failure) (hb : decode v - b < s.failure) :
    decode v ≤ decode u ∧ (early = true → decode v < decode u) := by
  obtain ⟨l, k, large | ⟨hl, hk, cmp, strict⟩⟩ := h.guard
  · omega
  have lower : key l < key u := by
    rcases hl with hl|hl
    · exact (decode_lt_iff _ _).mp (by omega)
    · have := key_finite hu
      omega
  have upper : key v < key k := by
    rcases hk with hk|hk
    · exact (decode_lt_iff _ _).mp (by omega)
    · have := key_finite hv
      omega
  rw [decode_lt_iff, decode_le_iff]
  exact ⟨by omega, fun he => by have := strict he; omega⟩

/-- With denominator d the perturbed scores are integers in units of
2^(-1074)/d. This also handles a non-integral half-gap exactly. -/
theorem Bound.rational (h : Bound s early a b) {d e : Nat} (hd : 0 < d)
    (he : 2 * e + s.earlier.toNat ≤ d * s.gap) {u v : Int}
    (ha : d * a - u ≤ e) (hb : v - d * b ≤ e) :
    v ≤ u ∧ (early = true → v < u) := by
  have hg := Int.mul_le_mul_of_nonneg_left h.gap (Int.natCast_nonneg d)
  rw [Int.mul_sub, ← Int.natCast_mul] at hg
  refine ⟨by omega, fun earlyTie => ?_⟩
  cases ha' : s.earlier with
  | true => simp only [ha', Bool.toNat_true] at he; omega
  | false =>
    have hx := Int.mul_lt_mul_of_pos_left (h.left earlyTie ha') (by omega : 0 < (d : Int))
    rw [Int.mul_sub, ← Int.natCast_mul] at hx
    omega

/-- Four local competitor indices fit in the low four bytes. Optional
guard words for each competitor follow in 128-bit pairs. -/
private def segment (s : Limits) (early : Bool) (a : Int) (n x cert dir : Nat) : Bool :=
  let j := (cert >>> (8*dir)) % 256
  let b := value x j
  let l := word (cert >>> 32) (2*dir)
  let h := word (cert >>> 32) (2*dir+1)
  n == 0 || (accept n x j && decide ((s.gap : Int) ≤ a - b ∧
    (early = true → s.earlier = false → (s.gap : Int) < a - b) ∧ Protected s early a b l h))

private theorem segment_sound {n x cert dir : Nat} (ok : segment s early a n x cert dir = true)
    {i : Nat} (hi : i < n) : Bound s early a (value x i) := by
  simp only [segment, Bool.or_eq_true, beq_iff_eq, Bool.and_eq_true, decide_eq_true_eq] at ok
  obtain hz | ⟨hw, hg, he, hp⟩ := ok
  · omega
  exact Bound.weaken ⟨hg, he, _, _, hp⟩ (((accept_iff.mp hw).2 i hi).2.1)

def Separated (n : Nat) (s : Limits) (x p : Nat) : Prop :=
  ∀ i, i < n → i ≠ p → Bound s (decide (i < p)) (value x p) (value x i)

def separate (n : Nat) (s : Limits) (x p cert dir : Nat) : Bool :=
  segment s true (value x p) p x cert dir &&
  segment s false (value x p) (n-(p+1)) (x >>> (64*(p+1))) cert (dir+1)

private theorem value_suffix (x start i : Nat) :
    value (x >>> (64*start)) i = value x (start+i) := by
  rw [value, value, word, word, Nat.mul_add, Nat.shiftRight_add]

theorem separate_sound {n x p cert dir : Nat} (h : separate n s x p cert dir = true) :
    Separated n s x p := by
  obtain ⟨left, right⟩ := Bool.and_eq_true_iff.mp h
  intro i hi hne
  by_cases before : i < p
  · rw [decide_eq_true before]
    exact segment_sound left before
  · rw [decide_eq_false before]
    have h := segment_sound right (i := i - (p+1)) (by omega)
    rw [value_suffix, show p+1+(i-(p+1)) = i by omega] at h
    exact h

def Covered (n : Nat) (s : Limits) (path : Path) (xs : List Row) : Prop :=
  ∀ r ∈ xs, Separated n s (path.scores r) (path.pick r)

structure Bands (n : Nat) (sa sb : Limits) (xs : List Row) : Prop where
  recode : Covered n sa .recode xs
  raw : Covered n sb .raw xs

def check (n : Nat) (sa sb : Limits) : List Row → List Nat → Bool
  | [], [] => true
  | r::rs, c::cs =>
    separate n sa r.recodeScores r.recode c 0 &&
    separate n sb r.rawScores r.raw c 2 && check n sa sb rs cs
  | _, _ => false

variable {n : Nat} {sa sb : Limits} {xs ys : List Row}

theorem check_sound {certs : List Nat} (h : check n sa sb xs certs = true) :
    Bands n sa sb xs := by
  induction xs generalizing certs with
  | nil => constructor <;> intro r hr <;> cases hr
  | cons r xs ih =>
    cases certs with
    | nil => simp [check] at h
    | cons c cs =>
      simp only [check, Bool.and_eq_true] at h
      have rest := ih h.2
      constructor
      · intro r' hr'
        rcases List.mem_cons.mp hr' with rfl|hr
        · exact separate_sound h.1.1
        · exact rest.recode _ hr
      · intro r' hr'
        rcases List.mem_cons.mp hr' with rfl|hr
        · exact separate_sound h.1.2
        · exact rest.raw _ hr

theorem Bands.append (a : Bands n sa sb xs) (b : Bands n sa sb ys) :
    Bands n sa sb (xs ++ ys) := by
  constructor
  · exact fun r hr => (List.mem_append.mp hr).elim (a.recode r) (b.recode r)
  · exact fun r hr => (List.mem_append.mp hr).elim (a.raw r) (b.raw r)

end Quantization.Score.Margin
