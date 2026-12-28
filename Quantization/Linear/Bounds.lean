import Quantization.Linear.Kernel

/-!
# A sufficient certificate independent of the weight values

The bound on `raw - bz * row` is for the actual difference, not the
sum of the two worst-case magnitudes. This matters even for byte inputs.
No safety claim depends on a random sample of activations.
-/

namespace Quantization.Linear

/-- Inclusive endpoints. -/
structure Band where
  lo : Int
  hi : Int
  deriving Repr, DecidableEq

def Band.has (r : Band) (x : Int) : Prop := r.lo ≤ x ∧ x ≤ r.hi
def Band.inside (r : Band) (c : Code) : Prop := c.lo ≤ r.lo ∧ r.lo ≤ r.hi ∧ r.hi ≤ c.hi

instance (r : Band) (c : Code) : Decidable (r.inside c) := by
  unfold Band.inside
  infer_instance

/-- Covers both the uncentered and the centered code. -/
def Code.span (c : Code) (z : Band) : Nat :=
  max (max c.lo.natAbs c.hi.natAbs) (max (c.lo - z.hi).natAbs (c.hi - z.lo).natAbs)

theorem Code.span_pos (c : Code) (z : Band) : 0 < c.span z := by
  cases c <;> simp only [span, lo, hi] <;> omega

theorem Code.contains.span_raw {c : Code} {x : Int} (h : c.contains x) (z : Band) :
    x.natAbs ≤ c.span z := by
  unfold span
  have : x.natAbs ≤ max c.lo.natAbs c.hi.natAbs := by unfold contains at h; omega
  exact Nat.le_trans this (Nat.le_max_left _ _)

theorem Code.contains.span_center {c : Code} {x z : Int} {r : Band} (h : c.contains x) (hz : r.has z) :
    (x - z).natAbs ≤ c.span r := by
  unfold span
  apply Nat.le_trans _ (Nat.le_max_right _ _)
  unfold contains at h
  unfold Band.has at hz
  omega

theorem Band.inside.contains {z : Int} {r : Band} {c : Code} (h : r.inside c) (hz : r.has z) :
    c.contains z := by
  unfold inside has Code.contains at *
  omega

/-- The certificate covers any batch size, including dynamic row counts. -/
structure Shape where
  a : Code
  b : Code
  k : Nat
  n : Nat
  az : Band
  bz : Band
  bias : Band
  deriving Repr, DecidableEq

def Shape.limit (s : Shape) : Nat := s.k * s.a.span s.az * s.b.span s.bz

def Shape.Safe (s : Shape) : Prop :=
  0 < s.k ∧ 0 < s.n ∧ s.az.inside s.a ∧ s.bz.inside s.b ∧ s.bias.lo ≤ s.bias.hi ∧
  s.limit < 2147483648 ∧ -2147483648 ≤ s.bias.lo - s.limit ∧ s.bias.hi + s.limit < 2147483648

instance (s : Shape) : Decidable s.Safe := by
  unfold Shape.Safe
  infer_instance

def Shape.covers (s : Shape) (p : Params) : Prop :=
  p.a = s.a ∧ p.b = s.b ∧ s.az.has p.az ∧ s.bz.has p.bz ∧ s.bias.has p.bias

def Typed (p : Params) (xs : List Lane) : Prop :=
  ∀ t ∈ xs, p.a.contains t.1 ∧ p.b.contains t.2

/-- Every arithmetic stage of the widened dot, the packing step, and the
    compensated kernel. Bias is applied once, after reducing the K axis. -/
structure Stages32 (p : Params) (xs : List Lane) : Prop where
  inputSum : Fits32 (row xs)
  weightSum : Fits32 (col xs)
  scaledLength : Fits32 (xs.length * p.bz)
  packed : Fits32 (centeredCol p xs)
  uncentered : Fits32 (raw xs)
  rowTerm : Fits32 (p.bz * row xs)
  colTerm : Fits32 (p.az * centeredCol p xs)
  afterRow : Fits32 (adjusted p xs)
  beforeBias : Fits32 (dot p xs)
  constant : Fits32 p.bias
  fused : Fits32 (foldedBias p xs)
  output : Fits32 (reference p xs)

def AllPartials (p : Params) (xs : List Lane) : Prop :=
  ∀ ys, Portion ys xs → Stages32 p ys

theorem AllPartials.products {p : Params} {xs : List Lane} (h : AllPartials p xs)
    {t : Lane} (ht : t ∈ xs) :
    Fits32 (t.1 * t.2) ∧ Fits32 ((t.1 - p.az) * (t.2 - p.bz)) := by
  obtain ⟨l, r, rfl⟩ := List.mem_iff_append.mp ht
  have hs := h [t] ⟨l ++ r, (List.perm_middle (a := t) (l₁ := l) (l₂ := r)).symm⟩
  simpa only [raw, dot, List.map_cons, List.map_nil, List.sum_singleton] using
    And.intro hs.uncentered hs.beforeBias

theorem sum_bound {α : Type} {xs : List α} {k m : Nat} (f : α → Int)
    (hlen : xs.length ≤ k) (h : ∀ t ∈ xs, (f t).natAbs ≤ m) :
    (xs.map f).sum.natAbs ≤ k * m := by
  apply Nat.le_trans _ (Nat.mul_le_mul_right m hlen)
  clear hlen
  induction xs with
  | nil => simp
  | cons x xs ih =>
    rw [List.map_cons, List.sum_cons, List.length_cons, Nat.succ_mul, Nat.add_comm]
    exact Nat.le_trans (Int.natAbs_add_le _ _)
      (Nat.add_le_add (h _ (by simp)) (ih fun t ht => h t (by simp [ht])))

theorem mul_bound {x y : Int} {a b : Nat} (hx : x.natAbs ≤ a) (hy : y.natAbs ≤ b) :
    (x * y).natAbs ≤ a * b := by
  rw [Int.natAbs_mul]
  exact Nat.mul_le_mul hx hy

theorem Shape.Safe.fits {s : Shape} (h : s.Safe) {v : Int} (hv : v.natAbs ≤ s.limit) :
    Fits32 v := by
  have := h.2.2.2.2.2.1
  unfold Fits32
  omega

theorem Shape.Safe.with_bias {s : Shape} (h : s.Safe) {v b : Int} (hb : s.bias.has b)
    (hv : v.natAbs ≤ s.limit) : Fits32 (b + v) := by
  have ⟨_, hl, hu⟩ := h.2.2.2.2.2
  unfold Band.has at hb
  unfold Fits32
  omega

theorem Shape.dot_bound {s : Shape} {p : Params} {xs : List Lane}
    (hc : s.covers p) (ht : Typed p xs) (hn : xs.length ≤ s.k) :
    (dot p xs).natAbs ≤ s.limit := by
  rw [Typed, hc.1, hc.2.1] at ht
  rw [limit, Nat.mul_assoc]
  exact sum_bound _ hn fun t hm =>
    mul_bound ((ht t hm).1.span_center hc.2.2.1) ((ht t hm).2.span_center hc.2.2.2.1)

theorem Shape.output_bounds {s : Shape} {p : Params} {xs : List Lane}
    (hc : s.covers p) (ht : Typed p xs) (hn : xs.length ≤ s.k) :
    s.bias.lo - s.limit ≤ reference p xs ∧ reference p xs ≤ s.bias.hi + s.limit := by
  have b := hc.2.2.2.2
  have a := dot_bound hc ht hn
  unfold Band.has at b
  unfold reference
  omega

theorem Shape.Safe.stages {s : Shape} {p : Params} {xs : List Lane}
    (h : s.Safe) (hc : s.covers p) (ht : Typed p xs) (hn : xs.length ≤ s.k) :
    Stages32 p xs := by
  have acc := dot_bound hc ht hn
  obtain ⟨ha, hb, haz, hbz, hbi⟩ := hc
  rw [Typed, ha, hb] at ht
  have az := (h.2.2.1.contains haz).span_raw s.az
  have bz := (h.2.2.2.1.contains hbz).span_raw s.bz
  have ra : (row xs).natAbs ≤ s.k * s.a.span s.az :=
    sum_bound Prod.fst hn fun t hm => (ht t hm).1.span_raw _
  have rb : (col xs).natAbs ≤ s.k * s.b.span s.bz :=
    sum_bound Prod.snd hn fun t hm => (ht t hm).2.span_raw _
  have rc : (centeredCol p xs).natAbs ≤ s.k * s.b.span s.bz := by
    rw [centeredCol_eq]
    exact sum_bound _ hn fun t hm => (ht t hm).2.span_center hbz
  have row_le : s.k * s.a.span s.az ≤ s.limit :=
    Nat.le_mul_of_pos_right _ (Code.span_pos _ _)
  have col_le : s.k * s.b.span s.bz ≤ s.limit := by
    rw [limit, Nat.mul_right_comm]
    exact Nat.le_mul_of_pos_right _ (Code.span_pos _ _)
  have fix : (p.az * centeredCol p xs).natAbs ≤ s.limit := by
    rw [limit, Nat.mul_comm s.k, Nat.mul_assoc]
    exact mul_bound az rc
  refine ⟨h.fits (Nat.le_trans ra row_le), h.fits (Nat.le_trans rb col_le),
    h.fits (Nat.le_trans (mul_bound (by simpa using hn : (xs.length : Int).natAbs ≤ s.k) bz) col_le),
    h.fits (Nat.le_trans rc col_le), h.fits ?_, h.fits ?_, h.fits fix, h.fits ?_,
    h.fits acc, ?_, ?_, ?_⟩
  · rw [limit, Nat.mul_assoc]
    exact sum_bound _ hn fun t hm => mul_bound ((ht t hm).1.span_raw _) ((ht t hm).2.span_raw _)
  · rw [Int.mul_comm]
    exact mul_bound ra bz
  · rw [adjusted_eq, limit, Nat.mul_assoc]
    exact sum_bound _ hn fun t hm => mul_bound ((ht t hm).1.span_raw _) ((ht t hm).2.span_center hbz)
  · simpa using h.with_bias (v := 0) hbi (by simp)
  · rw [foldedBias, Int.sub_eq_add_neg]
    exact h.with_bias hbi (by rwa [Int.natAbs_neg])
  · rw [reference, Int.add_comm]
    exact h.with_bias hbi acc

theorem Shape.Safe.partials {s : Shape} {p : Params} {xs : List Lane}
    (h : s.Safe) (hc : s.covers p) (ht : Typed p xs) (hn : xs.length ≤ s.k) :
    AllPartials p xs := by
  rintro ys ⟨rest, hp⟩
  apply h.stages hc
  · exact fun t hm => ht t (hp.mem_iff.mp (List.mem_append_left _ hm))
  · have := hp.length_eq
    rw [List.length_append] at this
    omega

/-- The data-independent gate establishes both the signed observable
    result and absence of wrap in every partial of every legal schedule. -/
theorem Shape.Safe.correct {s : Shape} {p : Params} {xs : List Lane}
    (h : s.Safe) (hc : s.covers p) (ht : Typed p xs) (hn : xs.length ≤ s.k)
    {blocks : List (List Lane)} (hp : blocks.flatten.Perm xs) :
    AllPartials p xs ∧ (kernel p blocks (w32 (centeredCol p xs))).toInt = reference p xs :=
  ⟨h.partials hc ht hn, kernel_exact p hp (h.stages hc ht hn).output⟩

end Quantization.Linear
