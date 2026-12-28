import Quantization.Assignment

/-!
# Minimum-cost pairing without a parity split

A perfect matching on K rows uses every row exactly once. Every odd set
of vertices has at least one matched edge leaving it. A nonnegative price
on such cuts strengthens the vertex-potential lower bound. A matching that
attains this bound is optimal, regardless of how the certificate was found.
-/

namespace Quantization.Assignment.Matching

abbrev Edge := Nat × Nat
abbrev Pairs := List Edge

def endpoints (p : Pairs) : List Nat := p.flatMap fun e => [e.1, e.2]

def Perfect (k : Nat) (p : Pairs) : Prop :=
  (endpoints p).Perm (List.range k)

def total (c : Cost) (p : Pairs) : Int := (p.map fun e => (c e.1 e.2 : Int)).sum

def Optimal (k : Nat) (c : Cost) (p : Pairs) : Prop :=
  Perfect k p ∧ ∀ q, Perfect k q → total c p ≤ total c q

variable {k : Nat} {p q : Pairs}

theorem Perfect.edge (hp : Perfect k p) {e : Edge} (he : e ∈ p) :
    e.1 < k ∧ e.2 < k ∧ e.1 ≠ e.2 := by
  have hm (i : Nat) (hi : i ∈ [e.1, e.2]) : i < k :=
    List.mem_range.mp (hp.mem_iff.mp (List.mem_flatMap.mpr ⟨e, he, hi⟩))
  have hn := hp.nodup_iff.mpr List.nodup_range
  have pair := (List.pairwise_flatMap.mp hn).1 e he
  exact ⟨hm e.1 (by simp), hm e.2 (by simp), by simpa using pair⟩

structure Cut where
  price : Nat
  members : Array Bool

def Cut.has (s : Cut) (i : Nat) : Bool := s.members.getD i false
def Cut.cross (s : Cut) (e : Edge) : Bool := s.has e.1 ^^ s.has e.2
def Cut.charge (s : Cut) (e : Edge) : Int := if s.cross e then s.price else 0

def Cut.Odd (s : Cut) (k : Nat) : Prop := (List.range k).countP s.has % 2 = 1

/-- Each edge contributes 0, 1 or 2 endpoints in a set, and contributes
one exactly when it crosses that cut. -/
theorem crossing_parity (s : Cut) (p : Pairs) :
    p.countP s.cross % 2 = (endpoints p).countP s.has % 2 := by
  induction p with
  | nil => rfl
  | cons e p ih =>
    change _ = (e.1 :: e.2 :: endpoints p).countP s.has % 2
    rw [List.countP_cons, List.countP_cons, List.countP_cons]
    simp only [Cut.cross] at *
    by_cases h₁ : s.has e.1 <;> by_cases h₂ : s.has e.2 <;> simp [h₁, h₂] <;> omega

theorem Perfect.crosses_odd (hp : Perfect k p) {s : Cut} (ho : s.Odd k) :
    1 ≤ p.countP s.cross := by
  have h := crossing_parity s p
  rw [hp.countP_eq, ho] at h
  omega

private theorem charge_eq (s : Cut) (p : Pairs) :
    (p.map s.charge).sum = (p.countP s.cross : Int) * s.price := by
  induction p with
  | nil => simp
  | cons e p ih =>
    rw [List.map_cons, List.sum_cons, ih, List.countP_cons]
    unfold Cut.charge
    split <;> simp [Int.add_mul, Int.add_comm]

def bound (y : Nat → Int) (cuts : List Cut) (e : Edge) : Int :=
  y e.1 + y e.2 + (cuts.map fun s => s.charge e).sum

def dual (k : Nat) (y : Nat → Int) (cuts : List Cut) : Int :=
  ((List.range k).map y).sum + (cuts.map fun s => (s.price : Int)).sum

/-- `d` clears denominators. Ordinary half-integral certificates use d = 2. -/
def Feasible (k d : Nat) (c : Cost) (y : Nat → Int) (cuts : List Cut) : Prop :=
  (∀ s ∈ cuts, s.Odd k) ∧ ∀ i, i < k → ∀ j, j < k → i ≠ j →
    bound y cuts (i, j) ≤ (d : Int) * c i j

private theorem sum_incident (p : Pairs) (y : Nat → Int) :
    (p.map fun e => y e.1 + y e.2).sum = ((endpoints p).map y).sum := by
  induction p with
  | nil => rfl
  | cons e p ih =>
    change _ = ((e.1 :: e.2 :: endpoints p).map y).sum
    simp only [List.map_cons, List.sum_cons, ih, Int.add_assoc]

private theorem sum_charges (p : Pairs) (cuts : List Cut) :
    (p.map fun e => (cuts.map fun s => s.charge e).sum).sum =
    (cuts.map fun s => (p.map s.charge).sum).sum := by
  induction cuts with
  | nil =>
    induction p with
    | nil => rfl
    | cons e p ih =>
      simp only [List.map_cons, List.sum_cons, List.map_nil, List.sum_nil] at *
      omega
  | cons s cuts ih =>
    simp only [List.map_cons, List.sum_cons]
    rw [sum_map_add, ih]

variable {d : Nat} {c : Cost} {y : Nat → Int} {cuts : List Cut}

theorem Feasible.lower_bound (hf : Feasible k d c y cuts) (hp : Perfect k p) :
    dual k y cuts ≤ (d : Int) * total c p := by
  have hcuts : (cuts.map fun s => (s.price : Int)).sum ≤
      (cuts.map fun s => (p.map s.charge).sum).sum := by
    apply sum_map_le
    intro s hs
    rw [charge_eq]
    have hh := hp.crosses_odd (hf.1 s hs)
    have hm := Int.mul_le_mul_of_nonneg_right (a := 1) (b := (p.countP s.cross : Int))
      (c := s.price) (by omega) (by omega)
    simpa using hm
  calc
    dual k y cuts ≤ (p.map (bound y cuts)).sum := by
      unfold dual bound
      rw [sum_map_add, sum_incident, Linear.sum_perm (hp.map y), sum_charges]
      exact Int.add_le_add_left hcuts _
    _ ≤ (p.map fun e => (d : Int) * c e.1 e.2).sum := by
      apply sum_map_le
      intro e he
      obtain ⟨hi, hj, hne⟩ := hp.edge he
      exact hf.2 _ hi _ hj hne
    _ = (d : Int) * total c p := by
      clear hp hcuts
      induction p with
      | nil => simp [total]
      | cons e p ih => simp only [total, List.map_cons, List.sum_cons, Int.mul_add] at *; rw [ih]

/-- Global minimum over *all* perfect matchings on the K original rows. -/
theorem optimal_of_certificate (hp : Perfect k p) (hd : 0 < d)
    (hf : Feasible k d c y cuts) (he : dual k y cuts = (d : Int) * total c p) :
    Optimal k c p := by
  refine ⟨hp, fun q hq => ?_⟩
  apply Int.le_of_mul_le_mul_left (a := d) _ (by omega)
  rw [← he]
  exact hf.lower_bound hq

/-! ## Compiled checker for signed byte matrices -/

structure Certificate where
  pairs : Pairs
  scale : Nat
  vertex : Array Int
  cuts : List Cut

def Certificate.potential (s : Certificate) (i : Nat) : Int := s.vertex.getD i 0

def Shape (w : ByteArray) (k n : Nat) (s : Certificate) : Prop :=
  0 < k ∧ 0 < n ∧ 0 < s.scale ∧ w.size = k*n ∧ s.vertex.size = k ∧
    s.cuts.all (fun t => t.members.size == k) = true

instance (w : ByteArray) (k n : Nat) (s : Certificate) : Decidable (Shape w k n s) := by
  unfold Shape
  infer_instance

private theorem bound_swap (y : Nat → Int) (cuts : List Cut) (i j : Nat) :
    bound y cuts (i, j) = bound y cuts (j, i) := by
  have he (s : Cut) : s.charge (i, j) = s.charge (j, i) := by
    simp only [Cut.charge, Cut.cross, Bool.xor_comm (s.has i)]
    rfl
  simp only [bound, he, Int.add_comm (y i) (y j)]

theorem pairCost_swap (w : ByteArray) (n i j : Nat) :
    pairCost w n i j = pairCost w n j i := by
  unfold pairCost
  apply List.countP_congr
  intro t _
  simp only [decide_eq_true_eq, Int.add_comm (weight w n i t)]

private def checkBounds (w : ByteArray) (k n d : Nat) (y : Nat → Int) (cuts : List Cut) : Bool :=
  (List.range k).all fun i => (List.range i).all fun j =>
    let z := bound y cuts (i, j)
    decide (z ≤ 0) || decide (z ≤ (d : Int) * pairEdge w n i j)

private theorem checkBounds_iff (w : ByteArray) (k n d : Nat) (y : Nat → Int) (cuts : List Cut) :
    checkBounds w k n d y cuts = true ↔
    ∀ i, i < k → ∀ j, j < k → i ≠ j →
      bound y cuts (i, j) ≤ (d : Int) * pairCost w n i j := by
  simp only [checkBounds, List.all_eq_true, List.mem_range, Bool.or_eq_true, decide_eq_true_eq,
    pairEdge_eq]
  constructor
  · intro h i hi j hj hn
    have checked (a b : Nat) (ha : a < k) (hb : b < a) :
        bound y cuts (a, b) ≤ (d : Int) * pairCost w n a b := by
      rcases h a ha b hb with h' | h'
      · exact Int.le_trans h' (Int.mul_nonneg (by omega) (by omega))
      · exact h'
    by_cases hji : j < i
    · exact checked i j hi hji
    · rw [bound_swap, pairCost_swap]
      exact checked j i hj (by omega)
  · intro h i hi j hj
    exact Or.inr (h i hi j (by omega) (by omega))

/-- Check the matching, odd cuts and equality of objectives, then inspect
one triangle of the cost matrix. Nonpositive bounds require no byte reads. -/
def accept (w : ByteArray) (k n : Nat) (s : Certificate) : Bool :=
  decide (Shape w k n s) &&
  ((endpoints s.pairs).isPerm (List.range k) &&
  ((dual k s.potential s.cuts == (s.scale : Int) * total (pairEdge w n) s.pairs) &&
  ((s.cuts.all fun t => (List.range k).countP t.has % 2 == 1) &&
    checkBounds w k n s.scale s.potential s.cuts)))

variable {w : ByteArray} {n : Nat} {s : Certificate}

theorem accept_iff :
    accept w k n s = true ↔
      Shape w k n s ∧ Perfect k s.pairs ∧
      dual k s.potential s.cuts = (s.scale : Int) * total (pairCost w n) s.pairs ∧
      Feasible k s.scale (pairCost w n) s.potential s.cuts := by
  simp only [accept, Bool.and_eq_true, decide_eq_true_eq, List.isPerm_iff, beq_iff_eq,
    List.all_eq_true, checkBounds_iff, pairEdge_eq, Perfect, Feasible, Cut.Odd]

theorem accept_optimal (h : accept w k n s = true) :
    Optimal k (pairCost w n) s.pairs := by
  obtain ⟨hs, hp, he, hf⟩ := accept_iff.mp h
  exact optimal_of_certificate hp hs.2.2.1 hf he

/-- Applying the same accepted order to both operands preserves the exact
centered dot product, including the zero-point terms and the bias. -/
theorem accept_reference (h : accept w k n s = true) (a : Linear.Params)
    (lane : Nat → Linear.Lane) :
    Linear.reference a ((endpoints s.pairs).map lane) =
    Linear.reference a ((List.range k).map lane) := by
  exact Linear.reference_perm a ((accept_optimal h).1.map lane)

/-- A general optimum cannot be worse than any even/odd pairing, including
the unreordered baseline. -/
theorem accept_le_split {m : Nat} (h : accept w (2*m) n s = true) {π : Nat → Nat}
    (hp : Permutation m π) :
    total (pairCost w n) s.pairs ≤ Assignment.total m (corrections w n) π := by
  let split := (List.range m).map fun i => (2*i, 2*π i + 1)
  have hs : Perfect (2*m) split := by
    unfold Perfect endpoints split
    rw [List.flatMap_map]
    exact hp.order_perm
  have he := (accept_optimal h).2 split hs
  simpa only [total, split, List.map_map, Function.comp_def, Assignment.total, corrections] using he

/-! ## Minimizing the number of nonzero residual entries -/

/-- For rows x, y and column t, the repair subtracts the two residuals from
the corresponding weights before the primary pair instruction. -/
abbrev Residual := Nat → Nat → Nat → Int × Int

def SafeBase (w : ByteArray) (n : Nat) (r : Residual) (p : Pairs) : Prop :=
  ∀ e ∈ p, ∀ t, t < n →
    Pair.Safe (weight w n e.1 t - (r e.1 e.2 t).1) (weight w n e.2 t - (r e.1 e.2 t).2)

def support (n : Nat) (r : Residual) : Cost := fun x y =>
  (List.range n).countP (fun t => decide ((r x y t).1 ≠ 0)) +
  (List.range n).countP (fun t => decide ((r x y t).2 ≠ 0))

def sparseResidual (w : ByteArray) (n : Nat) : Residual := fun x y t =>
  (0, Pair.excess (weight w n x t) (weight w n y t))

theorem sparse_safe (w : ByteArray) (n : Nat) (p : Pairs) : SafeBase w n (sparseResidual w n) p := by
  intro e _ t _
  have hs := Pair.repair_range (weight_s8 w n e.1 t) (weight_s8 w n e.2 t)
  simpa only [sparseResidual, Int.sub_zero] using hs.2.2.1

theorem support_sparse (w : ByteArray) (n : Nat) :
    support n (sparseResidual w n) = pairCost w n := by
  funext x y
  have hz : (List.range n).countP (fun t => decide (((sparseResidual w n) x y t).1 ≠ 0)) = 0 := by
    simp [sparseResidual]
  rw [support, hz, Nat.zero_add, pairCost_excess]
  rfl

private theorem cover_count (xs : List Nat) (hit a b : Nat → Bool)
    (h : ∀ t ∈ xs, hit t → a t ∨ b t) :
    xs.countP hit ≤ xs.countP a + xs.countP b := by
  induction xs with
  | nil => simp
  | cons t ts ih =>
    rw [List.forall_mem_cons] at h
    have ht := h.1
    have hs := ih h.2
    simp only [List.countP_cons]
    by_cases hh : hit t
    · rcases ht hh with ha | hb
      · simp only [hh, ha, ↓reduceIte]; omega
      · simp only [hh, hb, ↓reduceIte]; omega
    · rw [ite_eq_right hh]; omega

theorem SafeBase.support_lower {r : Residual} (hr : SafeBase w n r p) :
    total (pairCost w n) p ≤ total (support n r) p := by
  apply sum_map_le
  intro e he
  apply Int.ofNat_le.mpr
  apply cover_count
  intro t ht
  have hs := hr e he t (List.mem_range.mp ht)
  unfold Pair.Safe at hs
  simp only [decide_eq_true_eq]
  omega

/-- Minimality over every row matching and every per-entry additive
residual whose primary pair is safe. Both lanes may change in the rival
repair. No signed-byte restriction on the rival residuals is needed. -/
theorem accept_sparse_minimum (h : accept w k n s = true) (hq : Perfect k q)
    {r : Residual} (hr : SafeBase w n r q) :
    total (support n (sparseResidual w n)) s.pairs ≤ total (support n r) q := by
  rw [support_sparse]
  exact Int.le_trans ((accept_optimal h).2 q hq) hr.support_lower

/-! ## Shared orders across projections -/

/-- Two column blocks occupy the left and right parts of the same
row-major matrix. These hypotheses describe the byte extraction boundary. -/
structure Joined (k a b : Nat) (left right both : ByteArray) : Prop where
  leftSize : left.size = k*a
  rightSize : right.size = k*b
  bothSize : both.size = k*(a+b)
  first : ∀ i < k, ∀ j < a, weight both (a+b) i j = weight left a i j
  second : ∀ i < k, ∀ j < b, weight both (a+b) i (a+j) = weight right b i j

variable {a b : Nat} {left right both : ByteArray}

theorem Joined.pair (h : Joined k a b left right both) {x y : Nat} (hx : x < k) (hy : y < k) :
    pairCost both (a+b) x y = pairCost left a x y + pairCost right b x y := by
  unfold pairCost
  rw [List.range_add, List.countP_append, List.countP_map]
  congr 1
  · apply List.countP_congr
    intro t ht
    rw [h.first x hx t (List.mem_range.mp ht), h.first y hy t (List.mem_range.mp ht)]
  · apply List.countP_congr
    intro t ht
    simp only [Function.comp_apply, h.second x hx t (List.mem_range.mp ht),
      h.second y hy t (List.mem_range.mp ht)]

theorem Joined.total_eq (h : Joined k a b left right both) (hp : Perfect k p) :
    total (pairCost both (a+b)) p = total (pairCost left a) p + total (pairCost right b) p := by
  unfold total
  rw [← sum_map_add]
  apply congrArg List.sum
  apply List.map_congr_left
  intro e he
  have ⟨hx, hy, _⟩ := hp.edge he
  rw [h.pair hx hy, Int.natCast_add]

/-- A single shared row order optimizes the sum of the query, key and
value costs when the three matrices were joined along their output axis. -/
theorem accept_qkv_minimum {c : Nat} {value joined : ByteArray}
    (h : accept joined k (a+b+c) s = true)
    (hqk : Joined k a b left right both) (hall : Joined k (a+b) c both value joined)
    (hq : Perfect k q) :
    total (pairCost left a) s.pairs + total (pairCost right b) s.pairs +
      total (pairCost value c) s.pairs ≤
    total (pairCost left a) q + total (pairCost right b) q + total (pairCost value c) q := by
  have ho := accept_optimal h
  have he := ho.2 q hq
  rw [hall.total_eq ho.1, hall.total_eq hq, hqk.total_eq ho.1, hqk.total_eq hq] at he
  exact he

end Quantization.Assignment.Matching
