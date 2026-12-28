import Quantization.Pair.OrderGather

/-!
# Sparse movement certificates for independent kernel replay

Missing rows have zero vertex price and belong to no priced cut.
Support is a union of original pairs. Checking its internal edges
suffices when each supported endpoint costs at most D against an
unsupported endpoint. For a more expensive endpoint we directly
rule out every legal partner outside the support.
-/

namespace Quantization.Order.SIMD

open Assignment Assignment.Matching

abbrev Odd := Nat × List Nat

structure Sparse where
  scale : Nat
  pairs : List Nat
  prices : List (Nat × Int)
  cuts : List Odd

namespace Sparse

def active (s : Sparse) := s.pairs.flatMap fun i => [2*i, 2*i+1]
def y (s : Sparse) (i : Nat) := (s.prices.lookup i).getD 0
def price (s : Sparse) (i j : Nat) : Int :=
  s.y i + s.y j + (s.cuts.map fun c =>
    if c.2.contains i ^^ c.2.contains j then (c.1 : Int) else 0).sum

def upper (s : Sparse) (i : Nat) : Int :=
  s.y i + (s.cuts.map fun c => if c.2.contains i then (c.1 : Int) else 0).sum

def objective (s : Sparse) : Int :=
  (s.active.map s.y).sum + (s.cuts.map fun c => (c.1 : Int)).sum

def cut (s : Sparse) (m : Nat) (c : Odd) : Cut :=
  ⟨c.1, (Array.range (2*m)).map fun i => s.active.contains i && c.2.contains i⟩

def dense (s : Sparse) (m : Nat) : Dual.Certificate :=
  ⟨s.scale, (Array.range (2*m)).map fun i => if i ∈ s.active then s.y i else 0,
   s.cuts.map (s.cut m)⟩

variable {s : Sparse} {m n i j : Nat} {rows : Nat → Nat}

private theorem contains (s : Sparse) (i : Nat) : i ∈ s.active ↔ i/2 ∈ s.pairs := by
  simp only [active, List.mem_flatMap, List.mem_cons, List.not_mem_nil, or_false]
  constructor
  · rintro ⟨k, hk, eq⟩
    rwa [show i/2 = k by omega]
  · exact fun h => ⟨_, h, by omega⟩

private theorem dense_y (s : Sparse) (hi : i < 2*m) :
    (s.dense m).y i = if i ∈ s.active then s.y i else 0 := by
  simp [dense, Dual.Certificate.y, Array.getD_eq_getD_getElem?, hi]

private theorem dense_has (s : Sparse) (c : Odd) (hi : i < 2*m) :
    (s.cut m c).has i = (s.active.contains i && c.2.contains i) := by
  simp [cut, Cut.has, Array.getD_eq_getD_getElem?, hi]

private theorem dense_price (hi : i < 2*m) (hj : j < 2*m) (ai : i ∈ s.active) (aj : j ∈ s.active) :
    (s.dense m).price i j = s.price i j := by
  have first := s.dense_y hi
  have second := s.dense_y hj
  rw [Dual.Certificate.price, bound, first, second, ite_eq_left ai, ite_eq_left aj]
  simp only [price, show (s.dense m).cuts = s.cuts.map (s.cut m) from rfl, List.map_map,
    Function.comp_def, Cut.charge, Cut.cross, dense_has _ _ hi, dense_has _ _ hj,
    List.contains_iff_mem.mpr ai, List.contains_iff_mem.mpr aj, Bool.true_and]
  rfl

private theorem outside (hi : i < 2*m) (hj : j < 2*m) (aj : j ∉ s.active) :
    (s.dense m).price i j = if i ∈ s.active then s.upper i else 0 := by
  rw [Dual.Certificate.price, bound, s.dense_y hi, s.dense_y hj, ite_eq_right aj]
  have absent : s.active.contains j = false := by simp [aj]
  simp only [show (s.dense m).cuts = s.cuts.map (s.cut m) from rfl, List.map_map,
    Function.comp_def, Cut.charge, Cut.cross, dense_has _ _ hi, dense_has _ _ hj,
    absent, Bool.false_and, Bool.xor_false, Int.add_zero]
  by_cases ai : i ∈ s.active
  · rw [ite_eq_left ai, ite_eq_left ai]
    simp only [List.contains_iff_mem.mpr ai, Bool.true_and, upper]
    rfl
  · have off : s.active.contains i = false := by simp [ai]
    simp only [ite_eq_right ai, off, Bool.false_and, Bool.false_eq_true, ↓reduceIte]
    induction s.cuts <;> simp_all

def valid (s : Sparse) (m : Nat) : Prop :=
  s.active.Nodup ∧ ∀ i ∈ s.active, i < 2*m

private theorem exact_support (h : s.valid m) :
    ((List.range (2*m)).filter s.active.contains).Perm s.active := by
  apply (List.perm_ext_iff_of_nodup (List.Pairwise.filter _ List.nodup_range) h.1).mpr
  intro u
  simp only [List.mem_filter, List.mem_range, List.contains_iff_mem]
  exact ⟨And.right, fun hu => ⟨h.2 u hu, hu⟩⟩

private theorem odd (h : s.valid m) (c : Odd) (hc : s.active.countP c.2.contains % 2 = 1) :
    (s.cut m c).Odd (2*m) := by
  rw [← List.Perm.countP_eq _ (exact_support h), List.countP_filter] at hc
  unfold Cut.Odd
  refine Eq.trans (congrArg (· % 2) (List.countP_congr ?_)) hc
  intro i hi
  rw [dense_has s c (List.mem_range.mp hi), Bool.and_comm]

theorem value_eq (h : s.valid m) : (s.dense m).value m = s.objective := by
  have sum : ((List.range (2*m)).map (s.dense m).y).sum = (s.active.map s.y).sum := by
    rw [← Linear.sum_perm ((exact_support h).map s.y)]
    suffices all : ∀ xs : List Nat, (∀ i ∈ xs, i < 2*m) →
        (xs.map (s.dense m).y).sum = ((xs.filter s.active.contains).map s.y).sum from
      all _ (fun _ hi => List.mem_range.mp hi)
    intro xs
    induction xs with
    | nil => simp
    | cons a xs ih =>
      intro small
      rw [List.map_cons, List.sum_cons, s.dense_y (small a (by simp)),
        ih (fun i hi => small i (List.mem_cons_of_mem _ hi)), List.filter_cons]
      by_cases ha : a ∈ s.active <;> simp [ha]
  rw [Dual.Certificate.value, Matching.dual, sum, objective,
    show (s.dense m).cuts = s.cuts.map (s.cut m) from rfl, List.map_map]
  rfl

def check (s : Sparse) (m n : Nat) (rows : Nat → Nat) : Bool :=
  decide s.active.Nodup && s.active.all (fun i => decide (i < 2*m)) &&
  s.cuts.all (fun c => s.active.countP c.2.contains % 2 == 1) &&
  s.active.all fun i =>
    (decide (s.upper i ≤ (s.scale : Int)) || (List.range (2*m)).all fun j =>
      s.active.contains j || !compatible n (rows i) (rows j)) &&
    s.active.all fun j => i == j || decide (s.price i j ≤ Dual.fee s.scale i j) ||
      !compatible n (rows i) (rows j)

private theorem upper_outside (hi : i < 2*m) (hj : j < 2*m) (aj : j ∉ s.active)
    (safe : SafeAt (unpack m n rows) n i j)
    (bound : ∀ v ∈ s.active, s.upper v ≤ (s.scale : Int) ∨
      ∀ u < 2*m, u ∈ s.active ∨ compatible n (rows v) (rows u) = false) :
    (s.dense m).price i j ≤ Dual.fee s.scale i j := by
  rw [outside hi hj aj]
  split
  · rename_i ai
    have diff : i/2 ≠ j/2 := fun e => aj ((s.contains _).mpr (e ▸ (s.contains _).mp ai))
    rw [Dual.fee, ite_eq_right diff]
    apply (bound i ai).resolve_right
    intro all
    have fail := (all j hj).resolve_left aj
    rw [(packed_safe hi hj).mpr safe] at fail
    contradiction
  · exact Int.natCast_nonneg _

theorem check_spec (h : s.check m n rows = true) :
    s.valid m ∧ Dual.Feasible (unpack m n rows) m n (s.dense m) := by
  simp only [check, Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq, beq_iff_eq,
    Bool.or_eq_true, Bool.not_eq_true', List.contains_iff_mem, List.mem_range] at h
  obtain ⟨⟨⟨nd, small⟩, odds⟩, edges⟩ := h
  have ok : s.valid m := ⟨nd, small⟩
  refine ⟨ok, ?_, fun i hi j hj ne clean => ?_⟩
  · intro c hc
    obtain ⟨a, ha, rfl⟩ := List.mem_map.mp hc
    exact odd ok a (odds a ha)
  · have bound : ∀ v ∈ s.active, s.upper v ≤ (s.scale : Int) ∨
        ∀ u < 2*m, u ∈ s.active ∨ compatible n (rows v) (rows u) = false :=
      fun v hv => (edges v hv).1
    by_cases aj : j ∈ s.active
    · by_cases ai : i ∈ s.active
      · rw [dense_price hi hj ai aj]
        have test := (edges i ai).2 j aj
        rw [(packed_safe hi hj).mpr clean] at test
        exact (test.resolve_right (by decide)).resolve_left ne
      · rw [Dual.Certificate.price_swap]
        simp only [Dual.fee, eq_comm (a := i/2)]
        refine upper_outside hj hi ai (rows := rows) (n := n) ?_ bound
        intro t ht
        simpa only [Pair.Safe, Int.add_comm] using clean t ht
    · exact upper_outside hi hj aj clean bound

end Sparse

open Pair

def row (chunks : List (List Nat)) (i : Nat) : Nat :=
  (chunks.getD (i/32) []).getD (i%32) 0

def bad (m n : Nat) (rows : Nat → Nat) : Nat :=
  count m fun i => if compatible n (rows (2*i)) (rows (2*i+1)) then 0 else 1

theorem bad_eq (m n : Nat) (rows : Nat → Nat) :
    bad m n rows = required (unpack m n rows) m n := by
  unfold bad required count
  apply congrArg List.sum
  apply List.map_congr_left
  intro i hi
  have := List.mem_range.mp hi
  have e := (packed_safe (n := n) (rows := rows) (m := m) (by omega : 2*i < 2*m)
    (by omega : 2*i+1 < 2*m)).trans (zero_iff ..).symm
  unfold identityBad
  split
  · rename_i h
    exact (ite_eq_left (e.mp h)).symm
  · rename_i h
    exact (ite_eq_right (mt e.mpr h)).symm

def checkLayout (m n : Nat) (chunks : List (List Nat)) (updates : List (Nat × Nat))
    (cost : Nat) : Bool :=
  let rows := row chunks
  let p := Table.lookup updates
  let q := Table.lookup (updates.map Prod.swap)
  decide (0 < m ∧ m ≤ 8192 ∧ 0 < n) &&
  Table.unique (updates.map Prod.fst) &&
  (updates.all fun e => decide (e.1 < 2*m ∧ e.2 < 2*m)) &&
  ((List.range (2*m)).all fun i =>
    decide (p i < 2*m ∧ q i < 2*m ∧ q (p i) = i ∧ p (q i) = i)) &&
  ((List.range m).all fun i => compatible n (rows (p (2*i))) (rows (p (2*i+1)))) &&
  (moved m p == cost)

def primal (m n : Nat) (chunks : List (List Nat)) (updates : List (Nat × Nat))
    (r opt : Nat) : Bool :=
  checkLayout m n chunks updates opt && (bad m n (row chunks) == r)

def verify (m n : Nat) (chunks : List (List Nat)) (updates : List (Nat × Nat))
    (r opt : Nat) (s : Sparse) : Bool :=
  primal m n chunks updates r opt && decide (0 < s.scale) &&
  (s.objective == (s.scale : Int) * opt) && s.check m n (row chunks)

/-- The concrete statement mentions the original signed matrix, the gather
and its movement cost. No assumption about the optimizer or dual certificate
enters the conclusion. -/
def Claim (m n : Nat) (chunks : List (List Nat)) (updates : List (Nat × Nat))
    (r opt : Nat) : Prop :=
  let w := unpack m n (row chunks)
  let p := gather updates
  (0 < m ∧ m ≤ 8192 ∧ 0 < n ∧ w.size = 2*m*n) ∧
  required w m n = r ∧ permutationBound w m n = (if r = 1 then 2 else r) ∧
  Permutation (2*m) p ∧ moved m p = opt ∧ Clean w m n p ∧
  ∀ z, U8 z → Dual.Exact w m n p z ∧
    ∀ q, Permutation (2*m) q → Dual.Exact w m n q z → opt ≤ moved m q

variable {m n r opt : Nat} {chunks : List (List Nat)} {updates : List (Nat × Nat)}

/-- The cost of a shared order may exceed the local optimum of a
single site. Its safety and movement still have an independent proof. -/
def Layout (m n : Nat) (chunks : List (List Nat)) (updates : List (Nat × Nat))
    (cost : Nat) : Prop :=
  admissible (unpack m n (row chunks)) m n (gather updates) = true ∧ moved m (gather updates) = cost

theorem assigned (h : checkLayout m n chunks updates opt = true) :
    Layout m n chunks updates opt := by
  simp only [checkLayout, Table.unique_iff, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true, List.mem_range,
    beq_iff_eq] at h
  obtain ⟨⟨⟨⟨⟨⟨hm, hk, hn⟩, nd⟩, bounds⟩, inverse⟩, chosen⟩, moves⟩ := h
  have same := Table.lookup_eq nd fun e he => by have := (bounds e he).2; omega
  rw [same] at inverse chosen moves
  let p := gather updates
  have hp : Permutation (2*m) p := Table.permutation inverse
  have clean : Clean (unpack m n (row chunks)) m n p :=
    fun i hi => (packed_safe (hp.lt (by omega : 2*i < 2*m))
      (hp.lt (by omega : 2*i+1 < 2*m))).mp (chosen i hi)
  exact ⟨admissible_iff.mpr ⟨⟨hm, hk, hn, unpack_size⟩, hp, clean⟩, moves⟩

private theorem claim_of (h : primal m n chunks updates r opt = true)
    (minimum : required (unpack m n (row chunks)) m n = r →
      ∀ q, Permutation (2*m) q → Clean (unpack m n (row chunks)) m n q → opt ≤ moved m q) :
    Claim m n chunks updates r opt := by
  simp only [primal, Bool.and_eq_true, beq_iff_eq, bad_eq] at h
  obtain ⟨ok, old⟩ := h
  obtain ⟨valid, moves⟩ := assigned ok
  obtain ⟨⟨hm, hk, hn, _⟩, hp, clean⟩ := admissible_iff.mp valid
  refine ⟨⟨hm, hk, hn, unpack_size⟩, old, ?_, hp, moves, clean, fun z hz =>
    ⟨(Dual.exact_iff hp hk hz).mpr clean, fun q pq ex =>
      minimum old q pq ((Dual.exact_iff pq hk hz).mp ex)⟩⟩
  simp only [permutationBound, old]

/-- Skip the matching dual when the elementary bound suffices. -/
theorem tight (h : primal m n chunks updates r opt = true)
    (eq : opt = if r = 1 then 2 else r) : Claim m n chunks updates r opt := by
  apply claim_of h
  intro old q pq clean
  rw [eq, ← old]
  exact permutation_lower clean pq

theorem verified {s : Sparse} (h : verify m n chunks updates r opt s = true) :
    Claim m n chunks updates r opt := by
  simp only [verify, Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq] at h
  obtain ⟨⟨⟨ok, pos⟩, objective⟩, feasible⟩ := h
  obtain ⟨support, lower⟩ := Sparse.check_spec feasible
  apply claim_of ok
  intro _ q pq clean
  apply Int.ofNat_le.mp
  apply Int.le_of_mul_le_mul_left (a := s.scale) _ (by omega)
  rw [← objective, ← Sparse.value_eq support]
  exact lower.lower clean pq

/-- An explicit counterexample to tightness. No permutation of this
matrix can pass the checker that insists on the elementary bound. -/
def Strict (m n : Nat) (chunks : List (List Nat)) (updates : List (Nat × Nat))
    (r opt : Nat) : Prop :=
  let w := unpack m n (row chunks)
  Claim m n chunks updates r opt ∧ permutationBound w m n < opt ∧
  ∀ q, accept w m n q = false

theorem strict (h : Claim m n chunks updates r opt) (gap : (if r = 1 then 2 else r) < opt) :
    Strict m n chunks updates r opt := by
  refine ⟨h, ?_, fun q => ?_⟩
  · rwa [h.2.2.1]
  · apply Bool.eq_false_iff.mpr
    intro ok
    obtain ⟨⟨_, hk, _, _⟩, perm, clean, eq⟩ := accept_iff.mp ok
    have hz : U8 0 := by decide
    have low := (h.2.2.2.2.2.2 0 hz).2 q perm ((Dual.exact_iff perm hk hz).mpr clean)
    rw [eq, h.2.2.1] at low
    exact Nat.not_le_of_gt gap low

def refute (m n : Nat) (chunks : List (List Nat)) (s : Sparse) : Bool :=
  decide (0 < m ∧ m ≤ 8192 ∧ 0 < n ∧ s.scale = 0 ∧ 0 < s.objective) &&
    s.check m n (row chunks)

/-- Failure for every gather and even a single fixed choice of zero point. -/
def Impossible (m n : Nat) (chunks : List (List Nat)) : Prop :=
  let w := unpack m n (row chunks)
  (0 < m ∧ m ≤ 8192 ∧ 0 < n ∧ w.size = 2*m*n) ∧
  ∀ q, Permutation (2*m) q → ¬ Clean w m n q ∧ ∀ z, U8 z → ¬ Dual.Exact w m n q z

theorem impossible {s : Sparse} (h : refute m n chunks s = true) : Impossible m n chunks := by
  simp only [refute, Bool.and_eq_true, decide_eq_true_eq] at h
  obtain ⟨⟨hm, hk, hn, zero, pos⟩, feasible⟩ := h
  obtain ⟨support, lower⟩ := Sparse.check_spec feasible
  refine ⟨⟨hm, hk, hn, unpack_size⟩, fun q pq => ?_⟩
  have fail : ¬ Clean (unpack m n (row chunks)) m n q := by
    intro clean
    have bound := lower.lower clean pq
    rw [Sparse.value_eq support, show (s.dense m).scale = 0 from zero,
      Int.natCast_zero, Int.zero_mul] at bound
    omega
  exact ⟨fail, fun _ hz ex => fail ((Dual.exact_iff pq hk hz).mp ex)⟩

/-- Give short hexadecimal literals to Lean's parser for wide matrices.
The first chunk encodes the first 512 signed bytes. -/
def assemble : List Nat → Nat
  | [] => 0
  | x :: xs => x + (assemble xs <<< 5120)

open Linear

/-- Read the gathered activation and rewritten weight matrix in physical
order. The zero point, activation bytes and widening order are arbitrary. -/
def Rewritten (m n : Nat) (chunks : List (List Nat)) (updates : List (Nat × Nat)) : Prop :=
  let p := gather updates
  let w := unpack m n (row chunks)
  let v := unpack m n (row chunks ∘ p)
  v.size = 2*m*n ∧
  (∀ i < 2*m, ∀ j < n, weight v n i j = weight w n (p i) j) ∧
  ∀ (a : ByteArray), a.size = 2*m → ∀ j < n, ∀ z, U8 z → ∀ ys,
    ys.Perm (pieces rawPass (rewritten a v m n j p)) →
      (execute z (rewritten a v m n j p) ys).toInt =
        reference (params z 0) ((List.range a.size).map (lanesAt a w n j))

theorem Layout.rewrites (h : Layout m n chunks updates opt) : Rewritten m n chunks updates := by
  obtain ⟨⟨_, hk, _, _⟩, perm, clean⟩ := admissible_iff.mp h.1
  let p := gather updates
  let w := unpack m n (row chunks)
  let v := unpack m n (row chunks ∘ p)
  have hw (i : Nat) (hi : i < 2*m) (j : Nat) (hj : j < n) :
      weight v n i j = weight w n (p i) j := by
    rw [unpack_weight hi hj, unpack_weight (perm.lt hi) hj]
    rfl
  refine ⟨unpack_size, hw, fun a ha j hj z hz ys hp => ?_⟩
  have same : rewritten a v m n j p = paired a w n j (slots m p) := by
    rw [rewritten, paired, slots, List.map_map]
    apply List.map_congr_left
    intro i hi
    have := List.mem_range.mp hi
    rw [hw _ (by omega) j hj, hw _ (by omega) j hj]
    rfl
  rw [same] at hp ⊢
  exact Dual.clean_exact clean perm hk a ha hj hz hp

theorem Claim.rewrites (h : Claim m n chunks updates r opt) : Rewritten m n chunks updates := by
  obtain ⟨shape, _, _, perm, cost, clean, _⟩ := h
  exact Layout.rewrites (opt := opt) ⟨admissible_iff.mpr ⟨shape, perm, clean⟩, cost⟩

end Quantization.Order.SIMD
