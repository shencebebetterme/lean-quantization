import Quantization.Pair.OrderGraphEdges

/-!
# Exact optima on the published sparse graphs

The lower bound applies to every completion containing the listed
conflicts. To prove that it is attained on the sparse instance itself,
check only the permutations and the inverse slots of each edge. Use
the graph representation theorem to synthesize matrices in the proof.
No full matrix needs to be evaluated by the kernel.
-/

namespace Quantization.Order.Cover.Graph

open Witness Assignment Pair

def atSite (edges : List Edge) (u : Nat) : Relation := fun i j =>
  edges.any fun e => source e.token == u && e.i == i && e.j == j

def instanceAt (m : Nat) (edges : List Edge) (owners : List Nat) (u : Nat) : Site :=
  ⟨matrix m (atSite edges u), 2*m, owners.getD u 0⟩

def instanceOf (m : Nat) (edges : List Edge) (owners : List Nat) : List Site :=
  (List.range owners.length).map (instanceAt m edges owners)

/-- A real instance is only required to contain the specified conflicts. -/
def Contains (edges : List Edge) (sites : List Site) : Prop :=
  ∀ e ∈ edges, ∃ s, sites[source e.token]? = some s ∧ pairEdge s.w s.n e.i e.j ≠ 0

def inverse (p : Plan) := SIMD.Table.lookup (p.updates.map Prod.swap)

def validPlan (m : Nat) (p : Plan) :=
  let f := SIMD.Table.lookup p.updates
  SIMD.Table.unique (p.updates.map Prod.fst) &&
  (p.updates.all fun e => decide (e.1 < 2*m ∧ e.2 < 2*m)) &&
  ((List.range (2*m)).all fun i =>
    decide (f i < 2*m ∧ inverse p i < 2*m ∧ inverse p (f i) = i ∧ f (inverse p i) = i)) &&
  (moved m f == p.moves)

def slotsFor (plans : List Plan) (owners : List Nat) (u : Nat) : Nat → Nat :=
  ((Route.select plans owners u).map inverse).getD id

def canonical (m size : Nat) (e : Edge) : Prop :=
  source e.token < size ∧ e.i < 2*m ∧ e.j < 2*m ∧ e.i ≠ e.j ∧ e.token = tag (source e.token) e.i

instance (m size : Nat) (e : Edge) : Decidable (canonical m size e) := by
  unfold canonical
  infer_instance

def separate (m : Nat) (plans : List Plan) (owners : List Nat) (e : Edge) :=
  let pos := slotsFor plans owners (source e.token)
  decide (canonical m owners.length e ∧ pos e.i / 2 ≠ pos e.j / 2)

def charged (plans : List Plan) (owners : List Nat) (u : Nat) :=
  changed (((Route.select plans owners u).map Plan.moves).getD 0)

def check (m r d q : Nat) (edges : List Edge) (plans : List Plan) (owners : List Nat) :=
  (plans.all (validPlan m)) && (owners.all fun i => decide (i < plans.length)) &&
  (edges.all (separate m plans owners)) &&
  ((plans.map Plan.moves).sum == r) && ((plans.map (fun p => changed p.moves)).sum == d) &&
  (count owners.length (charged plans owners) == q)

variable {m r d q u : Nat} {p : Plan} {edges : List Edge} {plans : List Plan} {owners : List Nat}
  {trace : Route.Trace} {binding : List Site → Prop}

private theorem valid (hk : m ≤ 8192) (ok : validPlan m p = true) :
    Permutation (2*m) p.order ∧ moved m p.order = p.moves ∧
      ∀ i < 2*m, inverse p (p.order i) = i := by
  simp only [validPlan, SIMD.Table.unique_iff, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true,
    List.mem_range, beq_iff_eq] at ok
  obtain ⟨⟨⟨nd, bound⟩, inv⟩, price⟩ := ok
  have same := SIMD.Table.lookup_eq nd (fun e he => by have := (bound e he).2; omega)
  rw [same] at inv price
  exact ⟨SIMD.Table.permutation inv, price, fun i hi => (inv i hi).2.2.1⟩

private theorem selected (small : ∀ i ∈ owners, i < plans.length) (hu : u < owners.length) :
    ∃ p ∈ plans, Route.select plans owners u = some p := by
  have x := List.getElem?_eq_getElem (small owners[u] (List.getElem_mem _))
  exact ⟨_, List.mem_of_getElem? x, by simp [Route.select, List.getD, hu]⟩

private theorem shape (m : Nat) (edges : List Edge) (owners : List Nat) :
    (instanceOf m edges owners).length = owners.length := by simp [instanceOf]

private theorem here (hu : u < owners.length) :
    (instanceOf m edges owners)[u]? = some (instanceAt m edges owners u) := by
  simp [instanceOf, hu]

/-- Exactly the listed unordered pairs occur as conflicts in this instance. -/
theorem sparse_iff {i j : Nat} (hi : i < 2*m) (hj : j < 2*m) (ne : i ≠ j) :
    pairEdge (instanceAt m edges owners u).w (2*m) i j ≠ 0 ↔
    ∃ e ∈ edges, source e.token = u ∧ (e.i = i ∧ e.j = j ∨ e.i = j ∧ e.j = i) := by
  rw [Ne, zero_iff, instanceAt, allowed hi hj ne]
  simp only [atSite, not_and, Bool.not_eq_false, List.any_eq_true, Bool.and_eq_true, beq_iff_eq]
  constructor
  · intro f
    by_cases pos : (edges.any fun e => source e.token == u && e.i == i && e.j == j) = false
    · obtain ⟨e, he, ⟨h, x⟩, y⟩ := f pos
      exact ⟨e, he, h, Or.inr ⟨x, y⟩⟩
    · simp only [Bool.not_eq_false, List.any_eq_true, Bool.and_eq_true, beq_iff_eq] at pos
      obtain ⟨e, he, ⟨h, x⟩, y⟩ := pos
      exact ⟨e, he, h, Or.inl ⟨x, y⟩⟩
  · rintro ⟨e, he, h, ⟨x, y⟩ | ⟨x, y⟩⟩ absent
    · simp only [Bool.eq_false_iff, Ne, List.any_eq_true, Bool.and_eq_true, beq_iff_eq] at absent
      exact False.elim (absent ⟨e, he, ⟨h, x⟩, y⟩)
    · exact ⟨e, he, ⟨h, x⟩, y⟩

private theorem included (all : ∀ e ∈ edges, canonical m owners.length e) :
    Contains edges (instanceOf m edges owners) := by
  intro e he
  obtain ⟨src, hi, hj, ne, _⟩ := all e he
  exact ⟨_, here src, (sparse_iff hi hj ne).mpr ⟨e, he, rfl, Or.inl ⟨rfl, rfl⟩⟩⟩

private theorem exactAt (hk : m ≤ 8192) {z : Int} (hz : U8 z)
    (ok : validPlan m p = true) (choice : Route.select plans owners u = some p)
    (sep : ∀ e ∈ edges, separate m plans owners e = true) :
    Dual.Exact (instanceAt m edges owners u).w m (2*m) p.order z := by
  obtain ⟨perm, _, inv⟩ := valid hk ok
  apply (Dual.exact_iff perm hk hz).mpr
  intro t ht
  have l : 2*t < 2*m := by omega
  have h : 2*t+1 < 2*m := by omega
  have ne : p.order (2*t) ≠ p.order (2*t+1) :=
    fun eq => by have := congrArg (inverse p) eq; rw [inv _ l, inv _ h] at this; omega
  apply (allowed (perm.lt l) (perm.lt h) ne).mpr
  have no (e : Edge) (he : e ∈ edges) (same : source e.token = u) :
      inverse p e.i / 2 ≠ inverse p e.j / 2 := by
    have bad := (of_decide_eq_true (sep e he)).2
    simpa only [slotsFor, same, choice, Option.map_some, Option.getD_some] using bad
  simp only [atSite, Bool.eq_false_iff, Ne, List.any_eq_true, Bool.and_eq_true, beq_iff_eq]
  constructor
  · rintro ⟨e, he, ⟨same, x⟩, y⟩
    have a := no e he same
    rw [x, y, inv _ l, inv _ h] at a
    omega
  · rintro ⟨e, he, ⟨same, x⟩, y⟩
    have a := no e he same
    rw [x, y, inv _ h, inv _ l] at a
    omega

/-- The same minima hold on the explicitly constructed sparse graph.
Every completion of it has at least these costs, but the supplied
orders need not be admissible after adding edges. -/
def Optimal (m r d q : Nat) (edges : List Edge) (plans : List Plan) (owners : List Nat) : Prop :=
  let candidate := plans.map Plan.order
  let route := Route.choose plans owners
  let sparse := instanceOf m edges owners
  (∀ sites, sites.length = owners.length → Contains edges sites → ∀ z, U8 z →
    (∀ tables, ExactCover m sites tables z → r ≤ cost m tables ∧ d ≤ copies m tables) ∧
    (∀ other, Route.Exact m sites other z → q ≤ count sites.length (Route.pay m other))) ∧
  Contains edges sparse ∧ cost m candidate = r ∧ copies m candidate = d ∧
  count sparse.length (Route.pay m route) = q ∧
  ∀ z, U8 z → ExactCover m sparse candidate z ∧ Route.Exact m sparse route z

theorem optimal (hk : m ≤ 8192) (same : owners.length = trace.length)
    (enough : Sufficient binding trace edges) (bounds : Decision m r d q binding trace plans owners)
    (ok : check m r d q edges plans owners = true) : Optimal m r d q edges plans owners := by
  simp only [check, Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq, beq_iff_eq] at ok
  obtain ⟨⟨⟨⟨⟨good, small⟩, sep⟩, price⟩, num⟩, active⟩ := ok
  have canon : ∀ e ∈ edges, canonical m owners.length e :=
    fun e he => (of_decide_eq_true (sep e he)).1
  have eq : ∀ p ∈ plans, moved m p.order = p.moves :=
    fun p hp => (valid hk (good p hp)).2.1
  refine ⟨?_, included canon, ?_, ?_, ?_, ?_⟩
  · intro sites len embedded z hz
    have seen : Seen (image m sites) edges := by
      intro e he
      obtain ⟨_, hi, hj, ne, label⟩ := canon e he
      have hu : source e.token < 256 := Nat.mod_lt _ (by decide)
      exact label.symm ▸ (binds_iff hk hu hi hj ne).mpr (embedded e he)
    have size : (image m sites).length = trace.length := by simp [image, len, same]
    obtain ⟨binding, bound⟩ := enough _ size seen
    exact ⟨bounds.1 sites binding z hz, fun other safe => (bounds.2.1 sites bound z hz other safe).1⟩
  · rw [cost, List.map_map, ← price]
    exact congrArg List.sum (List.map_congr_left eq)
  · rw [copies, List.map_map, ← num]
    exact congrArg List.sum (List.map_congr_left (fun p hp => congrArg changed (eq p hp)))
  · rw [shape, ← active]
    apply congrArg List.sum
    apply List.map_congr_left
    intro u hu
    obtain ⟨p, hp, use⟩ := selected small (List.mem_range.mp hu)
    simp only [Route.pay, Route.choose, charged, use, Option.map_some, Option.getD_some, eq p hp]
  · intro z hz
    constructor
    · intro s hs
      obtain ⟨u, hu, rfl⟩ := List.mem_map.mp hs
      obtain ⟨p, hp, use⟩ := selected small (List.mem_range.mp hu)
      exact ⟨_, List.mem_map.mpr ⟨p, hp, rfl⟩, (valid hk (good p hp)).1, exactAt hk hz (good p hp) use sep⟩
    · intro u hu
      have h : u < owners.length := by rwa [shape] at hu
      obtain ⟨p, hp, use⟩ := selected small h
      have site := (List.getElem?_eq_some_iff.mp (here (m := m) (edges := edges) h)).choose_spec
      simp only [Route.choose, use, Option.map_some, Option.getD_some, site]
      exact ⟨(valid hk (good p hp)).1, exactAt hk hz (good p hp) use sep⟩

end Quantization.Order.Cover.Graph
