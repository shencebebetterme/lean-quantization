import Quantization.Pair.OrderWitnessRoutes

/-!
# Realizing arbitrary forbidden-partner graphs with three signed weights

Give each vertex a column. Put 127 on its diagonal, 2 at its forbidden
neighbors, and 0 everywhere else. Two distinct vertices conflict
exactly when at least one forbids the other.

Replacing a matrix by this canonical representative preserves all exact
orders. Hence a small list of forbidden pairs suffices for model-free
kernel replay of the combinatorial part of a sharing certificate.
-/

namespace Quantization.Order.Cover.Graph

open Assignment Assignment.Matching Pair Witness

abbrev Relation := Nat → Nat → Bool

def matrix (m : Nat) (bad : Relation) : ByteArray :=
  let k := 2*m
  ⟨(Array.range (k*k)).map fun t =>
    let i := t / k
    let c := t % k
    if i = c then 127 else if bad c i then 2 else 0⟩

variable {bad : Relation} {m i j c : Nat} {s : Site} {sites : List Site} {p : Cover.Table}

theorem size : (matrix m bad).size = 2*m*(2*m) := by
  simp [matrix, ByteArray.size]

theorem read (hi : i < 2*m) (hc : c < 2*m) :
    weight (matrix m bad) (2*m) i c =
      if i = c then 127 else if bad c i then 2 else 0 := by
  rw [weight_eq size hi hc, ByteArray.getElem_eq_getElem_data]
  have offset : (i*(2*m)+c)/(2*m) = i := by
    rw [Nat.add_comm, Nat.add_mul_div_right _ _ (by omega), Nat.div_eq_of_lt hc, Nat.zero_add]
  have rem : (i*(2*m)+c)%(2*m) = c := by
    rw [Nat.mul_comm i (2*m), Nat.mul_add_mod, Nat.mod_eq_of_lt hc]
  simp only [matrix, Array.getElem_map, Array.getElem_range, offset, rem]
  split <;> first | rfl | split <;> rfl

/-- In particular every undirected simple graph is realizable with K
columns, without restrictions on its degree or component structure. -/
theorem allowed (hi : i < 2*m) (hj : j < 2*m) (ne : i ≠ j) :
    SafeAt (matrix m bad) (2*m) i j ↔ bad i j = false ∧ bad j i = false := by
  constructor
  · intro h
    have a := h i hi
    have b := h j hj
    rw [read hi hi, read hj hi, ite_eq_left rfl, ite_eq_right (Ne.symm ne)] at a
    rw [read hi hj, read hj hj, ite_eq_left rfl, ite_eq_right ne] at b
    unfold Safe at *
    cases x : bad i j <;> cases y : bad j i <;> simp_all
  · rintro ⟨x, y⟩ t ht
    rw [read hi ht, read hj ht]
    by_cases l : i = t
    · subst t
      simp [Safe, Ne.symm ne, x]
    by_cases r : j = t
    · subst t
      simp [Safe, ne, y]
    rw [ite_eq_right l, ite_eq_right r]
    unfold Safe
    split <;> split <;> decide

def conflicts (s : Site) : Relation := fun i j => !(pairEdge s.w s.n i j == 0)

def project (m : Nat) (s : Site) : Site := ⟨matrix m (conflicts s), 2*m, s.owner⟩

def image (m : Nat) (sites : List Site) := sites.map (project m)

theorem equivalent (hi : i < 2*m) (hj : j < 2*m) (ne : i ≠ j) :
    SafeAt (project m s).w (project m s).n i j ↔ SafeAt s.w s.n i j := by
  rw [project, allowed hi hj ne, ← zero_iff]
  simp only [conflicts, Bool.not_eq_false', beq_iff_eq]
  rw [pairEdge_eq, pairCost_swap s.w s.n j i, and_self]

theorem clean_iff (perm : Permutation (2*m) p) :
    (project m s).clean m p ↔ s.clean m p := by
  apply forall_congr'
  intro t
  apply forall_congr'
  intro ht
  have a : 2*t < 2*m := by omega
  have b : 2*t+1 < 2*m := by omega
  exact equivalent (perm.lt a) (perm.lt b)
    (fun eq => Nat.ne_of_lt (Nat.lt_succ_self _) ((Dual.injective perm a b).mp eq))

theorem exact_iff {z : Int} (hk : m ≤ 8192) (hz : U8 z) (perm : Permutation (2*m) p) :
    Dual.Exact (project m s).w m (project m s).n p z ↔ Dual.Exact s.w m s.n p z := by
  rw [Dual.exact_iff perm hk hz, Dual.exact_iff perm hk hz]
  exact clean_iff perm

theorem covers {z : Int} (hk : m ≤ 8192) (hz : U8 z) {tables : List Cover.Table}
    (cover : ExactCover m sites tables z) : ExactCover m (image m sites) tables z := by
  intro y hy
  obtain ⟨x, hx, rfl⟩ := List.mem_map.mp hy
  obtain ⟨q, hq, perm, dot⟩ := cover x hx
  exact ⟨q, hq, perm, (exact_iff hk hz perm).mpr dot⟩

theorem routes {z : Int} (hk : m ≤ 8192) (hz : U8 z) {other : Route.Choice}
    (ok : Route.Exact m sites other z) : Route.Exact m (image m sites) other z := by
  intro t ht
  have small : t < sites.length := by simpa [image] using ht
  obtain ⟨perm, dot⟩ := ok t small
  simp only [image, List.getElem_map]
  exact ⟨perm, (exact_iff hk hz perm).mpr dot⟩

/-- Only the site index and the first row are stored. The graph column
of vertex i always contains the same diagonal and neighbor values. -/
def tag (u i : Nat) := u * 1099511627776 + i * 65536 + 639

theorem binds_iff {u : Nat} (hk : m ≤ 8192) (hu : u < 256)
    (hi : i < 2*m) (hj : j < 2*m) (ne : i ≠ j) :
    Binds (image m sites) i j (tag u i) ↔
      ∃ s, sites[u]? = some s ∧ pairEdge s.w s.n i j ≠ 0 := by
  have src : source (tag u i) = u := by simp only [source, tag, Nat.shiftRight_eq_div_pow]; omega
  have col : column (tag u i) = i := by simp only [column, tag, Nat.shiftRight_eq_div_pow]; omega
  have l : left (tag u i) = 127 := by
    have v : tag u i % 256 = 127 := by unfold tag; omega
    simp only [left, Packed.s, Packed.u, v]
    decide
  have r : right (tag u i) = 2 := by
    have v : (tag u i >>> 8) % 256 = 2 := by rw [Nat.shiftRight_eq_div_pow, tag]; omega
    simp only [right, Packed.s, Packed.u, v]
    decide
  rw [Binds, src, col, l, r]
  simp only [image, List.getElem?_map]
  cases find : sites[u]? with
  | none => simp
  | some v =>
    simp [project, read hi hi, read hj hi, hi, Ne.symm ne, conflicts]

/-- The first two conclusions use only edges in the projected graph.
The upper bound still requires a layout for the actual matrix columns. -/
def Decision (m r d q : Nat) (binding : List Site → Prop) (trace : Route.Trace)
    (plans : List Plan) (owners : List Nat) : Prop :=
  (∀ sites, binding (image m sites) → ∀ z, U8 z → ∀ tables, ExactCover m sites tables z →
    r ≤ cost m tables ∧ d ≤ copies m tables) ∧
  (∀ sites, Route.BoundTo trace (image m sites) → ∀ z, U8 z → ∀ other,
    Route.Exact m sites other z → q ≤ count sites.length (Route.pay m other) ∧
    ∀ i < sites.length, Route.ask trace i ≤ Route.pay m other i) ∧
  (∀ sites, sites.map Site.owner = owners → Schedule m sites plans →
    cost m (plans.map Plan.order) = r ∧ copies m (plans.map Plan.order) = d ∧
    count sites.length (Route.pay m (Route.choose plans owners)) = q ∧
    ∀ z, U8 z → ExactCover m sites (plans.map Plan.order) z ∧
      Route.Exact m sites (Route.choose plans owners) z)

theorem transfer {r d q : Nat} {binding : List Site → Prop} {trace : Route.Trace}
    {plans : List Plan} {owners : List Nat} (hk : m ≤ 8192)
    (bound : Bound m r binding) (number : Fewest m d binding plans)
    (used : Route.Least m q trace plans owners) (eq : (plans.map Plan.moves).sum = r) :
    Decision m r d q binding trace plans owners := by
  refine ⟨?_, ?_, ?_⟩
  · intro sites assigned z hz tables ok
    have projected := covers hk hz ok
    exact ⟨bound _ assigned z hz tables projected, number.1 _ assigned z hz tables projected⟩
  · intro sites marked z hz other ok
    simpa only [image, List.length_map] using used.1 _ marked z hz other (routes hk hz ok)
  · intro sites ids h
    have lives := used.2 sites ids h
    exact ⟨h.cost_eq.trans eq, number.2 sites h, lives.2.1, fun z hz => ⟨h.exact hz, lives.1 z hz⟩⟩

end Quantization.Order.Cover.Graph
