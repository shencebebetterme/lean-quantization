import Quantization.Pair.OrderDual

/-!
# Minimum total movement over an arbitrary collection of shared orders

Each site is an indivisible K×N matrix. Several projections may already
have been joined into one site by concatenating their columns. Charge
each stored table once. A competing solution can use any number of tables
and can assign the sites to them in any way.

A bad original pair at any site forces at least one changed slot in the
collection. If two sites share two such pairs and use different tables,
at least two changes in excess of that union bound are unavoidable.
Otherwise one table must serve every site linked to the center. A blocked
row across the sites that actually need changes forces a second nonidentity
permutation and hence at least two more moved slots.
-/

namespace Quantization.Order.Cover

open Assignment Assignment.Matching

abbrev Table := Nat → Nat

structure Site where
  w : ByteArray
  n : Nat
  /-- Used only by the candidate. A competitor can choose a different owner. -/
  owner : Nat

def Site.clean (s : Site) (m : Nat) (p : Table) := Clean s.w m s.n p

def Site.bad (s : Site) (i : Nat) := !(pairEdge s.w s.n (2*i) (2*i+1) == 0)

def Site.active (s : Site) (m : Nat) := (List.range m).any s.bad

def cost (m : Nat) (tables : List Table) := (tables.map (moved m)).sum

def Covers (m : Nat) (sites : List Site) (tables : List Table) : Prop :=
  ∀ s ∈ sites, ∃ p ∈ tables, Permutation (2*m) p ∧ s.clean m p

def demand (sites : List Site) (i : Nat) : Nat :=
  if sites.any (fun s => s.bad i) then 1 else 0

def common (s t : Site) (i : Nat) : Nat :=
  if s.bad i && t.bad i then 1 else 0

def linked (m : Nat) (s : Site) (sites : List Site) : List Site :=
  sites.filter fun t => decide (2 ≤ count m (common s t))

variable {m i j : Nat} {s t : Site} {p q : Table} {sites : List Site} {tables : List Table}

theorem sum_mem {α : Type} (f : α → Nat) {x : α} {xs : List α}
    (hx : x ∈ xs) : f x ≤ (xs.map f).sum := by
  induction xs with
  | nil => cases hx
  | cons y ys ih =>
    rw [List.map_cons, List.sum_cons]
    rcases List.mem_cons.mp hx with rfl|h
    · omega
    · exact Nat.le_add_left_of_le (ih h)

theorem sum_two {α : Type} (f : α → Nat) {x y : α} {xs : List α}
    (hx : x ∈ xs) (hy : y ∈ xs) (ne : x ≠ y) : f x + f y ≤ (xs.map f).sum := by
  induction xs with
  | nil => cases hx
  | cons z zs ih =>
    rw [List.map_cons, List.sum_cons]
    rcases List.mem_cons.mp hx with rfl|leftmem
    · exact Nat.add_le_add_left (sum_mem f ((List.mem_cons.mp hy).resolve_left (Ne.symm ne))) _
    rcases List.mem_cons.mp hy with rfl|rightmem
    · rw [Nat.add_comm]
      exact Nat.add_le_add_left (sum_mem f leftmem) _
    · exact Nat.le_add_left_of_le (ih leftmem rightmem)

theorem sum_le {f g : Nat → Nat} (h : ∀ r < m, f r ≤ g r) : count m f ≤ count m g := by
  induction m with
  | zero => exact Nat.le_refl _
  | succ m ih =>
    unfold count at *
    rw [List.range_succ, List.map_append, List.map_append, List.sum_append, List.sum_append]
    simpa using Nat.add_le_add (ih fun r hr => h r (by omega)) (h m (by omega))

theorem count_add (m : Nat) (f g : Nat → Nat) :
    count m (fun i => f i + g i) = count m f + count m g := by
  unfold count
  induction (List.range m) with
  | nil => rfl
  | cons a xs ih =>
    simp only [List.map_cons, List.sum_cons, ih]
    omega

def spent (tables : List Table) (i : Nat) := (tables.map fun p => changes p i).sum

theorem cost_eq (m : Nat) (tables : List Table) : cost m tables = count m (spent tables) := by
  induction tables with
  | nil =>
    simp only [cost, count, List.map_nil, List.sum_nil]
    induction (List.range m) with
    | nil => rfl
    | cons a xs ih => rw [List.map_cons, List.sum_cons, ← ih]; rfl
  | cons t ts ih =>
    have he : spent (t :: ts) = fun i => changes t i + spent ts i := by
      funext i
      simp [spent]
    rw [he, count_add, ← ih]
    simp [cost, moved]

theorem Site.clean.forced (h : s.clean m p) (hi : i < m) (bad : s.bad i) : 1 ≤ changes p i := by
  have safe := (zero_iff ..).mpr (h i hi)
  simp only [Site.bad, Bool.not_eq_true', beq_eq_false_iff_ne] at bad
  unfold changes
  split <;> split <;> simp_all

theorem Site.clean.nontrivial (h : s.clean m p) (ha : s.active m)
    (perm : Permutation (2*m) p) : 2 ≤ moved m p := by
  obtain ⟨i, hi, bad⟩ := List.any_eq_true.mp ha
  have step := h.forced (List.mem_range.mp hi) bad
  have sum := sum_mem (changes p) hi
  have ne := moved_ne_one perm
  unfold moved count at *
  omega

theorem Covers.pointwise (h : Covers m sites tables) (hi : i < m) :
    demand sites i ≤ spent tables i := by
  unfold demand
  split
  · rename_i some
    obtain ⟨u, hu, bad⟩ := List.any_eq_true.mp some
    obtain ⟨r, hr, _, clean⟩ := h u hu
    exact Nat.le_trans (clean.forced hi bad) (sum_mem (fun v => changes v i) hr)
  · omega

theorem Covers.base (h : Covers m sites tables) : count m (demand sites) ≤ cost m tables := by
  rw [cost_eq]
  exact sum_le fun _ hi => h.pointwise hi

/-- When the union forces just one pair, a permutation still cannot
change only one slot. A competitor may store unused tables. -/
def baseBound (m : Nat) (sites : List Site) : Nat :=
  if sites.any (fun s => s.active m) then max 2 (count m (demand sites)) else 0

theorem Covers.base_bound (h : Covers m sites tables) : baseBound m sites ≤ cost m tables := by
  unfold baseBound
  split
  · rename_i some
    obtain ⟨s, hs, active⟩ := List.any_eq_true.mp some
    obtain ⟨p, hp, perm, clean⟩ := h s hs
    exact Nat.max_le.mpr ⟨Nat.le_trans (clean.nontrivial active perm)
      (sum_mem (moved m) hp), h.base⟩
  · omega

/-- Assigning two sites to different tables double-counts their common demands. -/
theorem Covers.split (h : Covers m sites tables) (hp : p ∈ tables) (hq : q ∈ tables)
    (ne : p ≠ q) (hs : s.clean m p) (ht : t.clean m q) :
    count m (demand sites) + count m (common s t) ≤ cost m tables := by
  rw [← count_add, cost_eq]
  apply sum_le
  intro i hi
  unfold common
  split
  · rename_i both
    have ⟨si, ti⟩ := Bool.and_eq_true _ _ |>.mp both
    have a := hs.forced hi si
    have b := ht.forced hi ti
    have e : changes p i + changes q i ≤ spent tables i :=
      sum_two (fun v => changes v i) hp hq ne
    unfold demand
    split <;> omega
  · simpa using h.pointwise hi

/-- The obstruction uses only sites with at least one unsafe original
pair. A zero-cost identity table cannot serve any of these sites. -/
def blocked (m : Nat) (sites : List Site) (i : Nat) : Bool :=
  let active := sites.filter fun u => u.active m
  decide (i < 2*m) && (List.range (2*m)).all fun j =>
    i == j || active.any fun u => !(pairEdge u.w u.n i j == 0)

theorem blocked_spec (h : blocked m sites i = true) (perm : Permutation (2*m) p) :
    ∃ u ∈ sites, u.active m = true ∧ ¬u.clean m p := by
  simp only [blocked, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true, List.mem_range,
    Bool.or_eq_true, beq_iff_eq, List.any_eq_true, List.mem_filter, Bool.not_eq_true',
    beq_eq_false_iff_ne] at h
  have perfect : Perfect (2*m) (slots m p) := by
    rw [Perfect, endpoints_slots]
    exact perm
  have mem := perfect.mem_iff.mpr (List.mem_range.mpr h.1)
  obtain ⟨e, he, appear⟩ := List.mem_flatMap.mp mem
  obtain ⟨ha, hb, ne⟩ := perfect.edge he
  have safe (u : Site) (clean : u.clean m p) : pairEdge u.w u.n e.1 e.2 = 0 := by
    obtain ⟨r, hr, rfl⟩ := List.mem_map.mp he
    exact (zero_iff ..).mpr (clean r (List.mem_range.mp hr))
  simp only [List.mem_cons, List.not_mem_nil, or_false] at appear
  rcases appear with rfl|rfl
  · obtain ⟨u, ⟨hu, active⟩, bad⟩ := (h.2 _ hb).resolve_left ne
    exact ⟨u, hu, active, fun clean => bad (safe u clean)⟩
  · obtain ⟨u, ⟨hu, active⟩, bad⟩ := (h.2 _ ha).resolve_left (Ne.symm ne)
    refine ⟨u, hu, active, fun clean => bad ?_⟩
    rw [pairEdge_eq, pairCost_swap, ← pairEdge_eq]
    exact safe u clean

/-- A common-order obstruction plus a star of pairwise overlaps gives
a movement bound for all assignments of these sites to arbitrary tables. -/
theorem Covers.star (h : Covers m sites tables) (hs : s ∈ sites)
    (block : blocked m sites i = true) :
    count m (demand (linked m s sites)) + 2 ≤ cost m tables := by
  obtain ⟨p, hp, perm, clean⟩ := h s hs
  by_cases single : ∀ t ∈ linked m s sites, t.clean m p
  · have forces : count m (demand (linked m s sites)) ≤ moved m p := by
      apply sum_le
      intro r hr
      unfold demand
      split
      · rename_i some
        obtain ⟨t, ht, bad⟩ := List.any_eq_true.mp some
        exact (single t ht).forced hr bad
      · omega
    obtain ⟨t, ht, active, fail⟩ := blocked_spec block perm
    obtain ⟨q, hq, pq, valid⟩ := h t ht
    have ne : p ≠ q := fun eq => fail (eq ▸ valid)
    exact Nat.le_trans (Nat.add_le_add forces (valid.nontrivial active pq))
      (sum_two (moved m) hp hq ne)
  · simp only [Classical.not_forall] at single
    obtain ⟨t, ht, fail⟩ := single
    obtain ⟨ht, overlap⟩ := List.mem_filter.mp ht
    obtain ⟨q, hq, _, valid⟩ := h t ht
    have ne : p ≠ q := fun eq => fail (eq ▸ valid)
    apply Nat.le_trans _ (h.split hp hq ne clean valid)
    apply Nat.add_le_add _ (of_decide_eq_true overlap)
    apply sum_le
    intro r _
    unfold demand
    split
    · rename_i some
      obtain ⟨u, hu, bad⟩ := List.any_eq_true.mp some
      rw [ite_eq_left (List.any_eq_true.mpr ⟨u, (List.mem_filter.mp hu).1, bad⟩)]
      omega
    · omega

/-! ## Executable verifier -/

structure Star where
  center : Nat
  row : Nat

def lower (m : Nat) (sites : List Site) (hint : Option Star) : Option Nat :=
  match hint with
  | none => some (baseBound m sites)
  | some cert => do
    let center ← sites[cert.center]?
    if blocked m sites cert.row then
      return count m (demand (linked m center sites)) + 2
    else none

theorem lower_spec {hint : Option Star} {v : Nat} (h : lower m sites hint = some v)
    (cover : Covers m sites tables) : v ≤ cost m tables := by
  cases hint with
  | none =>
    simp only [lower, Option.some.injEq] at h
    rw [← h]
    exact cover.base_bound
  | some cert =>
    cases lookup : sites[cert.center]? with
    | none => simp [lower, lookup] at h
    | some center =>
      by_cases block : blocked m sites cert.row = true
      · simp [lower, lookup, block] at h
        rw [← h]
        exact cover.star (List.mem_of_getElem? lookup) block
      · simp [lower, lookup, block] at h

def Site.check (s : Site) (m : Nat) (tables : List Table) : Bool :=
  decide (0 < s.n ∧ s.w.size = 2*m*s.n) &&
  match tables[s.owner]? with
  | none => false
  | some owner => (List.range m).all fun r =>
      pairEdge s.w s.n (owner (2*r)) (owner (2*r+1)) == 0

def primal (m : Nat) (sites : List Site) (tables : List Table) : Bool :=
  decide (0 < m ∧ m ≤ 8192 ∧ sites ≠ []) &&
  (tables.all fun p => ((List.range (2*m)).map p).isPerm (List.range (2*m))) &&
  (sites.all fun s => s.check m tables)

theorem primal_spec (h : primal m sites tables = true) :
    (0 < m ∧ m ≤ 8192 ∧ sites ≠ []) ∧
    (∀ s ∈ sites, 0 < s.n ∧ s.w.size = 2*m*s.n ∧
      ∃ p, tables[s.owner]? = some p ∧ Permutation (2*m) p ∧ s.clean m p) := by
  simp only [primal, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true,
    List.isPerm_iff, Site.check] at h
  obtain ⟨⟨shape, perm⟩, selected⟩ := h
  refine ⟨shape, ?_⟩
  intro s hs
  obtain ⟨⟨hn, size⟩, ok⟩ := selected _ hs
  cases lookup : tables[s.owner]? with
  | none => simp [lookup] at ok
  | some p =>
    simp only [lookup, List.all_eq_true, List.mem_range, beq_iff_eq, zero_iff] at ok
    exact ⟨hn, size, p, rfl, perm _ (List.mem_of_getElem? lookup), ok⟩

def accept (m : Nat) (sites : List Site) (tables : List Table) (hint : Option Star) : Bool :=
  primal m sites tables && (lower m sites hint == some (cost m tables))

theorem accept_spec {hint : Option Star} (h : accept m sites tables hint = true) :
    (0 < m ∧ m ≤ 8192 ∧ sites ≠ []) ∧
    (∀ s ∈ sites, 0 < s.n ∧ s.w.size = 2*m*s.n ∧
      ∃ p, tables[s.owner]? = some p ∧ Permutation (2*m) p ∧ s.clean m p) ∧
    ∀ others, Covers m sites others → cost m tables ≤ cost m others := by
  simp only [accept, Bool.and_eq_true, beq_iff_eq] at h
  obtain ⟨shape, ok⟩ := primal_spec h.1
  exact ⟨shape, ok, fun _ others => lower_spec h.2 others⟩

/-- Each site gets its own choice of an exact order from the rival list. -/
def ExactCover (m : Nat) (sites : List Site) (tables : List Table) (z : Int) : Prop :=
  ∀ s ∈ sites, ∃ p ∈ tables, Permutation (2*m) p ∧ Dual.Exact s.w m s.n p z

/-- Both the chosen table-to-site assignment and the lower bound refer
to actual integer results on every possible activation row. -/
theorem optimal_exact {hint : Option Star} (h : accept m sites tables hint = true)
    {z : Int} (hz : Pair.U8 z) :
    (∀ s ∈ sites, ∃ p, tables[s.owner]? = some p ∧
      Permutation (2*m) p ∧ Dual.Exact s.w m s.n p z) ∧
    ∀ others, ExactCover m sites others z → cost m tables ≤ cost m others := by
  obtain ⟨⟨_, hk, _⟩, selected, minimal⟩ := accept_spec h
  constructor
  · intro s hs
    obtain ⟨_, _, p, lookup, perm, clean⟩ := selected s hs
    exact ⟨p, lookup, perm, (Dual.exact_iff perm hk hz).mpr clean⟩
  · intro others cover
    apply minimal
    intro s hs
    obtain ⟨p, hp, perm, ex⟩ := cover s hs
    exact ⟨p, hp, perm, (Dual.exact_iff perm hk hz).mp ex⟩

end Quantization.Order.Cover
