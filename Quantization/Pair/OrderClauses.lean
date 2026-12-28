import Quantization.Pair.OrderCover

/-!
# Stronger movement bounds from incompatible connected subfamilies

An original pair is charged once if any site needs to change it. If two
sites both need to change that pair and choose different tables, the pair
is charged twice. Each clause certifies a disjunction of such excess
charges. A finite case split lower-bounds the number of distinct excess
charges, regardless of the number of tables available.
-/

namespace Quantization.Order.Cover

open Assignment Assignment.Matching

structure Clause where
  /-- Original pair indices shared by successive sites. -/
  labels : List Nat
  /-- Indices into the list of sites. Each site links to a later one. -/
  chain : List Nat
  /-- A row with no compatible partner across the linked sites. -/
  row : Nat
  /-- Allow partners from pairs outside the union of original demands.
  Such a partner forces at least one further moved slot. -/
  restricted : Bool

variable {m i j : Nat} {s : Site} {p q : Table} {sites : List Site} {tables : List Table}
  {labels : List Nat} {c : Clause}

/-- Connect each site to an already connected suffix using one
original pair for which both sites need a change. -/
def connects (m : Nat) (labels : List Nat) : List Site → Bool
  | [] => false
  | [_] => true
  | t :: u :: rest =>
    (labels.any fun i => decide (i < m) && t.bad i &&
      (u :: rest).any (fun s => s.bad i)) && connects m labels (u :: rest)

def Extra (m : Nat) (sites : List Site) (tables : List Table) (i : Nat) : Prop :=
  i < m ∧ demand sites i < spent tables i

def Charges (m : Nat) (sites : List Site) (tables : List Table) (labels : List Nat) : Prop :=
  ∃ i ∈ labels, Extra m sites tables i ∧ demand sites i = 1

private theorem common_table (cover : Covers m sites tables) {xs : List Site}
    (sub : ∀ x ∈ xs, x ∈ sites) (links : connects m labels xs = true)
    (unpaid : ¬Charges m sites tables labels) :
    ∃ p ∈ tables, Permutation (2*m) p ∧ ∀ s ∈ xs, s.clean m p := by
  induction xs with
  | nil => simp [connects] at links
  | cons s tail ih =>
    obtain ⟨p, hp, perm, clean⟩ := cover s (sub s (by simp))
    cases tail with
    | nil => exact ⟨p, hp, perm, by simpa using clean⟩
    | cons t ts =>
      rw [connects, Bool.and_eq_true] at links
      obtain ⟨q, hq, pq, rest⟩ := ih (fun x hx => sub x (List.mem_cons_of_mem _ hx)) links.2
      have same : p = q := by
        apply Classical.byContradiction
        intro ne
        obtain ⟨r, hr, tied⟩ := List.any_eq_true.mp links.1
        simp only [Bool.and_eq_true, decide_eq_true_eq, List.any_eq_true] at tied
        obtain ⟨⟨hi, sb⟩, u, hu, ub⟩ := tied
        have need : demand sites r = 1 := ite_eq_left
          (List.any_eq_true.mpr ⟨s, sub s (by simp), sb⟩)
        have a := clean.forced hi sb
        have b := (rest u hu).forced hi ub
        have two : changes p r + changes q r ≤ spent tables r :=
          sum_two (fun v => changes v r) hp hq ne
        exact unpaid ⟨r, hr, ⟨hi, by omega⟩, need⟩
      subst q
      exact ⟨p, hp, perm, fun u hu => (List.mem_cons.mp hu).elim
        (fun e => e ▸ clean) (rest u)⟩

/-- Using a row as the partner of a row from a different original
pair necessarily touches one of its own original slots. -/
private theorem touches (perm : Permutation (2*m) p) {a b : Nat}
    (hb : b < 2*m) (original : a/2 = b/2)
    (split : p a / 2 ≠ p b / 2) : 1 ≤ changes p (p b / 2) := by
  have bound := perm.lt hb
  by_cases eb : p (2*(p b/2)) = 2*(p b/2)
  · by_cases eo : p (2*(p b/2)+1) = 2*(p b/2)+1
    · have fixed (t : Nat) (ht : t/2 = p b/2) : p t = t := by
        by_cases odd : t = 2*(p b/2)+1
        · rw [odd]; exact eo
        · rw [show t = 2*(p b/2) by omega]; exact eb
      have eq : p b = b := (Dual.injective perm bound hb).mp (fixed _ rfl)
      have left := fixed a (by omega)
      omega
    · simp [changes, eb, eo]
  · simp [changes, eb]

def Clause.pick (c : Clause) (sites : List Site) : List Site :=
  c.chain.filterMap fun x => sites[x]?

def Clause.permits (c : Clause) (sites : List Site) (v : Nat) : Bool :=
  c.restricted && decide (v/2 ≠ c.row/2) && (demand sites (v/2) == 0)

def Clause.check (c : Clause) (m : Nat) (sites : List Site) : Bool :=
  let family := c.pick sites
  decide (c.row < 2*m) && (c.chain.all fun x => decide (x < sites.length)) &&
    connects m c.labels family &&
    (List.range (2*m)).all fun v => c.row == v || c.permits sites v ||
      family.any fun u => !(pairEdge u.w u.n c.row v == 0)

theorem Clause.sound (check : c.check m sites = true) (cover : Covers m sites tables) :
    Charges m sites tables c.labels ∨
    (c.restricted = true ∧ ∃ i, Extra m sites tables i ∧ demand sites i = 0) := by
  by_cases paid : Charges m sites tables c.labels
  · exact .inl paid
  right
  simp only [Clause.check, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true, List.mem_range,
    Bool.or_eq_true, beq_iff_eq, List.any_eq_true, Bool.not_eq_true',
    beq_eq_false_iff_ne] at check
  have sub : ∀ x ∈ c.pick sites, x ∈ sites := by
    intro x hx
    obtain ⟨i, _, h⟩ := List.mem_filterMap.mp hx
    exact List.mem_of_getElem? h
  obtain ⟨p, hp, perm, legal⟩ := common_table cover sub check.1.2 paid
  have perfect : Perfect (2*m) (slots m p) := by
    rw [Perfect, endpoints_slots]
    exact perm
  have mem := perfect.mem_iff.mpr (List.mem_range.mpr check.1.1.1)
  obtain ⟨e, he, appear⟩ := List.mem_flatMap.mp mem
  obtain ⟨ha, hb, ne⟩ := perfect.edge he
  obtain ⟨r, hr, rfl⟩ := List.mem_map.mp he
  have ir := List.mem_range.mp hr
  have direct (u : Site) (hu : u ∈ c.pick sites) :
      pairEdge u.w u.n (p (2*r)) (p (2*r+1)) = 0 :=
    (zero_iff ..).mpr (legal u hu r ir)
  have force {a b : Nat} (hb' : b < 2*m)
      (same : a/2 = b/2) (row : c.row = p a) (ne' : p a ≠ p b)
      (safe : ∀ u ∈ c.pick sites, pairEdge u.w u.n (p a) (p b) = 0) :
      c.restricted = true ∧ ∃ i, Extra m sites tables i ∧ demand sites i = 0 := by
    have allowed : c.permits sites (p b) = true := by
      have h := check.2 (p b) (perm.lt hb')
      rcases h with (eq|ok)|⟨u, hu, bad⟩
      · exact False.elim (ne' (row.symm.trans eq))
      · exact ok
      · exact False.elim (bad (by rw [row]; exact safe u hu))
    simp only [Clause.permits, Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq, row] at allowed
    have step := touches perm hb' same (Ne.symm allowed.1.2)
    have sum : changes p (p b/2) ≤ spent tables (p b/2) :=
      sum_mem (fun v => changes v (p b/2)) hp
    have bound := perm.lt hb'
    exact ⟨allowed.1.1, p b/2, ⟨by omega, by omega⟩, allowed.2⟩
  simp only [List.mem_cons, List.not_mem_nil, or_false] at appear
  rcases appear with eq|eq
  · exact force (a := 2*r) (b := 2*r+1) (by omega) (by omega) eq ne direct
  · refine force (a := 2*r+1) (b := 2*r) (by omega) (by omega)
      eq (Ne.symm ne) ?_
    intro u hu
    rw [pairEdge_eq, pairCost_swap, ← pairEdge_eq]
    exact direct u hu

/-! ## Distinct excess charges -/

private def hit (used : List Nat) (i : Nat) : Nat := if i ∈ used then 1 else 0

private theorem count_one (m i : Nat) :
    count m (fun j => if j = i then 1 else 0) = if i < m then 1 else 0 := by
  unfold count
  induction m with
  | zero => simp
  | succ m ih =>
    rw [List.range_succ, List.map_append, List.sum_append, ih]
    simp only [List.map_cons, List.map_nil, List.sum_singleton]
    split <;> split <;> split <;> omega

private theorem hit_count {used : List Nat} (hd : used.Nodup)
    (small : ∀ i ∈ used, i < m) : count m (hit used) = used.length := by
  induction used with
  | nil =>
    unfold count
    induction (List.range m) with
    | nil => rfl
    | cons i xs ih => rw [List.map_cons, List.sum_cons, ih]; simp [hit]
  | cons i xs ih =>
    obtain ⟨fresh, nd⟩ := List.nodup_cons.mp hd
    have he : hit (i :: xs) = fun j => (if j = i then 1 else 0) + hit xs j := by
      funext j
      by_cases eq : j = i
      · subst j; simp [hit, fresh]
      · simp [hit, eq]
    rw [he, count_add, count_one, ite_eq_left (small i (by simp)),
        ih nd (fun j hj => small j (List.mem_cons_of_mem _ hj)), List.length_cons, Nat.add_comm]

private theorem paid_lower (cover : Covers m sites tables) {used : List Nat}
    (nd : used.Nodup) (paid : ∀ i ∈ used, Extra m sites tables i) :
    count m (demand sites) + used.length ≤ cost m tables := by
  rw [← hit_count (m := m) nd (fun i hi => (paid i hi).1), ← count_add, cost_eq]
  apply sum_le
  intro i hi
  unfold hit
  split
  · rename_i h
    exact (paid i h).2
  · simpa using cover.pointwise hi

/-- At each level find a clause whose labels avoid all previously
charged pairs. Recurse once for each possible new label. A restricted
clause can close the last level because it also permits an extra charge
outside the set of demanded pairs. -/
def proves (clauses : List Clause) : Nat → List Nat → Bool
  | 0, _ => true
  | d+1, used => clauses.any fun c =>
    (!c.restricted || d == 0) &&
    c.labels.all fun i => decide (i ∉ used) && proves clauses d (i :: used)

private theorem proves_lower (cover : Covers m sites tables) {clauses : List Clause}
    (valid : ∀ c ∈ clauses, c.check m sites = true) {used : List Nat} (nd : used.Nodup)
    (paid : ∀ i ∈ used, Extra m sites tables i ∧ demand sites i = 1)
    {depth : Nat} (ok : proves clauses depth used = true) :
    count m (demand sites) + used.length + depth ≤ cost m tables := by
  induction depth generalizing used with
  | zero => exact paid_lower cover nd fun i hi => (paid i hi).1
  | succ d ih =>
    rw [proves, List.any_eq_true] at ok
    obtain ⟨c, hc, mark⟩ := ok
    simp only [Bool.and_eq_true, Bool.or_eq_true, Bool.not_eq_true', beq_iff_eq,
      List.all_eq_true, decide_eq_true_eq] at mark
    rcases Clause.sound (valid c hc) cover with split|⟨restricted, i, extra, idle⟩
    · obtain ⟨i, hi, flag⟩ := split
      obtain ⟨fresh, next⟩ := mark.2 i hi
      have h := ih (used := i :: used) (List.nodup_cons.mpr ⟨fresh, nd⟩)
        (fun j hj => (List.mem_cons.mp hj).elim (fun eq => eq ▸ flag) (paid j)) next
      rw [List.length_cons] at h
      omega
    · have last : d = 0 := mark.1.resolve_left (by simp [restricted])
      have fresh : i ∉ used := fun h => by have := (paid i h).2; omega
      have h := paid_lower cover (used := i :: used) (List.nodup_cons.mpr ⟨fresh, nd⟩)
        (fun j hj => (List.mem_cons.mp hj).elim (fun eq => eq ▸ extra) (fun h => (paid j h).1))
      rw [List.length_cons] at h
      omega

theorem clauses_lower (cover : Covers m sites tables) {clauses : List Clause}
    (valid : ∀ c ∈ clauses, c.check m sites = true)
    {depth : Nat} (ok : proves clauses depth [] = true) :
    count m (demand sites) + depth ≤ cost m tables := by
  exact proves_lower cover valid (by simp) (by simp) ok

def verify (m : Nat) (sites : List Site) (tables : List Table)
    (clauses : List Clause) (depth : Nat) : Bool :=
  primal m sites tables && (cost m tables == count m (demand sites) + depth) &&
  (clauses.all fun c => c.check m sites) && proves clauses depth []

/-- An attained lower bound on total movement across an unrestricted
set of orders, with exactness on every activation row at every site. -/
theorem verify_optimal {clauses : List Clause} {depth : Nat}
    (h : verify m sites tables clauses depth = true) {z : Int} (hz : Pair.U8 z) :
    (∀ s ∈ sites, ∃ p, tables[s.owner]? = some p ∧
      Permutation (2*m) p ∧ Dual.Exact s.w m s.n p z) ∧
    ∀ others, ExactCover m sites others z → cost m tables ≤ cost m others := by
  simp only [verify, Bool.and_eq_true, beq_iff_eq, List.all_eq_true] at h
  obtain ⟨⟨⟨ok, paid⟩, valid⟩, lower⟩ := h
  obtain ⟨⟨_, hk, _⟩, selected⟩ := primal_spec ok
  constructor
  · intro s hs
    obtain ⟨_, _, p, lookup, perm, clean⟩ := selected s hs
    exact ⟨p, lookup, perm, (Dual.exact_iff perm hk hz).mpr clean⟩
  · intro others cover
    rw [paid]
    refine clauses_lower ?_ valid lower
    intro s hs
    obtain ⟨p, hp, perm, ex⟩ := cover s hs
    exact ⟨p, hp, perm, (Dual.exact_iff perm hk hz).mp ex⟩

end Quantization.Order.Cover
