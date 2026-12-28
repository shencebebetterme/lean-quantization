import Quantization.Pair.OrderWitness

/-!
# Sparse certificates for incompatible connected subfamilies

Each nonterminal site in a chain has one witnessed tie to a later site.
Partner exclusions are individual pairs of signed bytes. A restricted
clause may leave possible donors outside the witnessed demands. Should
a completion create even one new demand, an unrestricted proof shorter
by one step supplies the same final lower bound.
-/

namespace Quantization.Order.Cover.Witness

open Assignment Pair

structure Family where
  clause : Clause
  links : List Link
  blocked : Stream

namespace Family

def joins (m : Nat) (labels : List Nat) : List Nat → List Link → Bool
  | [_], [] => true
  | x :: y :: xs, e :: es =>
      e.ok m && labels.contains e.label && source e.a == x &&
      (y :: xs).contains (source e.b) && joins m labels (y :: xs) es
  | _, _ => false

def permits (f : Family) (data : Stream) (j : Nat) :=
  f.clause.restricted && decide (j/2 ≠ f.clause.row/2) && (mark data (j/2) == 0)

def check (f : Family) (m : Nat) (data : Stream) : Bool :=
  decide (f.clause.row < 2*m) && joins m f.clause.labels f.clause.chain f.links &&
  (List.range (2*m)).all fun j => f.clause.row == j || f.permits data j ||
    (conflict (record f.blocked j) && member f.clause.chain (source (record f.blocked j)))

def BoundTo (f : Family) (m : Nat) (data : Stream) (sites : List Site) : Prop :=
  (∀ x ∈ f.clause.chain, x < sites.length) ∧
  (∀ e ∈ f.links, e.BoundTo sites) ∧
  ∀ j < 2*m, f.clause.row ≠ j → f.permits data j = false →
    Binds sites f.clause.row j (record f.blocked j)

variable {m : Nat} {labels xs : List Nat} {es : List Link} {sites : List Site}
  {data : Stream} {f : Family}

private theorem connected (ok : joins m labels xs es = true)
    (small : ∀ x ∈ xs, x < sites.length) (h : ∀ e ∈ es, e.BoundTo sites) :
    connects m labels (xs.filterMap fun i => sites[i]?) = true := by
  induction xs generalizing es with
  | nil => cases es <;> simp [joins] at ok
  | cons x xs ih =>
    have sx := small x (by simp)
    have hx := List.getElem?_eq_getElem sx
    cases xs with
    | nil => simp [hx, connects]
    | cons y ys =>
      cases es with
      | nil => simp [joins] at ok
      | cons e es =>
        rw [joins] at ok
        simp only [Bool.and_eq_true, List.contains_iff_mem, beq_iff_eq] at ok
        obtain ⟨⟨⟨⟨valid, label⟩, here⟩, later⟩, tail⟩ := ok
        have rest := ih tail (fun i hi => small i (List.mem_cons_of_mem _ hi))
          (fun a ha => h a (List.mem_cons_of_mem _ ha))
        have links : labels.any (fun i => decide (i < m) && sites[x].bad i &&
            ((y :: ys).filterMap fun j => sites[j]?).any fun s => s.bad i) = true := by
          have hb := List.getElem?_eq_getElem (small _ (List.mem_cons_of_mem _ later))
          obtain ⟨lt, a, b⟩ := Link.forced valid (h _ (by simp)) (by rwa [here]) hb
          refine List.any_eq_true.mpr ⟨e.label, label, ?_⟩
          simp only [Bool.and_eq_true, decide_eq_true_eq, List.any_eq_true]
          exact ⟨⟨lt, a⟩, _, List.mem_filterMap.mpr ⟨_, later, hb⟩, b⟩
        have hy := List.getElem?_eq_getElem (small y (by simp))
        simp only [List.filterMap_cons, hx, hy] at links rest ⊢
        rw [connects, Bool.and_eq_true]
        exact ⟨links, rest⟩

theorem valid (ok : f.check m data = true) (bind : f.BoundTo m data sites)
    (complete : f.clause.restricted = true → ∀ i < m, mark data i = demand sites i) :
    f.clause.check m sites = true := by
  simp only [check, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true, List.mem_range,
    Bool.or_eq_true, beq_iff_eq, member_iff] at ok
  simp only [Clause.check, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true, List.mem_range,
    Bool.or_eq_true, beq_iff_eq, List.any_eq_true, Bool.not_eq_true', beq_eq_false_iff_ne]
  refine ⟨⟨⟨ok.1.1, bind.1⟩, connected ok.1.2 bind.1 bind.2.1⟩, fun j hj => ?_⟩
  by_cases same : f.clause.row = j
  · exact .inl (.inl same)
  by_cases free : f.permits data j = true
  · left
    right
    simp only [permits, Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq] at free
    simp only [Clause.permits, Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq]
    exact ⟨free.1, (complete free.1.1 _ (by omega)).symm.trans free.2⟩
  right
  obtain ⟨unsafePair, allowed⟩ := (ok.2 j hj).resolve_left (fun e => e.elim same free)
  obtain ⟨s, loc, bad⟩ := (bind.2.2 j hj same (Bool.eq_false_iff.mpr free)).unsafeAt unsafePair
  exact ⟨s, List.mem_filterMap.mpr ⟨_, allowed, loc⟩, bad⟩


def Sound (m : Nat) (data : Stream) (fs : List Family) : Prop :=
  ∀ f ∈ fs, f.check m data = true

def BindsAll (m : Nat) (data : Stream) (fs : List Family) (sites : List Site) : Prop :=
  Demands m data sites ∧ ∀ f ∈ fs, f.BoundTo m data sites

variable {fs : List Family}

theorem cons (one : f.check m data = true) (rest : Sound m data fs) :
    Sound m data (f :: fs) := by
  intro t ht
  exact (List.mem_cons.mp ht).elim (fun eq => eq ▸ one) (rest t)

theorem nil : Sound m data [] := by intro _ h; cases h

private theorem pointwise {a b : Nat → Nat} (le : ∀ i < m, a i ≤ b i)
    (eq : count m a = count m b) : ∀ i < m, a i = b i := by
  induction m with
  | zero => simp
  | succ m ih =>
    have prev : ∀ i < m, a i ≤ b i := fun i hi => le i (by omega)
    have hl := sum_le prev
    have last := le m (by omega)
    have step : count m a + a m = count m b + b m := by
      unfold count at *
      simpa only [List.range_succ, List.map_append, List.sum_append, List.map_cons, List.map_nil,
        List.sum_singleton] using eq
    intro i hi
    by_cases final : i = m
    · subst i; omega
    · exact ih prev (by omega) i (by omega)

def clauses (fs : List Family) := fs.map Family.clause

def fallback (fs : List Family) := (clauses fs).filter fun c => !c.restricted

/-- No evidence is needed for the absence of further demands. If even
one additional demand exists in the actual matrices, use a proof one
step shorter with only unrestricted clauses. -/
theorem lower {depth r : Nat} (hk : m ≤ 8192) (ok : demandOK m data = true)
    (all : Sound m data fs)
    (strong : proves (clauses fs) depth [] = true)
    (weak : proves (fallback fs) (depth-1) [] = true)
    (eq : count m (mark data) + depth = r) : Bound m r (BindsAll m data fs) := by
  intro sites binding z hz tables exact
  have cover := clean_cover hk hz exact
  have le : ∀ i < m, mark data i ≤ demand sites i := fun _ hi => mark_le ok binding.1 hi
  have base := sum_le le
  by_cases tight : count m (mark data) = count m (demand sites)
  · rw [← eq, tight]
    refine clauses_lower cover ?_ strong
    intro c hc
    obtain ⟨f, hf, rfl⟩ := List.mem_map.mp hc
    exact valid (all f hf) (binding.2 f hf) (fun _ => pointwise le tight)
  · have verified : ∀ c ∈ fallback fs, c.check m sites = true := by
      intro c hc
      obtain ⟨mem, flag⟩ := List.mem_filter.mp hc
      obtain ⟨f, hf, rfl⟩ := List.mem_map.mp mem
      refine valid (all f hf) (binding.2 f hf) ?_
      intro restricted
      simp [restricted] at flag
    have := clauses_lower cover verified weak
    omega

end Family
end Quantization.Order.Cover.Witness
