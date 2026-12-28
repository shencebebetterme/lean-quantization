import Quantization.Pair.OrderWitness

/-!
# A sparse star obstruction for shared orders

Two witnessed common demands link each selected site to the center.
A separate family of active sites collectively rules out every partner
of the given row. The same sparse certificate works for any completion
of the remaining bytes.
-/

namespace Quantization.Order.Cover.Witness

open Assignment Pair

structure Star where
  center : Nat
  row : Nat
  ties : List (Link × Link)
  active : List (Nat × Nat)
  blocked : Stream

namespace Star

def tiesOK (w : Star) (m : Nat) : Bool :=
  w.ties.all fun e => e.1.ok m && e.2.ok m && !(e.1.label == e.2.label) &&
    source e.1.a == w.center && source e.2.a == w.center && source e.1.b == source e.2.b

def check (w : Star) (m : Nat) (data : Stream) : Bool :=
  decide (w.row < 2*m) && w.tiesOK m &&
  (w.active.all fun e => decide (e.1 < m) && conflict e.2) &&
  ((List.range m).all fun i => record data i == 0 ||
    (conflict (record data i) && member (w.ties.map fun e => source e.1.b) (source (record data i)))) &&
  ((List.range (2*m)).all fun j => w.row == j ||
    (conflict (record w.blocked j) &&
      member (w.active.map fun e => source e.2) (source (record w.blocked j))))

def BoundTo (w : Star) (m : Nat) (data : Stream) (sites : List Site) : Prop :=
  w.center < sites.length ∧ Demands m data sites ∧
  (∀ e ∈ w.ties, e.1.BoundTo sites ∧ e.2.BoundTo sites) ∧
  (∀ e ∈ w.active, Binds sites (2*e.1) (2*e.1+1) e.2) ∧
  (∀ j < 2*m, w.row ≠ j → Binds sites w.row j (record w.blocked j))

variable {m i : Nat} {w : Star} {data : Stream} {sites : List Site} {s u : Site}

private theorem tied (ok : w.tiesOK m = true)
    (bind : ∀ e ∈ w.ties, e.1.BoundTo sites ∧ e.2.BoundTo sites)
    (center : sites[w.center]? = some s) (other : sites[i]? = some u)
    (mem : i ∈ w.ties.map fun e => source e.1.b) : u ∈ linked m s sites := by
  obtain ⟨⟨a,b⟩, inList, rfl⟩ := List.mem_map.mp mem
  simp only [tiesOK, List.all_eq_true, Bool.and_eq_true, beq_iff_eq, Bool.not_eq_true',
    beq_eq_false_iff_ne] at ok
  obtain ⟨⟨⟨⟨⟨ha, hb⟩, diff⟩, ca⟩, cb⟩, same⟩ := ok _ inList
  obtain ⟨i, si, ui⟩ := Link.forced ha (bind _ inList).1 (by rwa [ca]) other
  obtain ⟨j, sj, uj⟩ := Link.forced hb (bind _ inList).2 (by rwa [cb]) (by rwa [← same])
  refine List.mem_filter.mpr ⟨List.mem_of_getElem? other, decide_eq_true ?_⟩
  have both := sum_two (common s u) (List.mem_range.mpr i) (List.mem_range.mpr j) diff
  simpa only [common, si, ui, sj, uj, Bool.true_and, ↓reduceIte, count] using both

theorem obstruction (ok : w.check m data = true) (h : w.BoundTo m data sites) :
    Cover.blocked m sites w.row = true := by
  obtain ⟨_, _, _, active, avoid⟩ := h
  simp only [check, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true, List.mem_range,
    Bool.or_eq_true, beq_iff_eq, member_iff] at ok
  obtain ⟨⟨⟨⟨row, _⟩, activity⟩, _⟩, blocks⟩ := ok
  simp only [Cover.blocked, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true,
    List.mem_range, Bool.or_eq_true, beq_iff_eq, List.any_eq_true, List.mem_filter,
    Bool.not_eq_true', beq_eq_false_iff_ne]
  refine ⟨row, fun j hj => ?_⟩
  by_cases same : w.row = j
  · exact .inl same
  obtain ⟨unsafePair, admitted⟩ := (blocks j hj).resolve_left same
  obtain ⟨s, loc, bad⟩ := (avoid j hj same).unsafeAt unsafePair
  obtain ⟨e, he, src⟩ := List.mem_map.mp admitted
  obtain ⟨u, loc', need⟩ := (active e he).forced (activity e he).2
  rw [src, loc, Option.some.injEq] at loc'
  subst u
  right
  refine ⟨s, ⟨List.mem_of_getElem? loc, ?_⟩, bad⟩
  exact List.any_eq_true.mpr ⟨e.1, List.mem_range.mpr (activity e he).1, need⟩

theorem lower {r : Nat} (hk : m ≤ 8192) (ok : w.check m data = true)
    (eq : count m (mark data) + 2 = r) : Bound m r (w.BoundTo m data) := by
  intro sites h z hz tables cover
  have block := obstruction ok h
  obtain ⟨center, base, ties, _⟩ := h
  simp only [check, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true, List.mem_range,
    Bool.or_eq_true, beq_iff_eq, member_iff] at ok
  obtain ⟨⟨⟨⟨_, links⟩, _⟩, forced⟩, _⟩ := ok
  rw [← eq]
  apply Nat.le_trans _ ((clean_cover hk hz cover).star (List.getElem_mem center) block)
  apply Nat.add_le_add_right
  apply sum_le
  intro i hi
  unfold mark
  split
  · exact Nat.zero_le _
  · rename_i used
    obtain ⟨conflicts, sourceIn⟩ := (forced i hi).resolve_left used
    obtain ⟨u, loc, bad⟩ := (base i hi used).forced conflicts
    have mem := tied links ties (List.getElem?_eq_getElem center) loc sourceIn
    rw [demand, ite_eq_left (List.any_eq_true.mpr ⟨u, mem, bad⟩)]
    exact Nat.le_refl _

end Star
end Quantization.Order.Cover.Witness
