import Quantization.Pair.OrderWitnessStar
import Quantization.Pair.OrderWitnessFamily

/-!
# Fewest nonidentity tables

A site with an unsafe original pair cannot use identity. If no order
can serve all such sites, any cover needs at least two nonidentity
tables. This cost ignores identities that a compiler can elide.
-/

namespace Quantization.Order.Cover.Witness

open Assignment Pair

def changed (n : Nat) := if n = 0 then 0 else 1

def copies (m : Nat) (tables : List Cover.Table) :=
  (tables.map fun p => changed (moved m p)).sum

theorem copies_eq (m : Nat) (tables : List Cover.Table) :
    copies m tables = (tables.filter fun p => moved m p != 0).length := by
  rw [← List.countP_eq_length_filter]
  unfold copies
  induction tables with
  | nil => rfl
  | cons a xs ih =>
    rw [List.map_cons, List.sum_cons, List.countP_cons, ih, Nat.add_comm]
    by_cases h : moved m a = 0 <;> simp [changed, h]

def Needs (m k : Nat) (binding : List Site → Prop) : Prop :=
  ∀ sites, binding sites → ∀ z, U8 z → ∀ tables, ExactCover m sites tables z → k ≤ copies m tables

variable {m k r i : Nat} {binding : List Site → Prop} {sites : List Site} {tables : List Cover.Table}

theorem none_needed : Needs m 0 binding :=
  fun _ _ _ _ _ _ => Nat.zero_le _

theorem Bound.one (lower : Bound m r binding) (positive : 0 < r) : Needs m 1 binding := by
  intro sites matchSites z hz tables exact
  have paid : 0 < cost m tables := Nat.lt_of_lt_of_le positive (lower sites matchSites z hz tables exact)
  obtain ⟨n, hn, gt⟩ := List.sum_pos_iff_exists_pos_nat.mp paid
  obtain ⟨p, hp, rfl⟩ := List.mem_map.mp hn
  have le := sum_mem (fun q => changed (moved m q)) hp
  rw [changed, ite_eq_right (Nat.ne_of_gt gt)] at le
  exact le

/-- Even a single witnessed demand costs two moved slots. The order
serving that site is a permutation, regardless of any unused tables. -/
theorem nontrivial {data : Stream} (hk : m ≤ 8192) (ok : demandOK m data = true)
    (positive : 0 < count m (mark data)) : Bound m 2 (Demands m data) := by
  intro sites matchSites z hz tables exact
  obtain ⟨n, hn, paid⟩ := List.sum_pos_iff_exists_pos_nat.mp positive
  obtain ⟨i, hi, rfl⟩ := List.mem_map.mp hn
  have forced := Nat.lt_of_lt_of_le paid (mark_le ok matchSites (List.mem_range.mp hi))
  have existsBad : (sites.any fun s => s.bad i) = true := by
    apply Decidable.byContradiction
    intro absent
    rw [demand, ite_eq_right absent] at forced
    exact Nat.lt_irrefl _ forced
  obtain ⟨s, hs, bad⟩ := List.any_eq_true.mp existsBad
  obtain ⟨p, hp, perm, valid⟩ := clean_cover hk hz exact s hs
  exact Nat.le_trans (valid.nontrivial (List.any_eq_true.mpr ⟨i, hi, bad⟩) perm)
    (sum_mem (moved m) hp)

theorem two (obstruction : blocked m sites i = true) (cover : Covers m sites tables) :
    2 ≤ copies m tables := by
  have identity : Permutation (2*m) id := by simp [Permutation]
  obtain ⟨s, hs, active, _⟩ := blocked_spec obstruction identity
  obtain ⟨p, hp, perm, valid⟩ := cover s hs
  obtain ⟨t, ht, also, failed⟩ := blocked_spec obstruction perm
  obtain ⟨q, hq, pq, other⟩ := cover t ht
  have diff : p ≠ q := fun eq => failed (eq ▸ other)
  have le := sum_two (fun u => changed (moved m u)) hp hq diff
  have := valid.nontrivial active perm
  have := other.nontrivial also pq
  rw [changed, changed, ite_eq_right (by omega), ite_eq_right (by omega)] at le
  exact le

theorem Star.two_needed {w : Star} {data : Stream} (hk : m ≤ 8192) (ok : w.check m data = true) :
    Needs m 2 (w.BoundTo m data) :=
  fun _ h _ hz _ exact => two (Star.obstruction ok h) (clean_cover hk hz exact)

namespace Family

private theorem active_chain {labels : List Nat} {xs : List Site}
    (ok : connects m labels xs = true) (long : 2 ≤ xs.length) :
    ∀ u ∈ xs, u.active m = true := by
  induction xs with
  | nil => simp at long
  | cons a xs ih =>
    cases xs with
    | nil => simp at long
    | cons b ys =>
      rw [connects, Bool.and_eq_true] at ok
      obtain ⟨i, _, valid⟩ := List.any_eq_true.mp ok.1
      simp only [Bool.and_eq_true, decide_eq_true_eq, List.any_eq_true] at valid
      obtain ⟨⟨hi, need⟩, t, ht, shared⟩ := valid
      intro s hs
      rcases List.mem_cons.mp hs with rfl | later
      · exact List.any_eq_true.mpr ⟨i, List.mem_range.mpr hi, need⟩
      · by_cases tail : 2 ≤ (b :: ys).length
        · exact ih ok.2 tail s later
        · have short : ys = [] := by simpa using tail
          subst ys
          simp only [List.mem_singleton] at later ht
          subst s; subst t
          exact List.any_eq_true.mpr ⟨i, List.mem_range.mpr hi, shared⟩

private theorem picked_length {xs : List Nat} (h : ∀ i ∈ xs, i < sites.length) :
    (xs.filterMap fun i => sites[i]?).length = xs.length := by
  induction xs with
  | nil => rfl
  | cons a xs ih =>
    simp only [List.filterMap_cons, List.getElem?_eq_getElem (h a (by simp)), List.length_cons]
    rw [ih (fun i hi => h i (List.mem_cons_of_mem _ hi))]

private theorem obstruction {c : Clause} (ok : c.check m sites = true)
    (direct : c.restricted = false) (long : 2 ≤ c.chain.length) :
    Cover.blocked m sites c.row = true := by
  simp only [Clause.check, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true, List.mem_range,
    Bool.or_eq_true, beq_iff_eq, List.any_eq_true, Clause.permits, direct, Bool.false_and,
    Bool.false_eq_true, or_false] at ok
  obtain ⟨⟨⟨row, small⟩, joined⟩, partners⟩ := ok
  have len : (c.pick sites).length = c.chain.length := picked_length small
  simp only [Cover.blocked, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true, List.mem_range,
    Bool.or_eq_true, beq_iff_eq, List.any_eq_true, List.mem_filter]
  refine ⟨row, fun j hj => ?_⟩
  rcases partners j hj with same | ⟨s, hs, bad⟩
  · exact .inl same
  right
  refine ⟨s, ⟨?_, active_chain joined (by omega) s hs⟩, bad⟩
  obtain ⟨i, _, loc⟩ := List.mem_filterMap.mp hs
  exact List.mem_of_getElem? loc

theorem two_needed {fs : List Family} {data : Stream} (hk : m ≤ 8192) (ok : Sound m data fs)
    (cert : (fs.any fun f => !f.clause.restricted && decide (2 ≤ f.clause.chain.length)) = true) :
    Needs m 2 (BindsAll m data fs) := by
  intro sites binding z hz tables exact
  obtain ⟨f, hf, eligible⟩ := List.any_eq_true.mp cert
  simp only [Bool.and_eq_true, Bool.not_eq_true', decide_eq_true_eq] at eligible
  have full := valid (ok f hf) (binding.2 f hf) (by simp [eligible.1])
  exact two (obstruction full eligible.1 eligible.2) (clean_cover hk hz exact)

end Family
end Quantization.Order.Cover.Witness
