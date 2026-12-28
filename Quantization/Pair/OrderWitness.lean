import Quantization.Pair.OrderClauses
import Quantization.Pair.Zero

/-!
# Sparse lower bounds for assigning sites to shared orders

A witness identifies a site, a column and two signed weights. It can
force a change in one original pair, link two sites through a common
demand, or prevent one row from choosing a particular partner. All
conclusions hold for every completion of the unwitnessed matrix entries.
-/

namespace Quantization.Order.Cover.Witness

open Assignment Pair

/-- A 48-bit little-endian record stores two signed bytes, a 24-bit
column index and an 8-bit index into the list of sites. -/
def source (t : Nat) : Nat := (t >>> 40) % 256
def column (t : Nat) : Nat := (t >>> 16) % 16777216
def left (t : Nat) := Packed.s t
def right (t : Nat) := Packed.s (t >>> 8)
def conflict (t : Nat) := decide (¬ Safe (left t) (right t))

/-- The record points to actual bytes at the two indicated rows. -/
def Binds (sites : List Site) (i j t : Nat) : Prop :=
  ∃ s, sites[source t]? = some s ∧ column t < s.n ∧
    weight s.w s.n i (column t) = left t ∧ weight s.w s.n j (column t) = right t

variable {sites : List Site} {s u : Site} {i j t m : Nat} {tables : List Table}

theorem Binds.unsafeAt (h : Binds sites i j t) (bad : conflict t = true) :
    ∃ s, sites[source t]? = some s ∧ pairEdge s.w s.n i j ≠ 0 := by
  obtain ⟨s, atSite, hc, a, b⟩ := h
  refine ⟨s, atSite, fun safe => (of_decide_eq_true bad) ?_⟩
  rw [← a, ← b]
  exact (zero_iff ..).mp safe _ hc

theorem Binds.forced (h : Binds sites (2*i) (2*i+1) t) (bad : conflict t = true) :
    ∃ s, sites[source t]? = some s ∧ s.bad i = true := by
  obtain ⟨s, loc, fail⟩ := h.unsafeAt bad
  exact ⟨s, loc, by simp [Site.bad, fail]⟩

/-- Process 32 records per literal. Zero is an omitted witness. -/
abbrev Stream := List Nat

def record (data : Stream) (i : Nat) : Nat :=
  ((data.getD (i/32) 0) >>> (48*(i%32))) % 281474976710656

def mark (data : Stream) (i : Nat) := if record data i = 0 then 0 else 1

def demandOK (m : Nat) (data : Stream) : Bool :=
  (List.range m).all fun i => record data i == 0 || conflict (record data i)

def Demands (m : Nat) (data : Stream) (sites : List Site) : Prop :=
  ∀ i < m, record data i ≠ 0 → Binds sites (2*i) (2*i+1) (record data i)

variable {data : Stream}

theorem mark_le (ok : demandOK m data = true) (h : Demands m data sites) (hi : i < m) :
    mark data i ≤ demand sites i := by
  unfold mark
  split
  · exact Nat.zero_le _
  · rename_i used
    simp only [demandOK, List.all_eq_true, List.mem_range, Bool.or_eq_true, beq_iff_eq] at ok
    obtain ⟨s, loc, bad⟩ := (h i hi used).forced ((ok i hi).resolve_left used)
    rw [demand, ite_eq_left (List.any_eq_true.mpr ⟨s, List.mem_of_getElem? loc, bad⟩)]
    exact Nat.le_refl _

theorem clean_cover (hk : m ≤ 8192) {z : Int} (hz : U8 z)
    (h : ExactCover m sites tables z) : Covers m sites tables := by
  intro s hs
  obtain ⟨p, hp, perm, exact⟩ := h s hs
  exact ⟨p, hp, perm, (Dual.exact_iff perm hk hz).mp exact⟩

/-- A lower bound for all choices of tables (even their number) and
every possible assignment of the sites to them. -/
def Bound (m r : Nat) (binding : List Site → Prop) : Prop :=
  ∀ sites, binding sites → ∀ z, U8 z → ∀ tables, ExactCover m sites tables z → r ≤ cost m tables

theorem base {r : Nat} (hk : m ≤ 8192) (ok : demandOK m data = true)
    (eq : count m (mark data) = r) : Bound m r (Demands m data) := by
  intro sites h z hz tables cover
  rw [← eq]
  exact Nat.le_trans (sum_le (fun _ hi => mark_le ok h hi)) (clean_cover hk hz cover).base

/-- A bit mask for frequent site membership queries. -/
def mask : List Nat → Nat
  | [] => 0
  | i :: xs => (1 <<< i) ||| mask xs

def member (xs : List Nat) (i : Nat) : Bool := ((mask xs >>> i) % 2 == 1)

theorem member_iff {xs : List Nat} : member xs i = true ↔ i ∈ xs := by
  have bits : member xs i = true ↔ (mask xs).testBit i = true := by
    simp [member, Nat.testBit_eq_decide_div_mod_eq, Nat.shiftRight_eq_div_pow]
  rw [bits]
  clear bits
  induction xs with
  | nil => simp [mask]
  | cons a xs ih =>
    simp only [mask, Nat.testBit_or, Nat.one_shiftLeft, Nat.testBit_two_pow, Bool.or_eq_true,
      decide_eq_true_eq, List.mem_cons, ih]
    rw [eq_comm (a := a)]

/-- Two sites both have a risk on the indicated original pair. -/
structure Link where
  label : Nat
  a : Nat
  b : Nat

def Link.ok (e : Link) (m : Nat) : Bool :=
  decide (e.label < m) && conflict e.a && conflict e.b

def Link.BoundTo (e : Link) (sites : List Site) : Prop :=
  Binds sites (2*e.label) (2*e.label+1) e.a ∧ Binds sites (2*e.label) (2*e.label+1) e.b

theorem Link.forced {e : Link} (ok : e.ok m = true) (h : e.BoundTo sites)
    (a : sites[source e.a]? = some s) (b : sites[source e.b]? = some u) :
    e.label < m ∧ s.bad e.label = true ∧ u.bad e.label = true := by
  simp only [Link.ok, Bool.and_eq_true, decide_eq_true_eq] at ok
  obtain ⟨p, hp, leftBad⟩ := h.1.forced ok.1.2
  obtain ⟨q, hq, rightBad⟩ := h.2.forced ok.2
  rw [a, Option.some.injEq] at hp
  rw [b, Option.some.injEq] at hq
  exact ⟨ok.1.1, hp.symm ▸ leftBad, hq.symm ▸ rightBad⟩

end Quantization.Order.Cover.Witness
