import Quantization.Pair.OrderWitnessCount
import Quantization.Pair.OrderPackedDual

/-!
# Composing full layout checks with sparse sharing lower bounds

Split a wide site into column panels as needed for independent replay.
Every panel must use the same order. The cost is charged once for each
table in the schedule, including a table serving several sites.
-/

namespace Quantization.Order.Cover.Witness

open Assignment Pair SIMD

structure Panel where
  n : Nat
  chunks : List (List Nat)

structure Plan where
  updates : List (Nat × Nat)
  moves : Nat

def Plan.order (p : Plan) : Cover.Table := gather p.updates

/-- All columns of the actual site are represented byte for byte. The
panels need not have the same width or be checked in any fixed order. -/
def Columns (m : Nat) (s : Site) (panels : List Panel) : Prop :=
  ∀ j < s.n, ∃ b ∈ panels, ∃ t < b.n, ∀ i < 2*m,
    weight s.w s.n i j = weight (unpack m b.n (row b.chunks)) b.n i t

def Represents (m : Nat) (s : Site) (p : Plan) : Prop :=
  0 < s.n ∧ s.w.size = 2*m*s.n ∧
  ∃ panels, Columns m s panels ∧ ∀ b ∈ panels, Layout m b.n b.chunks p.updates p.moves

/-- Every used order has a site, every site has the advertised owner,
and every site is covered by independently checked columns. -/
def Schedule (m : Nat) (sites : List Site) (plans : List Plan) : Prop :=
  (∀ p ∈ plans, ∃ s ∈ sites, plans[s.owner]? = some p) ∧
  ∀ s ∈ sites, ∃ p, plans[s.owner]? = some p ∧ Represents m s p

variable {m r : Nat} {s : Site} {p : Plan} {sites : List Site} {plans : List Plan}

theorem Represents.valid (h : Represents m s p) :
    m ≤ 8192 ∧ Permutation (2*m) p.order ∧ moved m p.order = p.moves ∧ s.clean m p.order := by
  obtain ⟨hn, _, panels, columns, all⟩ := h
  obtain ⟨b, hb, _⟩ := columns 0 hn
  obtain ⟨ok, cost⟩ := all b hb
  obtain ⟨⟨_, width, _, _⟩, perm, _⟩ := admissible_iff.mp ok
  refine ⟨width, perm, cost, fun i hi j hj => ?_⟩
  obtain ⟨panel, mem, t, ht, same⟩ := columns j hj
  unfold Plan.order
  rw [same _ (perm.lt (by omega : 2*i < 2*m)), same _ (perm.lt (by omega : 2*i+1 < 2*m))]
  exact (admissible_iff.mp (all panel mem).1).2.2 i hi t ht

theorem Schedule.price (h : Schedule m sites plans) (p : Plan) (hp : p ∈ plans) :
    moved m p.order = p.moves := by
  obtain ⟨s, hs, owner⟩ := h.1 p hp
  obtain ⟨q, lookup, valid⟩ := h.2 s hs
  rw [owner, Option.some.injEq] at lookup
  subst q
  exact valid.valid.2.2.1

theorem Schedule.cost_eq (h : Schedule m sites plans) :
    cost m (plans.map Plan.order) = (plans.map Plan.moves).sum := by
  rw [cost, List.map_map]
  exact congrArg List.sum (List.map_congr_left h.price)

theorem Schedule.exact (h : Schedule m sites plans) {z : Int} (hz : U8 z) :
    ExactCover m sites (plans.map Plan.order) z := by
  intro s hs
  obtain ⟨p, hp, selected⟩ := h.2 s hs
  obtain ⟨hk, perm, _, clean⟩ := selected.valid
  exact ⟨p.order, List.mem_map.mpr ⟨p, List.mem_of_getElem? hp, rfl⟩, perm,
    (Dual.exact_iff perm hk hz).mpr clean⟩

/-- It suffices to replay all panels independently, identify their
columns and order owners, and bind the lower-bound witnesses to the same
sites. A competitor can use any collection of orders. -/
theorem optimal {binding : List Site → Prop}
    (lower : Bound m r binding) (same : binding sites)
    (h : Schedule m sites plans) (price : (plans.map Plan.moves).sum = r) :
    cost m (plans.map Plan.order) = r ∧ ∀ z, U8 z →
      ExactCover m sites (plans.map Plan.order) z ∧
      ∀ other, ExactCover m sites other z → r ≤ cost m other :=
  ⟨h.cost_eq.trans price, fun z hz => ⟨h.exact hz, lower sites same z hz⟩⟩

/-- A concrete export can name every order and its cost in the statement.
The remaining hypotheses express the binding of sparse coordinates and
the coverage of the original matrix columns by the layout proofs. -/
def Certified (m r : Nat) (binding : List Site → Prop) (plans : List Plan) : Prop :=
  ∀ sites, binding sites → Schedule m sites plans →
  cost m (plans.map Plan.order) = r ∧ ∀ z, U8 z →
    ExactCover m sites (plans.map Plan.order) z ∧
    ∀ other, ExactCover m sites other z → r ≤ cost m other

theorem Bound.certify {binding : List Site → Prop} (lower : Bound m r binding)
    (price : (plans.map Plan.moves).sum = r) : Certified m r binding plans :=
  fun _ same schedule => optimal lower same schedule price

/-- The supplied orders also attain a minimum number of tables that
actually change at least one position. Identity tables are free here. -/
def Fewest (m k : Nat) (binding : List Site → Prop) (plans : List Plan) : Prop :=
  Needs m k binding ∧ ∀ sites, Schedule m sites plans → copies m (plans.map Plan.order) = k

theorem Needs.certify {k : Nat} {binding : List Site → Prop} (low : Needs m k binding)
    (qty : (plans.map fun p => changed p.moves).sum = k) : Fewest m k binding plans := by
  refine ⟨low, fun sites h => ?_⟩
  rw [copies, List.map_map, ← qty]
  exact congrArg List.sum (List.map_congr_left fun p hp => congrArg changed (h.price p hp))

end Quantization.Order.Cover.Witness
