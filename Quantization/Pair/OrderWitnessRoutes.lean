import Quantization.Pair.OrderWitnessLayout

/-!
# Eliding unnecessary activation orders

At a site with a witnessed unsafe original pair, every exact order must
be nonidentity. At every other site the supplied schedule is required
to use identity. This proves a pointwise minimum, hence a minimum for
any nonnegative per-site costs, such as the width of the activation.
-/

namespace Quantization.Order.Cover.Witness.Route

open Assignment Pair

/-- One entry per site. A zero record makes no demand on the site. -/
abbrev Trace := List (Nat × Nat)

def label (trace : Trace) (i : Nat) := (trace.getD i (0, 0)).1
def token (trace : Trace) (i : Nat) := (trace.getD i (0, 0)).2
def ask (trace : Trace) (i : Nat) := changed (token trace i)

def BoundTo (trace : Trace) (sites : List Site) : Prop :=
  sites.length = trace.length ∧ ∀ i < trace.length, token trace i ≠ 0 →
    Binds sites (2 * label trace i) (2 * label trace i + 1) (token trace i)

/-- Rival assignments can select a different order at every index. -/
abbrev Choice := Nat → Cover.Table

def Exact (m : Nat) (sites : List Site) (choose : Choice) (z : Int) : Prop :=
  ∀ i, ∀ hi : i < sites.length, Permutation (2*m) (choose i) ∧
    Dual.Exact sites[i].w m sites[i].n (choose i) z

def pay (m : Nat) (choose : Choice) (i : Nat) := changed (moved m (choose i))

def select (plans : List Plan) (owners : List Nat) (i : Nat) :=
  plans[owners.getD i 0]?

def choose (plans : List Plan) (owners : List Nat) (i : Nat) : Cover.Table :=
  ((select plans owners i).map Plan.order).getD id

def check (m : Nat) (trace : Trace) (plans : List Plan) (owners : List Nat) : Bool :=
  trace.length == owners.length && (List.range trace.length).all fun i =>
    (token trace i == 0 || (source (token trace i) == i && decide (label trace i < m) &&
      conflict (token trace i))) &&
    ask trace i == changed (((select plans owners i).map Plan.moves).getD 0)

/-- The lower bound needs only one unsafe pair per charged site. For
attainment we also check the assigned orders on all their site columns. -/
def Least (m r : Nat) (trace : Trace) (plans : List Plan) (owners : List Nat) : Prop :=
  (∀ sites, BoundTo trace sites → ∀ z, U8 z → ∀ other, Exact m sites other z →
    r ≤ count sites.length (pay m other) ∧ ∀ i < sites.length, ask trace i ≤ pay m other i) ∧
  (∀ sites, sites.map Site.owner = owners → Schedule m sites plans →
    (∀ z, U8 z → Exact m sites (choose plans owners) z) ∧
    count sites.length (pay m (choose plans owners)) = r ∧
    ∀ i < sites.length, pay m (choose plans owners) i = ask trace i)

variable {m r : Nat} {trace : Trace} {sites : List Site} {plans : List Plan} {owners : List Nat}

theorem least (hk : m ≤ 8192) (ok : check m trace plans owners = true)
    (qty : count trace.length (ask trace) = r) : Least m r trace plans owners := by
  simp only [check, Bool.and_eq_true, beq_iff_eq, List.all_eq_true, List.mem_range,
    Bool.or_eq_true, decide_eq_true_eq] at ok
  constructor
  · intro sites bind z hz other exact
    have lower : ∀ i < sites.length, ask trace i ≤ pay m other i := by
      intro i hi
      have lt : i < trace.length := bind.1 ▸ hi
      rcases (ok.2 i lt).1 with zero | ⟨⟨index, small⟩, bad⟩
      · simp [ask, zero, changed]
      by_cases zero : token trace i = 0
      · simp [ask, zero, changed]
      obtain ⟨s, loc, unsafePair⟩ := (bind.2 i lt zero).forced bad
      rw [index, List.getElem?_eq_getElem hi, Option.some.injEq] at loc
      subst s
      have active : sites[i].active m = true :=
        List.any_eq_true.mpr ⟨_, List.mem_range.mpr small, unsafePair⟩
      obtain ⟨perm, dot⟩ := exact i hi
      have clean : sites[i].clean m (other i) := (Dual.exact_iff perm hk hz).mp dot
      have moves := clean.nontrivial active perm
      simp [ask, pay, changed, zero, show moved m (other i) ≠ 0 by omega]
    exact ⟨by rw [← qty, ← bind.1]; exact sum_le lower, lower⟩
  · intro sites ids schedule
    have len : sites.length = trace.length := by rw [ok.1, ← ids, List.length_map]
    have good : ∀ i, ∀ hi : i < sites.length, pay m (choose plans owners) i = ask trace i ∧
        Permutation (2*m) (choose plans owners i) ∧
        sites[i].clean m (choose plans owners i) := by
      intro i hi
      obtain ⟨p, loc, valid⟩ := schedule.2 _ (List.getElem_mem hi)
      obtain ⟨_, perm, price, safe⟩ := valid.valid
      have pick : select plans owners i = some p := by
        rw [select, ← ids, List.getD_eq_getElem?_getD, List.getElem?_map,
          List.getElem?_eq_getElem hi]
        exact loc
      rw [pay, choose, pick, Option.map_some, Option.getD_some]
      refine ⟨?_, perm, safe⟩
      rw [price, (ok.2 i (by omega)).2, pick]
      rfl
    refine ⟨fun z hz i hi => ⟨(good i hi).2.1, (Dual.exact_iff (good i hi).2.1 hk hz).mpr
      (good i hi).2.2⟩, ?_, fun i hi => (good i hi).1⟩
    rw [← qty, ← len]
    exact congrArg List.sum (List.map_congr_left fun i hi => (good i (List.mem_range.mp hi)).1)

theorem Least.weighted (h : Least m r trace plans owners) (bind : BoundTo trace sites)
    (ids : sites.map Site.owner = owners) (schedule : Schedule m sites plans) (weight : Nat → Nat)
    {z : Int} (hz : U8 z) {other : Choice} (exact : Exact m sites other z) :
    count sites.length (fun i => weight i * pay m (choose plans owners) i) ≤
      count sites.length (fun i => weight i * pay m other i) := by
  apply sum_le
  intro i hi
  rw [(h.2 sites ids schedule).2.2 i hi]
  exact Nat.mul_le_mul_left _ ((h.1 sites bind z hz other exact).2 i hi)

end Quantization.Order.Cover.Witness.Route
