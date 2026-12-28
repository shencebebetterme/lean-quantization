import Quantization.Audit

/-!
Synthesize a single signed-byte RESCALE for a desired function. For each
shift the floor and clipping inequalities induce an interval of legal
multipliers. Intersect 256 intervals instead of enumerating billions of
multipliers. The source may even be an independently supplied lookup table.
-/

namespace Quantization.Fit

/-- Closed integer interval. Reversed endpoints encode the empty set. -/
structure Interval where
  lo : Int
  hi : Int
  deriving Repr, DecidableEq

def Interval.contains (i : Interval) (m : Int) : Prop := i.lo ≤ m ∧ m ≤ i.hi

def Interval.meet (i j : Interval) : Interval := ⟨max i.lo j.lo, min i.hi j.hi⟩

theorem Interval.meet_iff (i j : Interval) (m : Int) :
    (i.meet j).contains m ↔ i.contains m ∧ j.contains m := by
  simp only [contains, meet]
  omega

def domain : Interval := ⟨1, 2147483647⟩

def empty : Interval := ⟨1, 0⟩

theorem empty_iff (m : Int) : ¬empty.contains m := by
  simp only [empty, Interval.contains]
  omega

/-- Intersect the domain with a single lower bound `t ≤ v*m`.
    Negation and floor division implement exact signed ceiling division. -/
def lower (v t : Int) : Interval :=
  if 0 < v then ⟨max 1 (-((-t) / v)), 2147483647⟩
  else if v < 0 then ⟨1, min 2147483647 ((-t) / (-v))⟩
  else if t ≤ 0 then domain else empty

theorem lower_iff (v t m : Int) :
    (lower v t).contains m ↔ domain.contains m ∧ t ≤ v * m := by
  simp only [lower, Interval.contains, domain, empty]
  split
  · rename_i hp
    have h := Int.le_ediv_iff_mul_le (a := -m) (b := -t) hp
    rw [Int.neg_mul, Int.mul_comm m v] at h
    dsimp only
    omega
  · split
    · rename_i hn
      have h := Int.le_ediv_iff_mul_le (a := m) (b := -t) (by omega : 0 < -v)
      rw [Int.mul_neg, Int.mul_comm m v] at h
      dsimp only
      omega
    · have hv : v = 0 := by omega
      rw [hv, Int.zero_mul]
      split <;> dsimp only <;> omega

/-- Clipping removes the lower inequality at -128 and the upper one at 127. -/
theorem clip_div_iff (n h z y : Int) {d : Int} (hd : 0 < d) :
    clip (-128) 127 ((n + h) / d + z) = y ↔
    Int8Value y ∧ (y = -128 ∨ (y - z) * d - h ≤ n) ∧
    (y = 127 ∨ n ≤ (y - z) * d - h + d - 1) := by
  have hl := Int.le_ediv_iff_mul_le (a := y - z) (b := n + h) hd
  have hu := Int.ediv_le_iff_le_mul (x := n + h) (y := y - z) hd
  unfold clip Int8Value
  omega

/-- All positive signed-int32 multipliers yielding the desired code `y`. -/
def row (v h z y d : Int) : Interval :=
  if Int8Value y then
    let l := (y - z) * d - h
    let u := l + d - 1
    (if y = -128 then domain else lower v l).meet
      (if y = 127 then domain else lower (-v) (-u))
  else empty

theorem row_iff (v h z y m : Int) {d : Int} (hd : 0 < d) :
    (row v h z y d).contains m ↔
      domain.contains m ∧ clip (-128) 127 ((v * m + h) / d + z) = y := by
  rw [clip_div_iff _ _ _ _ hd]
  unfold row
  split
  · rename_i hy
    dsimp only
    rw [Interval.meet_iff]
    split <;> split <;> simp only [lower_iff, Int.neg_mul, hy] <;>
      simp only [domain, Interval.contains, true_and] <;> omega
  · rename_i hy
    simp [hy, empty_iff]

/-- Solve all rows from a finite input list for one shift. -/
def constraints (want : Int → Int) (iz oz : Int) (s : Nat) (xs : List Int) : Interval :=
  xs.foldr (fun x acc => (row (x - iz) (2 ^ (s - 1)) oz (want x) (2 ^ s)).meet acc) domain

theorem constraints_iff (want : Int → Int) (iz oz m : Int) (s : Nat) (xs : List Int) :
    (constraints want iz oz s xs).contains m ↔
      domain.contains m ∧ ∀ x ∈ xs, (Params.mk m s iz oz).tosa x = want x := by
  induction xs with
  | nil => simp [constraints]
  | cons x xs ih =>
    unfold constraints at *
    rw [List.foldr_cons, Interval.meet_iff, row_iff _ _ _ _ _ (pow2_pos s), ih]
    simp only [List.forall_mem_cons, Params.tosa, applyScale32, shift_as_ediv]
    grind

/-- Check the shift and both zero points once, independently of the
    candidate multiplier. `Params.valid` also checks the centered endpoints. -/
def interval (want : Int → Int) (iz oz : Int) (s : Nat) : Interval :=
  if (Params.mk 1 s iz oz).valid then constraints want iz oz s bytes else empty

theorem multiplier_legal (m iz oz : Int) (s : Nat) :
    (Params.mk m s iz oz).Legal ↔ domain.contains m ∧ (Params.mk 1 s iz oz).valid = true := by
  rw [← Params.valid_iff]
  simp only [Params.valid, Bool.and_eq_true, decide_eq_true_eq]
  unfold Int8Value
  simp only [domain, Interval.contains]
  omega

def Solution (want : Int → Int) (iz oz m : Int) (s : Nat) : Prop :=
  (Params.mk m s iz oz).Legal ∧ ∀ x, Int8Value x → (Params.mk m s iz oz).tosa x = want x

/-- Exact solution set for one shift, including both endpoints. -/
theorem interval_iff (want : Int → Int) (iz oz m : Int) (s : Nat) :
    (interval want iz oz s).contains m ↔ Solution want iz oz m s := by
  rw [Solution, multiplier_legal]
  unfold interval
  split
  · rename_i h
    simp [constraints_iff, mem_bytes, h]
  · rename_i h
    simp [h, empty_iff]

def shifts : List Nat := ((List.range 61).map fun i => i + 2).reverse

theorem mem_shifts (s : Nat) : s ∈ shifts ↔ 2 ≤ s ∧ s ≤ 62 := by
  simp only [shifts, List.mem_reverse, List.mem_map, List.mem_range]
  constructor
  · rintro ⟨n, hn, he⟩
    omega
  · intro h
    exact ⟨s - 2, by omega, by omega⟩

/-- Enumerate the nonempty intervals in descending shift order. -/
def solve (want : Int → Int) (iz oz : Int) : List (Nat × Interval) :=
  shifts.filterMap fun s =>
    let i := interval want iz oz s
    if i.lo ≤ i.hi then some (s, i) else none

theorem mem_solve (want : Int → Int) (iz oz : Int) (s : Nat) (i : Interval) :
    (s, i) ∈ solve want iz oz ↔
      2 ≤ s ∧ s ≤ 62 ∧ i = interval want iz oz s ∧ i.lo ≤ i.hi := by
  simp only [solve, List.mem_filterMap, mem_shifts]
  constructor
  · rintro ⟨t, ht, hi⟩
    split at hi
    · cases hi
      exact ⟨ht.1, ht.2, rfl, by assumption⟩
    · contradiction
  · rintro ⟨hs, hu, rfl, hi⟩
    exact ⟨s, ⟨hs, hu⟩, by rw [ite_eq_left hi]⟩

/-- No legal positive scale32 multiplier or shift is skipped, even if it
    implements a slightly different ratio producing identical output bytes. -/
theorem solve_iff (want : Int → Int) (iz oz m : Int) (s : Nat) :
    (∃ i, (s, i) ∈ solve want iz oz ∧ i.contains m) ↔ Solution want iz oz m s := by
  constructor
  · rintro ⟨i, hi, hm⟩
    obtain ⟨_, _, rfl, _⟩ := (mem_solve _ _ _ _ _).mp hi
    exact (interval_iff _ _ _ _ _).mp hm
  · intro h
    have hlegal := h.1.2.2.2 0 (by decide)
    have hm := (interval_iff _ _ _ _ _).mpr h
    refine ⟨_, (mem_solve _ _ _ _ _).mpr ⟨hlegal.2.2.2.2.1, hlegal.2.2.2.2.2.1, rfl, ?_⟩, hm⟩
    exact Int.le_trans hm.1 hm.2

theorem solve_empty_iff (want : Int → Int) (iz oz : Int) :
    solve want iz oz = [] ↔ ¬∃ s m, Solution want iz oz m s := by
  constructor
  · rintro h ⟨s, m, hs⟩
    obtain ⟨i, hm, _⟩ := (solve_iff _ _ _ _ _).mpr hs
    rw [h] at hm
    contradiction
  · intro h
    cases he : solve want iz oz with
    | nil => rfl
    | cons entry tail =>
      obtain ⟨s, i⟩ := entry
      have hm : (s, i) ∈ solve want iz oz := by rw [he]; simp
      have hu := ((mem_solve _ _ _ _ _).mp hm).2.2.2
      exact False.elim (h ⟨s, i.lo, (solve_iff _ _ _ _ _).mp ⟨i, hm, Int.le_refl _, hu⟩⟩)

/-- A deterministic witness. Prefer a high shift, then take the lower endpoint. -/
def candidate (solutions : List (Nat × Interval)) : Option (Nat × Int) :=
  solutions.head?.map fun (s, i) => (s, i.lo)

theorem candidate_sound {want : Int → Int} {iz oz m : Int} {s : Nat}
    (h : candidate (solve want iz oz) = some (s, m)) : Solution want iz oz m s := by
  unfold candidate at h
  cases he : (solve want iz oz).head? with
  | none => rw [he] at h; contradiction
  | some pair =>
    obtain ⟨t, i⟩ := pair
    rw [he] at h
    cases h
    have hm := List.mem_of_mem_head? (Option.mem_def.mpr he)
    have hu := ((mem_solve _ _ _ _ _).mp hm).2.2.2
    exact (solve_iff _ _ _ _ _).mp ⟨i, hm, Int.le_refl _, hu⟩

theorem candidate_none_iff (want : Int → Int) (iz oz : Int) :
    candidate (solve want iz oz) = none ↔ ¬∃ s m, Solution want iz oz m s := by
  rw [← solve_empty_iff]
  simp [candidate, List.head?_eq_none_iff]

/-- Exact rational source. The CLI requires positive a and b. -/
def ratio (a b iz oz x : Int) : Int := quantize (dequantize x a iz) b oz

/-- Replay a proposed parameter pair with the executable interval checker. -/
def verifies (want : Int → Int) (iz oz m : Int) (s : Nat) : Bool :=
  let i := interval want iz oz s
  decide (i.lo ≤ m ∧ m ≤ i.hi)

theorem verifies_iff (want : Int → Int) (iz oz m : Int) (s : Nat) :
    verifies want iz oz m s = true ↔ Solution want iz oz m s := by
  rw [← interval_iff]
  simp only [verifies, decide_eq_true_eq, Interval.contains]

end Quantization.Fit
