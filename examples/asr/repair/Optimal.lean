import Std

/-!
# Minimum logical projection edits for a fixed set of utterances

A response is the entire list of normalized hypotheses, one per target.
Nothing is assumed about unmeasured repairs, including interactions between
edits. A shared projection counts once, but all of its physical copies cost
bytes. The metric excludes container metadata and runtime.
-/

namespace WhisperRepair

abbrev Patch := List Nat
abbrev Hypotheses := List (List Nat)

structure Projection where
  k : Nat
  n : Nat
  copies : Nat

def Projection.cost (p : Projection) : Nat := p.copies * (p.k * p.n + p.n)

structure Trial where
  patch : Patch
  words : Hypotheses

structure Sheet where
  layout : List Projection
  target : Hypotheses
  trials : List Trial
  chosen : Patch

def Sheet.legal (s : Sheet) (p : Patch) : Prop :=
  p.Pairwise (· < ·) ∧ ∀ i ∈ p, i < s.layout.length

def Sheet.prices (s : Sheet) := s.layout.map Projection.cost
def Sheet.price (s : Sheet) (i : Nat) := s.prices[i]?.getD 0
def Sheet.charge (s : Sheet) (p : Patch) := (p.map s.price).sum

def Sheet.better (s : Sheet) (p : Patch) : Prop :=
  p.length < s.chosen.length ∨
    p.length = s.chosen.length ∧ s.charge p < s.charge s.chosen

instance (s : Sheet) (p : Patch) : Decidable (s.better p) := by
  unfold Sheet.better
  infer_instance

/-- Reject a cheaper action by pointing to a whole-utterance disagreement. -/
def Sheet.excluded (s : Sheet) (p : Patch) : Bool :=
  if s.better p then
    s.trials.any fun t => decide (t.patch = p ∧ t.words ≠ s.target)
  else true

/-- The first branch discharges all pairs from a payload lower bound. The
    second also supports cases where cheaper pairs were individually tried. -/
def Sheet.pairs (s : Sheet) : Bool :=
  (s.prices.all fun price => decide (s.charge s.chosen ≤ 2*price)) ||
  (List.range s.layout.length).all fun i =>
    (List.range s.layout.length).all fun j =>
      if i < j then s.excluded [i, j] else true

def Sheet.check (s : Sheet) : Bool :=
  decide (s.chosen.length ≤ 2 ∧ s.chosen.Pairwise (· < ·) ∧ 0 < s.target.length ∧
          (s.trials.map Trial.patch).Nodup) &&
  s.chosen.all (fun i => decide (i < s.layout.length)) &&
  s.trials.all (fun t => decide (t.words.length = s.target.length)) &&
  s.trials.any (fun t => decide (t.patch = s.chosen ∧ t.words = s.target)) &&
  s.excluded [] && (List.range s.layout.length).all (fun i => s.excluded [i]) && s.pairs

def Realizes (ts : List Trial) (run : Patch → Hypotheses) : Prop :=
  ∀ t ∈ ts, run t.patch = t.words

/-- Ensure compatibility is nonvacuous even before execution is trusted. -/
def recorded : List Trial → Patch → Hypotheses
  | [], _ => []
  | t :: ts, p => if t.patch = p then t.words else recorded ts p

theorem consistent {ts : List Trial} (h : (ts.map Trial.patch).Nodup) :
    Realizes ts (recorded ts) := by
  induction ts with
  | nil => intro t ht; simp at ht
  | cons t ts ih =>
    simp only [List.map_cons, List.nodup_cons] at h
    intro a ha
    rcases List.mem_cons.mp ha with rfl|ht
    · simp [recorded]
    · have he : t.patch ≠ a.patch := fun eq => h.1 (List.mem_map.mpr ⟨a, ht, eq.symm⟩)
      rw [recorded, ite_eq_right he]
      exact ih h.2 _ ht

structure Optimal (s : Sheet) : Prop where
  admissible : s.legal s.chosen
  feasible : ∃ run, Realizes s.trials run
  recovered : ∀ run, Realizes s.trials run → run s.chosen = s.target
  minimum : ∀ run, Realizes s.trials run →
    ∀ p, s.legal p → run p = s.target →
      s.chosen.length ≤ p.length ∧
      (p.length = s.chosen.length → s.charge s.chosen ≤ s.charge p)

variable {s : Sheet} {p : Patch}

theorem Sheet.reject (excluded : s.excluded p = true) (better : s.better p)
    {run : Patch → Hypotheses} (obs : Realizes s.trials run) : run p ≠ s.target := by
  rw [Sheet.excluded, ite_eq_left better, List.any_eq_true] at excluded
  obtain ⟨t, ht, bad⟩ := excluded
  obtain ⟨rfl, ne⟩ := of_decide_eq_true bad
  rw [obs t ht]
  exact ne

theorem Sheet.pair_lower (ok : s.pairs = true)
    {i j : Nat} (legal : s.legal [i,j]) (better : s.better [i,j])
    (bound : s.chosen.length ≤ 2) {run : Patch → Hypotheses}
    (obs : Realizes s.trials run) : run [i,j] ≠ s.target := by
  have hi := legal.2 i (by simp)
  have hj := legal.2 j (by simp)
  have hij : i < j := by simpa using legal.1
  rw [Sheet.pairs, Bool.or_eq_true] at ok
  rcases ok with small|measured
  · have floor (a : Nat) (ha : a < s.layout.length) : s.charge s.chosen ≤ 2*s.price a := by
      have gap : a < s.prices.length := by simpa [Sheet.prices]
      have h := of_decide_eq_true (List.all_eq_true.mp small _ (List.getElem_mem gap))
      simpa [Sheet.price, List.getElem?_eq_getElem gap] using h
    have li := floor i hi
    have lj := floor j hj
    have decrease : s.price i + s.price j < s.charge s.chosen := by
      have h := better.resolve_left (by simp; omega)
      simpa [Sheet.charge] using h.2
    omega
  · have a := List.all_eq_true.mp measured i (List.mem_range.mpr hi)
    have b := List.all_eq_true.mp a j (List.mem_range.mpr hj)
    rw [ite_eq_left hij] at b
    exact Sheet.reject b better obs

/-- Even arbitrary behavior of every unexamined set of three or more
    interventions cannot improve the lexicographic optimum. -/
theorem sound (h : s.check = true) : Optimal s := by
  simp only [Sheet.check, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true,
    List.any_eq_true, List.mem_range] at h
  obtain ⟨⟨⟨⟨⟨⟨⟨bound, sorted, _, distinct⟩, valid⟩, _⟩, ⟨t, ht, same, success⟩⟩, empty⟩,
            singles⟩, pairs⟩ := h
  refine ⟨⟨sorted, valid⟩, ⟨_, consistent distinct⟩, ?_, ?_⟩
  · intro run obs
    rw [← same, obs _ ht, success]
  intro run obs p legal good
  have no : ¬s.better p := by
    intro better
    match p with
    | [] => exact Sheet.reject empty better obs good
    | [i] => exact Sheet.reject (singles i (legal.2 i (by simp))) better obs good
    | [i,j] => exact Sheet.pair_lower pairs legal better bound obs good
    | _ :: _ :: _ :: _ =>
      simp only [Sheet.better, List.length_cons] at better
      omega
  unfold Sheet.better at no
  omega

#print axioms sound
end WhisperRepair
