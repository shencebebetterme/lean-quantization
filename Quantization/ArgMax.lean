import Quantization.Half

/-!
First-index ArgMax on a nonempty row of quantized scores. All comparisons are
between integer output codes. A shared positive scale and shared zero point
preserve this ranking for reconstructed real scores. For other parameters
the result describes ArgMax *on the codes* only.
-/

namespace Quantization.ArgMax

/-- Scan the tail and prefer the first element on a tie. -/
def first : {n : Nat} → (Fin (n+1) → Int) → Fin (n+1)
  | 0, _ => 0
  | n+1, scores =>
    let tail := (first (n := n) (fun i => scores i.succ)).succ
    if scores tail ≤ scores 0 then 0 else tail

variable {n : Nat}

/-- The chosen score dominates the row, strictly so at every earlier index. -/
theorem first_spec (f : Fin (n+1) → Int) (i : Fin (n+1)) :
    f i ≤ f (first f) ∧ (i < first f → f i < f (first f)) := by
  induction n with
  | zero =>
    have e : i = 0 := by omega
    simp [e, first]
  | succ n ih =>
    rw [first]
    split
    · cases i using Fin.cases with
      | zero => simp
      | succ j =>
        have h := ih (fun k => f k.succ) j
        exact ⟨by omega, fun hc => (Fin.not_lt_zero _ hc).elim⟩
    · cases i using Fin.cases with
      | zero => omega
      | succ j =>
        have h := ih (fun k => f k.succ) j
        simpa only [Fin.succ_lt_succ_iff] using h

def OneSided (f g : Fin (n+1) → Int) : Prop :=
  ∀ i, 0 ≤ g i - f i ∧ g i - f i ≤ 1

/-- A later index must surpass the winner. An earlier one need only catch up. -/
def Threat (f g : Fin (n+1) → Int) (w : Fin (n+1)) : Prop :=
  g w = f w ∧ ∃ j, g j = f j + 1 ∧
    ((j < w ∧ f j + 1 = f w) ∨ (w < j ∧ f j = f w))

theorem changes_iff {f g : Fin (n+1) → Int} (h : OneSided f g) :
    first g ≠ first f ↔ Threat f g (first f) := by
  constructor
  · intro hne
    have hf := first_spec f (first g)
    have hg := first_spec g (first f)
    have hw := h (first f)
    have hj := h (first g)
    exact ⟨by omega, first g, by omega, by omega⟩
  · rintro ⟨hw, j, hj, hcomp⟩ he
    have hg := first_spec g j
    rw [he] at hg
    omega

/-- The exact margin guaranteeing robustness against *all* independent 0/+1
perturbations. A concrete lowering may satisfy the weaker, data-dependent
criterion in `changes_iff`. -/
theorem robust_iff (f : Fin (n+1) → Int) :
    (∀ g, OneSided f g → first g = first f) ↔
    ∀ i, (i < first f → f i + 2 ≤ f (first f)) ∧
         (first f < i → f i + 1 ≤ f (first f)) := by
  constructor
  · intro hall i
    let g (k : Fin (n+1)) := if k = i then f k + 1 else f k
    have he := hall g (by intro k; unfold g; split <;> omega)
    have hs := first_spec g i
    rw [he] at hs
    by_cases h : first f = i
    · omega
    · simp [g, h] at hs
      omega
  · intro hm g hg
    apply Decidable.byContradiction
    intro hne
    obtain ⟨_, i, _, hc⟩ := (changes_iff hg).mp hne
    have hi := hm i
    omega

theorem rescale_changes_iff (p : Fin (n+1) → Params) (hp : ∀ i, (p i).Legal)
    (x : Fin (n+1) → Int) :
    let f := fun i => (p i).onnx (x i)
    let g := fun i => (p i).tosa (x i)
    first g ≠ first f ↔ Threat f g (first f) :=
  changes_iff (fun i => Params.error (hp i) (x i))

theorem repair_preserves (p : Fin (n+1) → Params) (hp : ∀ i, (p i).Legal)
    (x : Fin (n+1) → Int) :
    first (fun i => (p i).repaired (x i)) = first (fun i => (p i).onnx (x i)) := by
  exact congrArg first (funext fun i => Params.repaired_eq (hp i) (x i))

/-- Two scores in index order, including identical inputs. -/
def pair (q : Int → Int) (a b : Int) : Fin 2 :=
  first (fun i : Fin 2 => if i = 0 then q a else q b)

theorem pair_eq (q : Int → Int) (a b : Int) :
    pair q a b = if q b ≤ q a then 0 else 1 := by
  rfl

theorem example_flip :
    pair (half 0 0).onnx 1 2 = 1 ∧ pair (half 0 0).tosa 1 2 = 0 ∧
    pair (half 0 0).repaired 1 2 = 1 := by decide +kernel

private theorem half_up {a : Int} (ha : Int8Value a) :
    (half 0 0).tosa a = (a + 1) / 2 := by
  rw [half_target]
  unfold Int8Value at ha
  simp only [nearestUp, Int.sub_zero, Int.add_zero]
  unfold clip
  omega

private theorem half_even {a : Int} (ha : Int8Value a) :
    (half 0 0).onnx a = (a + 1) / 2 - (if a % 4 = 1 then 1 else 0) := by
  have h := half_int8 ha
  have he := Params.error (half_legal (iz := 0) (oz := 0) (by decide) (by decide)) a
  rw [half_up ha] at h he
  split <;> omega

/-- Characterization of every ordered pair in the 256 × 256 input grid. -/
theorem half_flip_iff {a b : Int} (ha : Int8Value a) (hb : Int8Value b) :
    pair (half 0 0).onnx a b ≠ pair (half 0 0).tosa a b ↔
    (a % 4 = 0 ∧ b = a + 1) ∨ (a % 4 = 1 ∧ b = a + 1) ∨
    (a % 4 = 3 ∧ b = a + 2) := by
  rw [pair_eq, pair_eq, half_up ha, half_up hb, half_even ha, half_even hb]
  repeat' first | split | omega

/-- At most one changed pair starts at each `a`. Residue 3 needs a gap of
two, eliminating 127 at the right boundary. -/
def changedPairs : List (Int × Int) :=
  (bytes.filter fun a => decide (a % 4 ≠ 2 ∧ a ≠ 127)).map
    (fun a => (a, a + if a % 4 = 3 then 2 else 1))

theorem mem_changedPairs (a b : Int) :
    (a, b) ∈ changedPairs ↔ Int8Value a ∧ Int8Value b ∧
      pair (half 0 0).onnx a b ≠ pair (half 0 0).tosa a b := by
  simp only [changedPairs, List.mem_map, List.mem_filter, mem_bytes,
    decide_eq_true_eq, Prod.mk.injEq]
  constructor
  · rintro ⟨x, ⟨hx, hx'⟩, rfl, rfl⟩
    unfold Int8Value at hx
    split <;> rename_i h
    all_goals
      refine ⟨hx, by unfold Int8Value; omega, ?_⟩
      rw [half_flip_iff hx (by unfold Int8Value; omega)]
      omega
  · rintro ⟨ha, hb, he⟩
    rw [half_flip_iff ha hb] at he
    unfold Int8Value at ha hb
    exact ⟨a, ⟨ha, by omega⟩, rfl, by split <;> omega⟩

theorem changedPairs_nodup : changedPairs.Nodup := by
  unfold changedPairs List.Nodup
  rw [List.pairwise_map]
  exact (bytes_nodup.filter _).imp (fun {_ _} h e => h (congrArg Prod.fst e))

theorem changedPairs_count : changedPairs.length = 191 := by
  rw [changedPairs, List.length_map]
  decide +kernel

end Quantization.ArgMax
