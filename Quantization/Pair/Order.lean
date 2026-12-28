import Quantization.Pair.Lowering

/-!
# Zero-residual channel orders with a tight movement bound

Matrices with the same K can be concatenated along N. A single channel
order then works for every matrix. A slot is a position in the K vector.
If any output needs a correction at an original pair, at least one of its
two slots must change in every safe order. A permutation that changes
anything moves at least two slots. The resulting lower bound can be
strict. `verifyClean` checks the layout and operands. `verify` additionally
requires the movement bound to be tight.
-/

namespace Quantization.Order
open Linear Pair Assignment Assignment.Matching

def slots (m : Nat) (p : Nat → Nat) : Pairs :=
  (List.range m).map fun i => (p (2*i), p (2*i+1))

def identityBad (w : ByteArray) (n i : Nat) : Nat :=
  if pairEdge w n (2*i) (2*i+1) = 0 then 0 else 1

def changes (p : Nat → Nat) (i : Nat) : Nat :=
  (if p (2*i) = 2*i then 0 else 1) + (if p (2*i+1) = 2*i+1 then 0 else 1)

def count (m : Nat) (f : Nat → Nat) := ((List.range m).map f).sum
def moved (m : Nat) (p : Nat → Nat) := count m (changes p)
def required (w : ByteArray) (m n : Nat) := count m (identityBad w n)
def initial (w : ByteArray) (m n : Nat) :=
  count m fun i => pairEdge w n (2*i) (2*i+1)

def SafeAt (w : ByteArray) (n i j : Nat) : Prop :=
  ∀ t < n, Safe (weight w n i t) (weight w n j t)

def Clean (w : ByteArray) (m n : Nat) (p : Nat → Nat) : Prop :=
  ∀ i < m, SafeAt w n (p (2*i)) (p (2*i+1))

theorem zero_iff (w : ByteArray) (n i j : Nat) :
    pairEdge w n i j = 0 ↔ SafeAt w n i j := by
  rw [pairEdge_eq, pairCost, List.countP_eq_zero]
  simp only [List.mem_range, decide_eq_true_eq, SafeAt, Safe]
  exact forall_congr' fun _ => forall_congr' fun _ => by omega

theorem endpoints_slots (m : Nat) (p : Nat → Nat) :
    endpoints (slots m p) = (List.range (2*m)).map p := by
  induction m with
  | zero => rfl
  | succ m ih =>
    unfold endpoints slots at *
    rw [List.range_succ, List.map_append, List.flatMap_append, ih,
        Nat.mul_succ, List.range_succ, List.range_succ]
    simp

theorem moved_eq (m : Nat) (p : Nat → Nat) :
    moved m p = (List.range (2*m)).countP fun i => decide (p i ≠ i) := by
  induction m with
  | zero => rfl
  | succ m ih =>
    unfold moved count at *
    rw [List.range_succ, List.map_append, List.sum_append, ih, Nat.mul_succ,
        List.range_succ, List.range_succ]
    simp only [List.map_cons, List.map_nil, List.sum_singleton, List.countP_append,
      List.countP_cons, List.countP_nil, decide_eq_true_eq, changes]
    split <;> split <;> simp_all <;> omega

/-- This lower bound holds even if the rival is permitted to exchange both
    parities, move entire pairs or ignore the permutation constraint. -/
theorem lower_bound {w : ByteArray} {m n : Nat} {q : Nat → Nat} (h : Clean w m n q) :
    required w m n ≤ moved m q := by
  induction m with
  | zero => exact Nat.le_refl _
  | succ m ih =>
    have prev := ih fun i hi => h i (by omega)
    have edge := (zero_iff ..).mpr (h m (by omega))
    have step : identityBad w n m ≤ changes q m := by
      unfold identityBad changes
      split <;> split <;> split <;> simp_all
    unfold required moved count at *
    rw [List.range_succ, List.map_append, List.map_append, List.sum_append, List.sum_append]
    simpa using Nat.add_le_add prev step

/-- The preimage of a displaced position must itself be displaced. -/
theorem moved_ne_one {m : Nat} {q : Nat → Nat} (h : Permutation (2*m) q) : moved m q ≠ 1 := by
  rw [moved_eq, List.countP_eq_length_filter]
  intro he
  obtain ⟨i, hi⟩ := List.length_eq_one_iff.mp he
  have only (j : Nat) : j ∈ List.range (2*m) ∧ q j ≠ j ↔ j = i := by
    have mem : j ∈ (List.range (2*m)).filter (fun k => decide (q k ≠ k)) ↔ j = i := by
      rw [hi, List.mem_singleton]
    simpa only [List.mem_filter, decide_eq_true_eq] using mem
  obtain ⟨inRange, displaced⟩ := (only i).mpr rfl
  obtain ⟨j, hj, eq⟩ := List.mem_map.mp (h.mem_iff.mpr inRange)
  have ne : j ≠ i := fun e => displaced ((congrArg q e.symm).trans eq)
  exact ne ((only j).mp ⟨hj, fun e => ne (e.symm.trans eq)⟩)

def permutationBound (w : ByteArray) (m n : Nat) : Nat :=
  let r := required w m n
  if r = 1 then 2 else r

theorem permutation_lower {w : ByteArray} {m n : Nat} {q : Nat → Nat}
    (h : Clean w m n q) (hp : Permutation (2*m) q) : permutationBound w m n ≤ moved m q := by
  have hlo := lower_bound h
  have hne := moved_ne_one hp
  dsimp only [permutationBound]
  split <;> omega

def admissible (w : ByteArray) (m n : Nat) (p : Nat → Nat) : Bool :=
  decide (0 < m ∧ m ≤ 8192 ∧ 0 < n ∧ w.size = 2*m*n) &&
  ((List.range (2*m)).map p).isPerm (List.range (2*m)) &&
  ((List.range m).all fun i => pairEdge w n (p (2*i)) (p (2*i+1)) == 0)

theorem admissible_iff {w : ByteArray} {m n : Nat} {p : Nat → Nat} :
    admissible w m n p = true ↔
    (0 < m ∧ m ≤ 8192 ∧ 0 < n ∧ w.size = 2*m*n) ∧
      Permutation (2*m) p ∧ Clean w m n p := by
  simp only [admissible, Bool.and_eq_true, decide_eq_true_eq, List.isPerm_iff,
    List.all_eq_true, List.mem_range, beq_iff_eq, zero_iff, Clean, Permutation, and_assoc]

def accept (w : ByteArray) (m n : Nat) (p : Nat → Nat) : Bool :=
  admissible w m n p && (moved m p == permutationBound w m n)

theorem accept_iff {w : ByteArray} {m n : Nat} {p : Nat → Nat} :
    accept w m n p = true ↔
    (0 < m ∧ m ≤ 8192 ∧ 0 < n ∧ w.size = 2*m*n) ∧ Permutation (2*m) p ∧
      Clean w m n p ∧ moved m p = permutationBound w m n := by
  simp only [accept, Bool.and_eq_true, admissible_iff, beq_iff_eq, and_assoc]

variable {m n j : Nat} {w : ByteArray} {p : Nat → Nat}

theorem accept_minimum (h : accept w m n p = true) {q : Nat → Nat}
    (hq : Clean w m n q) (hp : Permutation (2*m) q) :
    moved m p ≤ moved m q := by
  rw [(accept_iff.mp h).2.2.2]
  exact permutation_lower hq hp

theorem admissible_pairs (h : admissible w m n p = true) :
    Perfect (2*m) (slots m p) := by
  rw [Perfect, endpoints_slots]
  exact (admissible_iff.mp h).2.1

theorem accepted_pairs (h : accept w m n p = true) :
    Perfect (2*m) (slots m p) :=
  admissible_pairs ((Bool.and_eq_true _ _).mp h).1

theorem admissible_weights (h : admissible w m n p = true) (hj : j < n) (a : ByteArray) :
    ∀ t ∈ (paired a w n j (slots m p)).map Block.weights, Safe t.1 t.2 := by
  intro t ht
  obtain ⟨u, hu, rfl⟩ := List.mem_map.mp ht
  obtain ⟨e, he, rfl⟩ := List.mem_map.mp hu
  obtain ⟨i, hi, rfl⟩ := List.mem_map.mp he
  exact (admissible_iff.mp h).2.2 i (List.mem_range.mp hi) j hj

theorem safe_weights (h : accept w m n p = true) (hj : j < n) (a : ByteArray) :
    ∀ t ∈ (paired a w n j (slots m p)).map Block.weights, Safe t.1 t.2 :=
  admissible_weights ((Bool.and_eq_true _ _).mp h).1 hj a

/-- All i16 partials in the unmodified saturating dot lie in range. -/
theorem raw_small (ts : List Block) : ∀ x ∈ pieces rawPass ts, Small x := by
  intro x hx
  rcases List.mem_append.mp hx with hx|hx
  · obtain ⟨t, _, rfl⟩ := List.mem_map.mp hx
    exact madd_range ..
  · obtain ⟨t, _, rfl⟩ := List.mem_map.mp hx
    change Small 0; unfold Small; decide

/-- No side weights or second matrix product are needed. Only the two
    operands' shared gather along K precedes a direct pairwise-saturating dot. -/
theorem admissible_exact (h : admissible w m n p = true)
    (a : ByteArray) (ha : a.size = 2*m) (hj : j < n) {z : Int} (hz : U8 z)
    {ys : List Int} (hp : ys.Perm (pieces rawPass (paired a w n j (slots m p)))) :
    (execute z (paired a w n j (slots m p)) ys).toInt =
      reference (params z 0) ((List.range a.size).map (lanesAt a w n j)) := by
  let ts := paired a w n j (slots m p)
  have hv : Valid ts := paired_valid _ _ _ _ _
  have hk : ts.length ≤ 8192 := by
    simpa [ts, paired, slots] using (admissible_iff.mp h).1.2.1
  have signed : Signed (ts.map Block.weights) := by
    intro t ht
    obtain ⟨b, hb, rfl⟩ := List.mem_map.mp ht
    exact (hv b hb).2.2
  have ex := (column_iff z 0 signed).mpr (admissible_weights h hj a) ts hv rfl
  have he : rawPass.value = rawPair := by
    funext u
    exact Int.add_zero _
  rw [execute_corr hv hk hz (raw_small ts) hp, he, ex, ideal]
  apply reference_perm
  rw [ha, paired_flat]
  exact (admissible_pairs h).map _

theorem accepted_exact (h : accept w m n p = true)
    (a : ByteArray) (ha : a.size = 2*m) (hj : j < n) {z : Int} (hz : U8 z)
    {ys : List Int} (hp : ys.Perm (pieces rawPass (paired a w n j (slots m p)))) :
    (execute z (paired a w n j (slots m p)) ys).toInt =
      reference (params z 0) ((List.range a.size).map (lanesAt a w n j)) :=
  admissible_exact ((Bool.and_eq_true _ _).mp h).1 a ha hj hz hp

/-- Check actual transformed B, including rows that contain no unsafe pair. -/
private def sameRow (a b : ByteArray) (i j : Nat) : Nat → Bool
  | 0 => true
  | k+1 => a[i+k]? == b[j+k]? && sameRow a b i j k

private theorem sameRow_iff (a b : ByteArray) (i j width : Nat) :
    sameRow a b i j width = true ↔ ∀ t < width, a[i+t]? = b[j+t]? := by
  induction width with
  | zero => simp [sameRow]
  | succ k ih =>
    rw [sameRow, Bool.and_eq_true, beq_iff_eq, ih]
    constructor
    · intro h t ht
      rcases Nat.lt_or_eq_of_le (Nat.le_of_lt_succ ht) with hlt|rfl
      · exact h.2 t hlt
      · exact h.1
    · exact fun h => ⟨h k (by omega), fun t ht => h t (by omega)⟩

def verifyClean (w candidate : ByteArray) (m n : Nat) (p : Nat → Nat) : Bool :=
  admissible w m n p && (candidate.size == w.size) &&
    ((List.range (2*m)).all fun i => sameRow w candidate (p i*n) (i*n) n)

theorem verifyClean_spec {v : ByteArray} (h : verifyClean w v m n p = true) :
    admissible w m n p = true ∧ v.size = 2*m*n ∧
    ∀ i < 2*m, ∀ j < n, weight v n i j = weight w n (p i) j := by
  simp only [verifyClean, Bool.and_eq_true, beq_iff_eq, List.all_eq_true, List.mem_range,
    sameRow_iff] at h
  obtain ⟨⟨ha, hv⟩, eq⟩ := h
  obtain ⟨⟨_, _, _, hw⟩, perm, _⟩ := admissible_iff.mp ha
  have hs := hv.trans hw
  refine ⟨ha, hs, ?_⟩
  intro i hi t ht
  have hp := perm.lt hi
  have e := eq i hi t ht
  rw [getElem?_pos w (p i*n+t) (offset_lt hw hp ht),
      getElem?_pos v (i*n+t) (offset_lt hs hi ht)] at e
  rw [weight_eq hs hi ht, weight_eq hw hp ht, Option.some.inj e]

def verify (w candidate : ByteArray) (m n : Nat) (p : Nat → Nat) : Bool :=
  verifyClean w candidate m n p && (moved m p == permutationBound w m n)

theorem verify_spec {v : ByteArray} (h : verify w v m n p = true) :
    accept w m n p = true ∧ v.size = 2*m*n ∧
    ∀ i < 2*m, ∀ j < n, weight v n i j = weight w n (p i) j := by
  rw [verify, Bool.and_eq_true] at h
  obtain ⟨ok, hs, eq⟩ := verifyClean_spec h.1
  exact ⟨(Bool.and_eq_true _ _).mpr ⟨ok, h.2⟩, hs, eq⟩

/-- Raw operands of the rewritten matmul. A is gathered, B is read from
    the verified candidate at the new index, with no further reordering. -/
def rewritten (a v : ByteArray) (m n j : Nat) (p : Nat → Nat) : List Block :=
  (List.range m).map fun i =>
    ⟨(a[p (2*i)]?.getD 0).toNat, (a[p (2*i+1)]?.getD 0).toNat,
     weight v n (2*i) j, weight v n (2*i+1) j⟩

theorem from_clean_bytes {v : ByteArray} (h : verifyClean w v m n p = true)
    (a : ByteArray) (ha : a.size = 2*m) (hj : j < n) {z : Int} (hz : U8 z)
    {ys : List Int} (hp : ys.Perm (pieces rawPass (rewritten a v m n j p))) :
    (execute z (rewritten a v m n j p) ys).toInt =
      reference (params z 0) ((List.range a.size).map (lanesAt a w n j)) := by
  obtain ⟨ok, _, hw⟩ := verifyClean_spec h
  have order : rewritten a v m n j p = paired a w n j (slots m p) := by
    rw [rewritten, paired, slots, List.map_map]
    apply List.map_congr_left
    intro i hi
    have := List.mem_range.mp hi
    rw [hw _ (by omega) j hj, hw _ (by omega) j hj]
    rfl
  rw [order] at hp ⊢
  exact admissible_exact ok a ha hj hz hp

theorem from_bytes {v : ByteArray} (h : verify w v m n p = true)
    (a : ByteArray) (ha : a.size = 2*m) (hj : j < n) {z : Int} (hz : U8 z)
    {ys : List Int} (hp : ys.Perm (pieces rawPass (rewritten a v m n j p))) :
    (execute z (rewritten a v m n j p) ys).toInt =
      reference (params z 0) ((List.range a.size).map (lanesAt a w n j)) :=
  from_clean_bytes ((Bool.and_eq_true _ _).mp h).1 a ha hj hz hp

end Quantization.Order
