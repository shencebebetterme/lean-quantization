import Quantization.Pair.Order

/-!
# Zero-risk orders beyond the adjacent-pair bound

A legal edge that breaks an original pair requires at least one moved
slot. Charge D to such an edge and zero to a retained original pair.
Vertex potentials and nonnegative odd-cut prices lower-bound the total.
A checked permutation attaining the bound is globally movement-optimal.
At D = 0 a strictly positive bound rules out every clean permutation.
-/

namespace Quantization.Order.Dual

open Assignment Assignment.Matching

structure Certificate where
  scale : Nat
  vertex : Array Int
  cuts : List Cut

def Certificate.y (s : Certificate) (i : Nat) : Int := s.vertex.getD i 0

def Certificate.value (s : Certificate) (m : Nat) : Int :=
  Matching.dual (2*m) s.y s.cuts

def Certificate.price (s : Certificate) (i j : Nat) : Int := bound s.y s.cuts (i,j)

/-- The price on an edge is at most the sum of these endpoint charges.
A cut containing both endpoints is overcounted, which is safe here. -/
private def incident (i : Nat) (c : Cut) : Int := if c.has i then c.price else 0

def Certificate.upper (s : Certificate) (i : Nat) : Int :=
  s.y i + (s.cuts.map (incident i)).sum

theorem Certificate.price_le (s : Certificate) (i j : Nat) :
    s.price i j ≤ s.upper i + s.upper j := by
  have h : (s.cuts.map fun c => c.charge (i,j)).sum ≤
      (s.cuts.map fun c => incident i c + incident j c).sum := by
    apply sum_map_le
    intro c _
    simp only [incident, Cut.charge, Cut.cross]
    by_cases hi : c.has i <;> by_cases hj : c.has j <;> simp [hi, hj] <;> omega
  rw [sum_map_add] at h
  simp only [price, bound, upper]
  omega

theorem Certificate.price_swap (s : Certificate) (i j : Nat) :
    s.price i j = s.price j i := by
  have he (c : Cut) : c.charge (i,j) = c.charge (j,i) := by
    simp only [Cut.charge, Cut.cross, Bool.xor_comm (c.has i)]
    rfl
  simp only [price, bound, he, Int.add_comm (s.y i) (s.y j)]

def fee (d i j : Nat) : Nat := if i/2 = j/2 then 0 else d

def Feasible (w : ByteArray) (m n : Nat) (s : Certificate) : Prop :=
  (∀ c ∈ s.cuts, c.Odd (2*m)) ∧
  ∀ i < 2*m, ∀ j < 2*m, i ≠ j → SafeAt w n i j →
    s.price i j ≤ fee s.scale i j

variable {m n i j : Nat} {w : ByteArray} {s : Certificate} {p q : Nat → Nat}

/-- Complete the cost function on illegal edges just for the general
matching lemma. These values cannot contribute to a clean permutation. -/
private def extended (w : ByteArray) (n : Nat) (s : Certificate) : Cost :=
  fun i j => if pairEdge w n i j = 0 then fee s.scale i j else (s.price i j).toNat

private theorem Feasible.extend (h : Feasible w m n s) :
    Matching.Feasible (2*m) 1 (extended w n s) s.y s.cuts := by
  refine ⟨h.1, fun i hi j hj ne => ?_⟩
  rw [Int.natCast_one, Int.one_mul, extended]
  split
  · rename_i zero
    exact h.2 i hi j hj ne ((zero_iff ..).mp zero)
  · exact Int.self_le_toNat _

theorem fee_le_changes (d : Nat) (p : Nat → Nat) (i : Nat) :
    fee d (p (2*i)) (p (2*i+1)) ≤ d * changes p i := by
  unfold fee
  split
  · omega
  · apply Nat.le_mul_of_pos_right
    unfold changes
    split <;> split <;> omega

private theorem total_le (h : Clean w m n p) :
    Matching.total (extended w n s) (slots m p) ≤ (s.scale : Int) * moved m p := by
  induction m with
  | zero => simp [Matching.total, slots, moved, count]
  | succ m ih =>
    have prev := ih (fun i hi => h i (by omega))
    have step : (extended w n s (p (2*m)) (p (2*m+1)) : Int) ≤ (s.scale : Int) * changes p m := by
      rw [extended, ite_eq_left ((zero_iff ..).mpr (h m (by omega))), ← Int.natCast_mul]
      exact Int.ofNat_le.mpr (fee_le_changes ..)
    unfold slots Matching.total moved count at *
    rw [List.range_succ]
    simp only [List.map_append, List.sum_append, List.map_cons, List.map_nil, List.sum_singleton,
      Int.natCast_add, Int.mul_add]
    exact Int.add_le_add prev step

/-- Universal lower bound for orders that remove all risk. The rival
may move both parities and exchange entire pairs. -/
theorem Feasible.lower (h : Feasible w m n s)
    (clean : Clean w m n q) (perm : Permutation (2*m) q) :
    s.value m ≤ (s.scale : Int) * moved m q := by
  have perfect : Perfect (2*m) (slots m q) := by
    rw [Perfect, endpoints_slots]
    exact perm
  have hl := h.extend.lower_bound perfect
  rw [Int.natCast_one, Int.one_mul] at hl
  exact Int.le_trans hl (total_le clean)

/-! ## Sparse verification

For each original pair the threshold is zero. For a cross-pair edge the
threshold is D. If both endpoint charges are ≤ D/2 then the inequality
already holds. A dense K×K compatibility matrix is unnecessary.
-/

private def testEdge (w : ByteArray) (n : Nat) (s : Certificate) (i j d : Nat) : Bool :=
  decide (s.price i j ≤ d) || !(pairEdge w n i j == 0)

private theorem testEdge_iff {d : Nat} :
    testEdge w n s i j d = true ↔ (SafeAt w n i j → s.price i j ≤ d) := by
  simp only [testEdge, Bool.or_eq_true, Bool.not_eq_true', beq_eq_false_iff_ne,
    decide_eq_true_eq, ne_eq, zero_iff]
  exact ⟨fun h safe => h.resolve_right (fun bad => bad safe), fun h =>
    if risk : pairEdge w n i j = 0 then .inl (h ((zero_iff ..).mp risk))
    else .inr (fun safe => risk ((zero_iff ..).mpr safe))⟩

def verifyBounds (w : ByteArray) (m n : Nat) (s : Certificate) : Bool :=
  (s.cuts.all fun c => (List.range (2*m)).countP c.has % 2 == 1) &&
  ((List.range m).all fun i => testEdge w n s (2*i) (2*i+1) 0) &&
  ((List.range (2*m)).all fun i =>
    decide (2 * s.upper i ≤ (s.scale : Int)) ||
    (List.range (2*m)).all fun j => i == j || testEdge w n s i j s.scale)

private theorem safe_swap (h : SafeAt w n i j) : SafeAt w n j i := by
  rw [← zero_iff, pairEdge_eq, pairCost_swap, ← pairEdge_eq, zero_iff]
  exact h

theorem verifyBounds_iff : verifyBounds w m n s = true ↔ Feasible w m n s := by
  simp only [verifyBounds, Bool.and_eq_true, List.all_eq_true, List.mem_range, beq_iff_eq,
    testEdge_iff, Bool.or_eq_true, decide_eq_true_eq, Feasible, Cut.Odd]
  constructor
  · rintro ⟨⟨odd, original⟩, cross⟩
    refine ⟨odd, fun i hi j hj ne clean => ?_⟩
    unfold fee
    split
    · rename_i same
      have pair := original (i/2) (by omega)
      by_cases lt : i < j
      · rw [show 2*(i/2)+1 = j by omega, show 2*(i/2) = i by omega] at pair
        exact pair clean
      · rw [show 2*(i/2)+1 = i by omega, show 2*(i/2) = j by omega] at pair
        rw [s.price_swap]
        exact pair (safe_swap clean)
    · rcases cross i hi with li|hot
      · rcases cross j hj with lj|hot
        · have := s.price_le i j
          omega
        · rw [s.price_swap]
          exact (hot i hi).resolve_left (Ne.symm ne) (safe_swap clean)
      · exact (hot j hj).resolve_left ne clean
  · rintro ⟨odd, h⟩
    refine ⟨⟨odd, ?_⟩, ?_⟩
    · intro i hi clean
      have e := h (2*i) (by omega) (2*i+1) (by omega) (by omega) clean
      rwa [fee, ite_eq_left (by omega)] at e
    · intro i hi
      right
      intro j hj
      by_cases eq : i = j
      · exact .inl eq
      · right
        intro clean
        have e := h i hi j hj eq clean
        unfold fee at e
        split at e <;> omega

def shape (w : ByteArray) (m n : Nat) (s : Certificate) : Bool :=
  decide (0 < m ∧ m ≤ 8192 ∧ 0 < n ∧ w.size = 2*m*n ∧ s.vertex.size = 2*m) &&
    (s.cuts.all fun c => c.members.size == 2*m)

/-- A positive lower bound with zero charge per legal edge is a proof
that no clean permutation exists. No primal order is required. -/
def refute (w : ByteArray) (m n : Nat) (s : Certificate) : Bool :=
  shape w m n s && decide (s.scale = 0 ∧ 0 < s.value m) && verifyBounds w m n s

theorem impossible (h : refute w m n s = true)
    (perm : Permutation (2*m) q) : ¬Clean w m n q := by
  simp only [refute, Bool.and_eq_true, decide_eq_true_eq, verifyBounds_iff] at h
  intro clean
  have hl := h.2.lower clean perm
  rw [h.1.2.1, Int.natCast_zero, Int.zero_mul] at hl
  omega

def accept (w : ByteArray) (m n : Nat) (s : Certificate) (p : Nat → Nat) : Bool :=
  shape w m n s && decide (0 < s.scale) &&
  ((List.range (2*m)).map p).isPerm (List.range (2*m)) &&
  ((List.range m).all fun i => pairEdge w n (p (2*i)) (p (2*i+1)) == 0) &&
  (s.value m == (s.scale : Int) * moved m p) && verifyBounds w m n s

theorem accept_spec (h : accept w m n s p = true) :
    (0 < m ∧ m ≤ 8192 ∧ 0 < n ∧ w.size = 2*m*n) ∧
    Permutation (2*m) p ∧ Clean w m n p ∧
    ∀ q, Clean w m n q → Permutation (2*m) q → moved m p ≤ moved m q := by
  simp only [accept, shape, Bool.and_eq_true, decide_eq_true_eq, List.isPerm_iff,
    List.all_eq_true, List.mem_range, beq_iff_eq, zero_iff, verifyBounds_iff] at h
  obtain ⟨⟨⟨⟨⟨⟨⟨hm, hk, hn, size, _⟩, _⟩, pos⟩, perm⟩, clean⟩, equality⟩, lower⟩ := h
  refine ⟨⟨hm, hk, hn, size⟩, perm, clean, fun q hq pq => ?_⟩
  apply Int.ofNat_le.mp
  apply Int.le_of_mul_le_mul_left (a := s.scale) _ (by omega)
  rw [← equality]
  exact lower.lower hq pq

/-! ## Check the actual rewritten bytes and the hardware recurrence -/

open Pair Linear

def verify (w candidate : ByteArray) (m n : Nat) (s : Certificate) (p : Nat → Nat) : Bool :=
  accept w m n s p && (candidate.size == w.size) &&
  ((List.range (2*m)).all fun i =>
    decide (candidate.extract (i*n) (i*n+n) = w.extract (p i*n) (p i*n+n)))

private theorem row_byte {b : ByteArray} {start t : Nat} (ht : t < n) (hb : start+t < b.size) :
    (b.extract start (start+n))[t]? = some (b[start+t]'hb) := by
  have h : t < (b.extract start (start+n)).size := by
    rw [ByteArray.size_extract]
    omega
  rw [getElem?_pos (b.extract start (start+n)) t h, ByteArray.getElem_extract]

theorem verify_spec {v : ByteArray} (h : verify w v m n s p = true) :
    accept w m n s p = true ∧ v.size = 2*m*n ∧
    ∀ i < 2*m, ∀ j < n, weight v n i j = weight w n (p i) j := by
  simp only [verify, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq, List.all_eq_true, List.mem_range] at h
  obtain ⟨⟨ok, hv⟩, rows⟩ := h
  obtain ⟨⟨_, _, _, hw⟩, perm, _⟩ := accept_spec ok
  have hs := hv.trans hw
  refine ⟨ok, hs, fun i hi t ht => ?_⟩
  have e := congrArg (fun b : ByteArray => b[t]?) (rows i hi)
  have hp := perm.lt hi
  simp only [row_byte ht (offset_lt hs hi ht), row_byte ht (offset_lt hw hp ht),
    Option.some.injEq] at e
  rw [weight_eq hs hi ht, weight_eq hw hp ht, e]

/-- Any clean permutation works, even when the initial bad-pair count
underestimates the movement required by every possible order. -/
theorem clean_exact (clean : Clean w m n p) (perm : Permutation (2*m) p) (hk : m ≤ 8192)
    (a : ByteArray) (ha : a.size = 2*m) (hj : j < n) {z : Int} (hz : U8 z)
    {ys : List Int} (hp : ys.Perm (pieces rawPass (paired a w n j (slots m p)))) :
    (execute z (paired a w n j (slots m p)) ys).toInt =
      reference (params z 0) ((List.range a.size).map (lanesAt a w n j)) := by
  let ts := paired a w n j (slots m p)
  have hv : Valid ts := paired_valid _ _ _ _ _
  have len : ts.length ≤ 8192 := by simpa [ts, paired, slots] using hk
  have signed : Signed (ts.map Block.weights) := by
    intro t ht
    obtain ⟨b, hb, rfl⟩ := List.mem_map.mp ht
    exact (hv b hb).2.2
  have safe : ∀ t ∈ ts.map Block.weights, Safe t.1 t.2 := by
    intro t ht
    obtain ⟨u, hu, rfl⟩ := List.mem_map.mp ht
    obtain ⟨e, he, rfl⟩ := List.mem_map.mp hu
    obtain ⟨i, hi, rfl⟩ := List.mem_map.mp he
    exact clean i (List.mem_range.mp hi) j hj
  have ex := (column_iff z 0 signed).mpr safe ts hv rfl
  have he : rawPass.value = rawPair := funext fun _ => Int.add_zero _
  rw [execute_corr hv len hz (raw_small ts) hp, he, ex, ideal]
  apply reference_perm
  rw [ha, paired_flat, endpoints_slots]
  exact perm.map _

theorem from_bytes {v : ByteArray} (h : verify w v m n s p = true)
    (a : ByteArray) (ha : a.size = 2*m) (hj : j < n) {z : Int} (hz : U8 z)
    {ys : List Int} (hp : ys.Perm (pieces rawPass (rewritten a v m n j p))) :
    (execute z (rewritten a v m n j p) ys).toInt =
      reference (params z 0) ((List.range a.size).map (lanesAt a w n j)) := by
  obtain ⟨ok, _, hw⟩ := verify_spec h
  obtain ⟨⟨_, hk, _, _⟩, perm, clean, _⟩ := accept_spec ok
  have order : rewritten a v m n j p = paired a w n j (slots m p) := by
    rw [rewritten, paired, slots, List.map_map]
    apply List.map_congr_left
    intro i hi
    have := List.mem_range.mp hi
    rw [hw _ (by omega) j hj, hw _ (by omega) j hj]
    rfl
  rw [order] at hp ⊢
  exact clean_exact clean perm hk a ha hj hz hp

/-! ## A complete two-hot test for exact hardware results

A violation at a pair cannot be hidden by cancellations elsewhere. A row
with just those two activation bytes at 255 already distinguishes the
saturating recurrence from the centered dot, for every U8 zero point.
-/

/-- Activate exactly one selected pair in the original input layout. -/
def pulse (m : Nat) (p : Nat → Nat) (i : Nat) : ByteArray :=
  ⟨(Array.range (2*m)).map fun r =>
    if r = p (2*i) ∨ r = p (2*i+1) then 255 else 0⟩

theorem pulse_size : (pulse m p i).size = 2*m := by
  simp [pulse, ByteArray.size]

private theorem injective (perm : Permutation (2*m) p) {u v : Nat}
    (hu : u < 2*m) (hv : v < 2*m) : p u = p v ↔ u = v := by
  have nodup := perm.symm.nodup List.nodup_range
  have e := nodup.getElem_inj (i := u) (j := v)
    (hi := by simpa using hu) (hj := by simpa using hv)
  rw [List.getElem_map, List.getElem_map, List.getElem_range, List.getElem_range] at e
  exact e

private theorem pulse_at (perm : Permutation (2*m) p) (hi : i < m) {u : Nat}
    (hu : u < 2*m) :
    ((pulse m p i)[p u]?.getD 0).toNat = if u / 2 = i then 255 else 0 := by
  have hu' : p u < (pulse m p i).size := by rw [pulse_size]; exact perm.lt hu
  rw [getElem?_pos (pulse m p i) (p u) hu', Option.getD_some, ByteArray.getElem_eq_getElem_data]
  simp only [pulse, Array.getElem_map, Array.getElem_range, injective perm hu (show 2*i < 2*m by omega),
    injective perm hu (show 2*i+1 < 2*m by omega)]
  split <;> split <;> first | rfl | omega

private theorem single_sum (f : Nat → Int) (i : Nat) (h : ∀ r < m, r ≠ i → f r = 0) :
    ((List.range m).map f).sum = if i < m then f i else 0 := by
  induction m with
  | zero => simp
  | succ m ih =>
    rw [List.range_succ, List.map_append, List.sum_append, List.map_cons, List.map_nil,
      List.sum_singleton, ih (fun r hr => h r (by omega))]
    by_cases e : m = i
    · subst m; simp
    · rw [h m (by omega) e]
      split <;> split <;> omega

theorem pulse_error (perm : Permutation (2*m) p) (hk : m ≤ 8192) (hi : i < m)
    {z : Int} (hz : U8 z) {ys : List Int}
    (hp : ys.Perm (pieces rawPass (paired (pulse m p i) w n j (slots m p)))) :
    (execute z (paired (pulse m p i) w n j (slots m p)) ys).toInt -
      reference (params z 0) ((List.range (2*m)).map (lanesAt (pulse m p i) w n j)) =
      defect 255 255 (weight w n (p (2*i)) j) (weight w n (p (2*i+1)) j) := by
  let ts := paired (pulse m p i) w n j (slots m p)
  have hv : Valid ts := paired_valid _ _ _ _ _
  have len : ts.length ≤ 8192 := by simpa [ts, paired, slots] using hk
  have he : rawPass.value = rawPair := funext fun _ => Int.add_zero _
  have reference_eq :
      ideal z 0 ts = reference (params z 0) ((List.range (2*m)).map (lanesAt (pulse m p i) w n j)) := by
    apply reference_perm
    rw [show ts = paired _ _ _ _ _ from rfl, paired_flat, endpoints_slots]
    exact perm.map _
  rw [execute_corr hv len hz (raw_small ts) hp, he, ← reference_eq, error_sum]
  simp only [ts, paired, slots, List.map_map, Function.comp_def, errorAt, lanesAt]
  rw [single_sum _ i, ite_eq_left hi, pulse_at perm hi (show 2*i < 2*m by omega),
      pulse_at perm hi (show 2*i+1 < 2*m by omega)]
  · simp [show (2*i+1)/2 = i by omega]
  · intro r hr ne
    rw [pulse_at perm hi (show 2*r < 2*m by omega), pulse_at perm hi (show 2*r+1 < 2*m by omega),
      ite_eq_right (show 2*r/2 ≠ i by omega), ite_eq_right (show (2*r+1)/2 ≠ i by omega)]
    simp [defect, madd, saturate]
    decide

/-- Universal hardware exactness for this shared activation/weight order. -/
def Exact (w : ByteArray) (m n : Nat) (p : Nat → Nat) (z : Int) : Prop :=
  ∀ a : ByteArray, a.size = 2*m → ∀ j < n, ∀ ys,
    ys.Perm (pieces rawPass (paired a w n j (slots m p))) →
      (execute z (paired a w n j (slots m p)) ys).toInt =
        reference (params z 0) ((List.range a.size).map (lanesAt a w n j))

theorem exact_iff (perm : Permutation (2*m) p) (hk : m ≤ 8192) {z : Int} (hz : U8 z) :
    Exact w m n p z ↔ Clean w m n p := by
  refine ⟨fun he i hi j hj => ?_, fun clean a ha _ hj _ hp => clean_exact clean perm hk a ha hj hz hp⟩
  have e := he (pulse m p i) pulse_size j hj _ (List.Perm.refl _)
  rw [pulse_size] at e
  have h := pulse_error (w := w) (n := n) (j := j) perm hk hi hz (List.Perm.refl _)
  rw [e, Int.sub_self, eq_comm, defect, Int.sub_eq_zero, endpoint] at h
  exact h

/-- An accepted order is optimal among all permutations universally
exact on the saturating hardware, even for a fixed activation zero point. -/
theorem optimal_exact (h : accept w m n s p = true) {z : Int} (hz : U8 z) :
    Permutation (2*m) p ∧ Exact w m n p z ∧
    ∀ q, Permutation (2*m) q → Exact w m n q z → moved m p ≤ moved m q := by
  obtain ⟨⟨_, hk, _, _⟩, perm, clean, lower⟩ := accept_spec h
  exact ⟨perm, (exact_iff perm hk hz).mpr clean, fun q pq ex =>
    lower q ((exact_iff pq hk hz).mp ex) pq⟩

/-- For every proposed permutation there is a concrete two-hot row and
column that fail for all zero points and all widening orders. -/
theorem counterexample (h : refute w m n s = true) (perm : Permutation (2*m) p) :
    ∃ i < m, ∃ j < n, ∀ z, U8 z → ∀ ys,
      ys.Perm (pieces rawPass (paired (pulse m p i) w n j (slots m p))) →
        (execute z (paired (pulse m p i) w n j (slots m p)) ys).toInt ≠
        reference (params z 0) ((List.range (2*m)).map (lanesAt (pulse m p i) w n j)) := by
  have fail := impossible h perm
  simp only [Clean, SafeAt, Classical.not_forall] at fail
  obtain ⟨i, hi, j, hj, bad⟩ := fail
  simp only [refute, shape, Bool.and_eq_true, decide_eq_true_eq] at h
  refine ⟨i, hi, j, hj, fun z hz ys hp eq => bad ?_⟩
  have e := pulse_error perm h.1.1.1.2.1 hi hz hp
  rwa [eq, Int.sub_self, eq_comm, defect, Int.sub_eq_zero, endpoint] at e

end Quantization.Order.Dual
