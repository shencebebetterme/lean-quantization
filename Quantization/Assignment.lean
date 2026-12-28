import Quantization.Pair.Scalar

/-!
# Minimum-cost pairing across the even and odd reduction lanes

The verifier receives a permutation and two integer potentials. The algorithm
that found them is outside the proof. The generic result applies to every
nonnegative edge cost. The byte-level instance counts output columns where
the two signed weights have a sum outside [-128, 128].
-/

namespace Quantization.Assignment

/-- A permutation on the first `m` indices. Its values elsewhere are irrelevant. -/
def Permutation (m : Nat) (p : Nat → Nat) : Prop :=
  ((List.range m).map p).Perm (List.range m)

variable {m : Nat}

section
variable {p q : Nat → Nat}

theorem Permutation.id (m : Nat) : Permutation m id := by simp [Permutation]

theorem Permutation.lt (hp : Permutation m p) {i : Nat} (hi : i < m) : p i < m :=
  List.mem_range.mp (hp.mem_iff.mp (List.mem_map.mpr ⟨i, List.mem_range.mpr hi, rfl⟩))

/-- Apply this order to *both* activations and weights on the reduction axis. -/
def order (m : Nat) (p : Nat → Nat) : List Nat :=
  (List.range m).flatMap fun i => [2*i, 2*p i + 1]

theorem order_id (m : Nat) : order m id = List.range (2*m) := by
  induction m with
  | zero => rfl
  | succ m ih =>
    unfold order at *
    rw [List.range_succ, List.flatMap_append, ih, Nat.mul_succ,
      List.range_succ, List.range_succ]
    simp

private theorem separate (xs : List Nat) (p : Nat → Nat) :
    (xs.flatMap fun i => [2*i, 2*p i + 1]).Perm
      (xs.map (2 * ·) ++ (xs.map p).map (fun j => 2*j + 1)) := by
  induction xs with
  | nil => exact .nil
  | cons i xs ih =>
    simp only [List.flatMap_cons, List.cons_append, List.nil_append, List.map_cons]
    exact .cons _ (List.perm_cons_append_cons _ ih)

theorem Permutation.order_perm (hp : Permutation m p) :
    (order m p).Perm (List.range (2*m)) := by
  rw [← order_id]
  apply (separate _ p).trans
  apply List.Perm.trans _ (separate _ _root_.id).symm
  rw [List.map_id]
  exact .append_left _ (hp.map _)

abbrev Cost := Nat → Nat → Nat

/-- The objective summed over selected edges. -/
def total (m : Nat) (c : Cost) (p : Nat → Nat) : Int :=
  ((List.range m).map fun i => (c i (p i) : Int)).sum

/-- A lower bound independent of the particular matching. -/
def dual (m : Nat) (u v : Nat → Int) : Int :=
  ((List.range m).map u).sum + ((List.range m).map v).sum

def Feasible (m : Nat) (c : Cost) (u v : Nat → Int) : Prop :=
  ∀ i, i < m → ∀ j, j < m → u i + v j ≤ c i j

def Tight (m : Nat) (c : Cost) (p : Nat → Nat) (u v : Nat → Int) : Prop :=
  ∀ i, i < m → u i + v (p i) = c i (p i)

def Optimal (m : Nat) (c : Cost) (p : Nat → Nat) : Prop :=
  Permutation m p ∧ ∀ q, Permutation m q → total m c p ≤ total m c q

variable {c : Cost} {u v : Nat → Int}

theorem sum_map_add {α : Type} (xs : List α) (f g : α → Int) :
    (xs.map fun i => f i + g i).sum = (xs.map f).sum + (xs.map g).sum := by
  induction xs with
  | nil => rfl
  | cons i xs ih => simp only [List.map_cons, List.sum_cons, ih]; omega

theorem sum_map_le {α : Type} (xs : List α) (f g : α → Int)
    (h : ∀ i, i ∈ xs → f i ≤ g i) : (xs.map f).sum ≤ (xs.map g).sum := by
  induction xs with
  | nil => exact Int.le_refl _
  | cons i xs ih =>
    rw [List.map_cons, List.map_cons, List.sum_cons, List.sum_cons]
    exact Int.add_le_add (h i (by simp)) (ih fun j hj => h j (by simp [hj]))

theorem Permutation.dual_eq (hp : Permutation m p) (u v : Nat → Int) :
    dual m u v = ((List.range m).map fun i => u i + v (p i)).sum := by
  rw [dual, ← Linear.sum_perm (hp.map v), List.map_map, ← sum_map_add]
  rfl

/-- Every dual-feasible pair bounds every permitted matching, including `id`. -/
theorem Feasible.lower_bound (h : Feasible m c u v) (hq : Permutation m q) :
    dual m u v ≤ total m c q := by
  rw [hq.dual_eq, total]
  exact sum_map_le _ _ _ fun i hi =>
    h i (List.mem_range.mp hi) _ (hq.lt (List.mem_range.mp hi))

theorem Tight.attained (h : Tight m c p u v) (hp : Permutation m p) :
    dual m u v = total m c p := by
  rw [hp.dual_eq, total]
  exact congrArg List.sum (List.map_congr_left fun i hi => h i (List.mem_range.mp hi))

/-- A primal feasible permutation and feasible integer potentials attaining
equality on its selected edges certify global optimality within this split. -/
theorem optimal_of_certificate (hp : Permutation m p) (hf : Feasible m c u v)
    (ht : Tight m c p u v) : Optimal m c p := by
  refine ⟨hp, fun q hq => ?_⟩
  rw [← ht.attained hp]
  exact hf.lower_bound hq

end

/-! ## Row-major signed bytes -/

/-- Read a byte from a flat matrix. The size check in `accept` rules out
the fallback at all indices in the problem (see `weight_eq`). -/
@[inline] private def byte (w : ByteArray) (k : Nat) : UInt8 :=
  if h : k < w.size then w[k] else 0

def weight (w : ByteArray) (n r t : Nat) : Int :=
  (byte w (r*n + t)).toInt8.toInt

theorem offset_lt {w : ByteArray} {n r t : Nat}
    (hs : w.size = 2*m*n) (hr : r < 2*m) (ht : t < n) : r*n + t < w.size := by
  have h := Nat.mul_le_mul_right n hr
  rw [Nat.succ_mul] at h
  omega

theorem weight_eq {w : ByteArray} {n r t : Nat}
    (hs : w.size = 2*m*n) (hr : r < 2*m) (ht : t < n) :
    weight w n r t = (w[r*n + t]'(offset_lt hs hr ht)).toInt8.toInt := by
  simp [weight, byte, offset_lt hs hr ht]

/-- One unit per output column in which the signed weight sum exceeds
128 in magnitude. The endpoints -128 and 128 are both free. -/
def pairCost (w : ByteArray) (n x y : Nat) : Nat :=
  (List.range n).countP fun t =>
    decide (128 < (weight w n x t + weight w n y t).natAbs)

/-- Restrict candidate row pairs to opposite parities. -/
def corrections (w : ByteArray) (n : Nat) : Cost := fun i j =>
  pairCost w n (2*i) (2*j+1)

/-- Every byte decodes to a signed weight, including -128. -/
theorem weight_s8 (w : ByteArray) (n r t : Nat) : Pair.S8 (weight w n r t) := by
  have h := (byte w (r*n+t)).toInt8.toInt_lt
  unfold Pair.S8 weight
  exact ⟨(byte w (r*n+t)).toInt8.le_toInt, by omega⟩

/-- Identify the optimization objective with the number of nonzero
residual weights actually generated by the signed-byte repair. -/
theorem pairCost_excess (w : ByteArray) (n x y : Nat) :
    pairCost w n x y = (List.range n).countP fun t =>
      decide (Pair.excess (weight w n x t) (weight w n y t) ≠ 0) := by
  apply List.countP_congr
  intro t _
  simp only [decide_eq_true_eq, ne_eq, Pair.excess_zero, Pair.Safe]
  omega

/-- Sign-extend both weights before adding. Native code uses a 16-bit sum. -/
@[inline] def needsCorrection (x y : UInt8) : Bool :=
  let s := x.toInt8.toInt16 + y.toInt8.toInt16
  decide (s < -128 ∨ 128 < s)

theorem needsCorrection_iff (x y : UInt8) :
    needsCorrection x y = true ↔ 128 < (x.toInt8.toInt + y.toInt8.toInt).natAbs := by
  have hx := x.toInt8.toInt_lt
  have hy := y.toInt8.toInt_lt
  have hx' := x.toInt8.le_toInt
  have hy' := y.toInt8.le_toInt
  simp only [needsCorrection, decide_eq_true_eq, Int16.lt_iff_toInt_lt, Int16.toInt_add,
    Int8.toInt_toInt16]
  change _ < (-128 : Int) ∨ (128 : Int) < _ ↔ _
  rw [Int.bmod_eq_of_le (by omega) (by omega)]
  omega

/-- Scan from the end of two rows. A lower bound needs only that many
witnesses, while a limit of the full row width gives the exact count. -/
private def scan (w : ByteArray) (a b limit : Nat) : Nat → Nat → Nat
  | 0, acc => acc
  | t+1, acc =>
    if limit ≤ acc then acc
    else
      let hit := needsCorrection (byte w (a+t)) (byte w (b+t))
      scan w a b limit t (if hit then acc + 1 else acc)

private theorem scan_eq (w : ByteArray) (a b limit width acc : Nat) (ha : acc ≤ limit) :
    scan w a b limit width acc =
      min limit (acc + (List.range width).countP fun t =>
        decide (128 < ((byte w (a+t)).toInt8.toInt + (byte w (b+t)).toInt8.toInt).natAbs)) := by
  induction width generalizing acc with
  | zero => simp [scan, Nat.min_eq_right ha]
  | succ t ih =>
    rw [scan, List.range_succ, List.countP_append, List.countP_cons, List.countP_nil]
    simp only [decide_eq_true_eq, Nat.zero_add]
    split
    · omega
    · rw [ih _ (by split <;> omega)]
      simp only [needsCorrection_iff]
      split <;> omega

/-- Exact count for two arbitrary rows, used also by general matchings. -/
def pairEdge (w : ByteArray) (n x y : Nat) : Nat :=
  scan w (x*n) (y*n) n n 0

theorem pairEdge_eq (w : ByteArray) (n : Nat) : pairEdge w n = pairCost w n := by
  funext x y
  rw [pairEdge, scan_eq _ _ _ _ _ _ (Nat.zero_le _), Nat.zero_add]
  apply Nat.min_eq_right
  change pairCost w n x y ≤ n
  unfold pairCost
  simpa only [List.length_range] using List.countP_le_length (l := List.range n)
    (p := fun t => decide (128 < (weight w n x t + weight w n y t).natAbs))

def edge (w : ByteArray) (n i j : Nat) : Nat := pairEdge w n (2*i) (2*j+1)

theorem edge_eq (w : ByteArray) (n : Nat) : edge w n = corrections w n := by
  funext i j
  rw [edge, pairEdge_eq]
  rfl

private def covers (w : ByteArray) (n i j : Nat) (z : Int) : Bool :=
  let limit := z.toNat
  scan w (2*i*n) ((2*j+1)*n) limit n 0 == limit

private theorem covers_iff (w : ByteArray) (n i j : Nat) (z : Int) :
    covers w n i j z = true ↔ z ≤ corrections w n i j := by
  simp only [covers, beq_iff_eq, scan_eq _ _ _ _ _ _ (Nat.zero_le _), Nat.zero_add]
  change min z.toNat (corrections w n i j) = z.toNat ↔ _
  omega

/-! ## Executable certificate checker -/

structure Certificate where
  permutation : Array Nat
  left : Array Int
  right : Array Int

def Certificate.p (s : Certificate) (i : Nat) : Nat := s.permutation.getD i 0
def Certificate.u (s : Certificate) (i : Nat) : Int := s.left.getD i 0
def Certificate.v (s : Certificate) (j : Nat) : Int := s.right.getD j 0

def Shape (w : ByteArray) (m n : Nat) (s : Certificate) : Prop :=
  0 < m ∧ 0 < n ∧ w.size = 2*m*n ∧
  s.permutation.size = m ∧ s.left.size = m ∧ s.right.size = m

instance (w : ByteArray) (m n : Nat) (s : Certificate) : Decidable (Shape w m n s) := by
  unfold Shape
  infer_instance

/-- Check dimensions and the matching before reading selected edges. All
other edges need just a lower bound. In particular a nonpositive potential
sum is discharged without inspecting any weights. -/
def accept (w : ByteArray) (m n : Nat) (s : Certificate) : Bool :=
  let rows := List.range m
  decide (Shape w m n s) &&
    ((rows.map s.p).isPerm rows &&
    ((rows.all fun i => s.u i + s.v (s.p i) == (edge w n i (s.p i) : Int)) &&
     (rows.all fun i => rows.all fun j => covers w n i j (s.u i + s.v j))))

variable {w : ByteArray} {n : Nat} {s : Certificate}

/-- Equivalence with the mathematical inequalities on signed, row-major
weights. This also rules out false rejection of a valid certificate. -/
theorem accept_iff :
    accept w m n s = true ↔
      Shape w m n s ∧ Permutation m s.p ∧
      Tight m (corrections w n) s.p s.u s.v ∧ Feasible m (corrections w n) s.u s.v := by
  simp only [accept, Bool.and_eq_true, decide_eq_true_eq, List.isPerm_iff, List.all_eq_true,
    List.mem_range, beq_iff_eq, edge_eq, covers_iff, Permutation, Tight, Feasible]

theorem accept_optimal (h : accept w m n s = true) :
    Optimal m (corrections w n) s.p := by
  obtain ⟨_, hp, ht, hf⟩ := accept_iff.mp h
  exact optimal_of_certificate hp hf ht

/-- The quantities printed by the checker: the certified cost equals the
dual value and cannot exceed the cost of consecutive unreordered rows. -/
theorem accept_totals (h : accept w m n s = true) :
    dual m s.u s.v = total m (edge w n) s.p ∧
    total m (edge w n) s.p ≤ total m (edge w n) id := by
  rw [edge_eq]
  obtain ⟨_, hp, ht, _⟩ := accept_iff.mp h
  exact ⟨ht.attained hp, (accept_optimal h).2 id (Permutation.id m)⟩

end Quantization.Assignment
