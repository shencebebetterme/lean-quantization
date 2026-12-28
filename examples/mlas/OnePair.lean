import Quantization.Pair.Head
import Quantization.Pair.Order

/-!
# A two-channel intervention valid for every input row

The old matrix has exactly one unsafe pair in one output column.
The new signed matrix and its Gather indices pass the minimum-movement
check. For arbitrary activation bytes and accumulation orders, their
output difference is exactly the defect of that one pair.

An optional final directory argument checks every captured raw and
corrected cell against these weights and the supplied activation rows.
-/

namespace Quantization.Mlas.OnePair
open Pair Assignment Assignment.Matching Order

def check (w v : ByteArray) (m n r c : Nat) (p : Nat → Nat) : Bool :=
  let columns := List.range n
  verify w v m n p && decide (r < m ∧ c < n ∧ moved m p = 2) &&
    (List.range m).all fun i => columns.all fun j =>
      decide (Safe (weight w n (2*i) j) (weight w n (2*i+1) j) ↔ i ≠ r ∨ j ≠ c)

def original (a w : ByteArray) (m n j : Nat) := paired a w n j (slots m id)

def dot (a w : ByteArray) (n j i : Nat) : Int :=
  let x := lanesAt a w n j (2*i)
  let y := lanesAt a w n j (2*i+1)
  x.1*x.2 + y.1*y.2

def loss (a w : ByteArray) (n j i : Nat) : Int :=
  saturate (dot a w n j i) - dot a w n j i

private theorem isolated_sum (f : Nat → Int) (r m : Nat)
    (h : ∀ i < m, i ≠ r → f i = 0) :
    ((List.range m).map f).sum = if r < m then f r else 0 := by
  induction m with
  | zero => simp
  | succ m ih =>
    rw [List.range_succ, List.map_append, List.sum_append,
      ih (fun i hi => h i (by omega))]
    by_cases eq : m = r
    · subst m; simp
    · simp [h m (by omega) eq, show (r < m+1) = (r < m) from propext (by omega)]

variable {w v : ByteArray} {m n r c j : Nat} {p : Nat → Nat}

theorem spec (h : check w v m n r c p = true) :
    verify w v m n p = true ∧ (r < m ∧ c < n ∧ moved m p = 2) ∧
    ∀ i < m, ∀ t < n, Safe (weight w n (2*i) t) (weight w n (2*i+1) t) ↔ i ≠ r ∨ t ≠ c := by
  simp only [check, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true, List.mem_range] at h
  exact ⟨h.1.1, h.1.2, h.2⟩

theorem minimum (h : check w v m n r c p = true) :
    moved m p = 2 ∧ ∀ q, Permutation (2*m) q → Clean w m n q → 2 ≤ moved m q := by
  obtain ⟨ok, ⟨_, _, movedTwo⟩, _⟩ := spec h
  exact ⟨movedTwo, fun _ perm clean =>
    movedTwo ▸ accept_minimum (verify_spec ok).1 clean perm⟩

theorem difference (h : check w v m n r c p = true)
    (a : ByteArray) (ha : a.size = 2*m) (hj : j < n) {z : Int} (hz : U8 z)
    {xs ys : List Int} (hx : xs.Perm (pieces rawPass (original a w m n j)))
    (hy : ys.Perm (pieces rawPass (rewritten a v m n j p))) :
    (execute z (original a w m n j) xs).toInt - (execute z (rewritten a v m n j p) ys).toInt =
    if j = c then loss a w n j r else 0 := by
  obtain ⟨ok, ⟨hr, _, _⟩, good⟩ := spec h
  have hk := (accept_iff.mp (verify_spec ok).1).1.2.1
  have small : (original a w m n j).length ≤ 8192 := by simpa [original, paired, slots]
  have old := execute_corr (ts := original a w m n j) (paired_valid a w n j (slots m id))
    small hz (raw_small _) hx
  have equal : ideal z 0 (original a w m n j) =
      Linear.reference (params z 0) ((List.range a.size).map (lanesAt a w n j)) := by
    rw [ideal, original, paired_flat, endpoints_slots, List.map_id, ha]
  have f : rawPass.value = rawPair := by funext t; exact Int.add_zero _
  have losses : (original a w m n j).map errorAt = (List.range m).map (loss a w n j) := by
    simp only [original, paired, slots, List.map_map]
    rfl
  have zero (i : Nat) (hi : i < m) (off : i ≠ r ∨ j ≠ c) : loss a w n j i = 0 := by
    obtain ⟨x, b⟩ := lane_valid a w n j (2*i)
    obtain ⟨y, d⟩ := lane_valid a w n j (2*i+1)
    exact Int.sub_eq_zero.mpr (safe_madd x y b d ((good i hi j hj).mpr off))
  rw [old, f, from_bytes ok a ha hj hz hy, ← equal, error_sum, losses,
      isolated_sum _ r m (fun i hi hne => zero i hi (.inl hne)), ite_eq_left hr]
  split
  · rfl
  · exact zero r hr (.inr ‹_›)

theorem equal_iff (h : check w v m n r c p = true)
    (a : ByteArray) (ha : a.size = 2*m) (hj : j < n) {z : Int} (hz : U8 z)
    {xs ys : List Int} (hx : xs.Perm (pieces rawPass (original a w m n j)))
    (hy : ys.Perm (pieces rawPass (rewritten a v m n j p))) :
    (execute z (original a w m n j) xs).toInt = (execute z (rewritten a v m n j p) ys).toInt ↔
    (j = c → -32768 ≤ dot a w n j r ∧ dot a w n j r ≤ 32767) := by
  rw [← Int.sub_eq_zero, difference h a ha hj hz hx hy]
  by_cases eq : j = c
  · simp [eq, loss, Int.sub_eq_zero, saturate_eq_iff]
  · simp [eq]

/-! ## Row guards and a correction at a single exposed pair -/

namespace Guard

open Linear

def mask (z : Int) (codes : List Int) : Int :=
  (codes.map fun x => if x = z then (1 : Int) else 0).foldr min 1

theorem mask_spec (z : Int) (codes : List Int) :
    mask z codes = if codes.all (· == z) then 1 else 0 := by
  induction codes with
  | nil => rfl
  | cons x xs ih =>
    change min (if x = z then 1 else 0) (mask z xs) = _
    rw [ih, List.all_cons]
    by_cases e : x = z <;> cases b : xs.all (· == z) <;> simp [e] <;> decide

def guard (z : Int) (xs : List Lane) (observed : Int) :=
  if mask z (xs.map Prod.fst) = 1 then 0 else observed

variable {z : Int} {xs : List Lane}

theorem trigger : mask z (xs.map Prod.fst) = 1 ↔ ∀ t ∈ xs, t.1 = z := by
  rw [mask_spec]
  simp [List.all_eq_true]

theorem centered (h : mask z (xs.map Prod.fst) = 1) :
    reference (params z 0) xs = 0 := by
  rw [trigger] at h
  induction xs with
  | nil => simp [reference, Linear.dot, params]
  | cons t ts ih =>
    have tail := ih fun u hu => h u (by simp [hu])
    simp [reference, Linear.dot, params, h t (by simp)] at tail ⊢
    exact tail

/-- Exact on an exact backend. Otherwise the error is left alone or
    eliminated. This row guarantee holds for every weight column. -/
theorem row (observed : Int) :
    guard z xs (reference (params z 0) xs) = reference (params z 0) xs ∧
    guard z xs observed - reference (params z 0) xs =
      if mask z (xs.map Prod.fst) = 1 then 0 else observed - reference (params z 0) xs := by
  by_cases h : mask z (xs.map Prod.fst) = 1
  · simp [guard, h, centered h]
  · simp [guard, h]

def adjustment (x y : Int) := min 0 (32768 - (7*x + 127*y))

def partialAdjustment (z x y : Int) := min 0 (32768-134*z) * mask z [x,y]

theorem either (z x y : Int) :
    partialAdjustment z x y = if x = z ∧ y = z then adjustment x y else 0 := by
  rw [partialAdjustment, mask_spec, adjustment]
  by_cases hx : x = z <;> by_cases hy : y = z <;> simp [hx, hy] <;> omega

theorem ranges {x y : Int} (hx : U8 x) (hy : U8 y) (hz : U8 z) :
    Fits32 (7*x) ∧ Fits32 (127*y) ∧ Fits32 (7*x+127*y) ∧ Fits32 (134*z) ∧
    Fits32 (32768-(7*x+127*y)) ∧ Fits32 (32768-134*z) ∧
    -1402 ≤ adjustment x y ∧ adjustment x y ≤ 0 ∧
    -1402 ≤ partialAdjustment z x y ∧ partialAdjustment z x y ≤ 0 := by
  rw [either]
  unfold Fits32 U8 adjustment at *
  split <;> omega

def update (old : Word) (column target : Nat) (delta : Int) : Word :=
  old + w32 (delta * (if column = target then 1 else 0))

private theorem fixed (before after : Word) {d : Int}
    (hd : before.toInt + d = after.toInt) :
    Fits32 (before.toInt + d) ∧ before + w32 d = after := by
  have lo := after.le_toInt
  have hi := after.toInt_lt
  constructor
  · rw [hd]
    exact ⟨lo, hi⟩
  · have e : w32 (before.toInt + d) = w32 after.toInt := congrArg w32 hd
    rw [w32, BitVec.ofInt_add, BitVec.ofInt_toInt, BitVec.ofInt_toInt] at e
    exact e

def x (a : ByteArray) (r : Nat) : Int := (a[2*r]?.getD 0).toNat
def y (a : ByteArray) (r : Nat) : Int := (a[2*r+1]?.getD 0).toNat

/-- On the saturating signed path, an unconditional correction recovers
    the safely permuted output. A gated correction only does so for the
    matching pair and leaves every other row unchanged. -/
theorem repair (h : check w v m n r c p = true)
    (hb : weight w n (2*r) c = -7) (hc : weight w n (2*r+1) c = -127)
    (a : ByteArray) (ha : a.size = 2*m) (hj : j < n) (hz : U8 z)
    {us vs : List Int} (hu : us.Perm (pieces rawPass (original a w m n j)))
    (hv : vs.Perm (pieces rawPass (rewritten a v m n j p))) :
    let old := execute z (original a w m n j) us
    let exactDot := execute z (rewritten a v m n j p) vs
    let delta := adjustment (x a r) (y a r)
    Fits32 (old.toInt + delta * (if j = c then 1 else 0)) ∧
    update old j c delta = exactDot ∧
    update old j c (partialAdjustment z (x a r) (y a r)) =
      if x a r = z ∧ y a r = z then exactDot else old := by
  have d := difference h a ha hj hz hu hv
  have vals : (execute z (original a w m n j) us).toInt +
      adjustment (x a r) (y a r) * (if j = c then 1 else 0) =
      (execute z (rewritten a v m n j p) vs).toInt := by
    by_cases e : j = c
    · subst j
      have hx := (lane_valid a w n c (2*r)).1
      have hy := (lane_valid a w n c (2*r+1)).1
      simp only [loss, OnePair.dot, lanesAt, hb, hc, ↓reduceIte] at d
      unfold U8 lanesAt at hx hy
      simp only [x, y, adjustment, ↓reduceIte, Int.mul_one]
      unfold saturate at d
      omega
    · simp [e] at d ⊢
      omega
  have ⟨fit, eq⟩ := fixed _ _ vals
  refine ⟨fit, eq, ?_⟩
  rw [either]
  split
  · exact eq
  · simp [update, w32]

/-- The corrected saturated path equals the centered reference, including
    off-target columns, with no hypothesis on the activation values. -/
theorem correct (h : check w v m n r c p = true)
    (hb : weight w n (2*r) c = -7) (hc : weight w n (2*r+1) c = -127)
    (a : ByteArray) (ha : a.size = 2*m) (hj : j < n) (hz : U8 z)
    {us : List Int} (hu : us.Perm (pieces rawPass (original a w m n j))) :
    (update (execute z (original a w m n j) us) j c (adjustment (x a r) (y a r))).toInt =
      reference (params z 0) ((List.range a.size).map (lanesAt a w n j)) := by
  have hp := List.Perm.refl (pieces rawPass (rewritten a v m n j p))
  rw [(repair h hb hc a ha hj hz hu hp).2.1, from_bytes (spec h).1 a ha hj hz hp]

theorem threshold {u v : Int} :
    adjustment u v = 0 ↔ 7*u + 127*v ≤ 32768 := by
  unfold adjustment
  omega

end Guard

/-! ## Verify both integer executions for every captured row and column

Materialize the nonzero centered support once per row. The proof does
not assume that the support is small. Sparse inputs make the executable
check substantially cheaper, without trusting an external index list.
-/

namespace Full
open Linear

structure Capture where
  a : ByteArray
  points : ByteArray
  raw : ByteArray
  exactDot : ByteArray

def input (a : ByteArray) (k : Nat) : Int := (a[k]?.getD 0).toNat

def active (a : ByteArray) (z : Int) :=
  (List.range a.size).filter fun k => input a k != z

def sum (a w : ByteArray) (n j : Nat) (z : Int) (indices : List Nat) :=
  (indices.map fun i => (input a i - z) * weight w n i j).sum

theorem sparse (a w : ByteArray) (n j : Nat) (z : Int) :
    sum a w n j z (active a z) =
      reference (params z 0) ((List.range a.size).map (lanesAt a w n j)) := by
  have drop_zero (xs : List Nat) :
      sum a w n j z (xs.filter fun k => input a k != z) = sum a w n j z xs := by
    induction xs with
    | nil => rfl
    | cons x xs ih =>
      unfold sum at *
      by_cases h : input a x = z <;> simp [h, ih]
  rw [active, drop_zero]
  simp [sum, input, reference, Linear.dot, params, List.map_map, Function.comp_def, lanesAt]

variable (d : Capture)
def point (i : Nat) := input d.points i

def row (m i : Nat) : ByteArray := d.a.extract (i*(2*m)) ((i+1)*(2*m))

def value (b : ByteArray) (n i j : Nat) : Int :=
  let u := Head.le32 b (4*(i*n+j))
  if u < 2^31 then u else (u : Int)-2^32

def Shape (m n : Nat) : Prop :=
  0 < d.points.size ∧ d.a.size = d.points.size*(2*m) ∧
  d.raw.size = d.points.size*n*4 ∧ d.exactDot.size = d.raw.size

instance (m n : Nat) : Decidable (Shape d m n) := by unfold Shape; infer_instance

def verifyAll (w : ByteArray) (m n r c : Nat) : Bool :=
  decide (Shape d m n) && (List.range d.points.size).all fun i =>
    let a := row d m i
    let z := point d i
    let indices := active a z
    (List.range n).all fun j =>
      let ref := sum a w n j z indices
      let diff := if j = c then loss a w n j r else 0
      decide (value d.exactDot n i j = ref ∧ value d.raw n i j = ref + diff)

variable {d}

theorem offsets (h : verifyAll d w m n r c = true) {i : Nat} (hi : i < d.points.size)
    (hj : j < n) : (row d m i).size = 2*m ∧
    4*(i*n+j)+3 < d.raw.size ∧ 4*(i*n+j)+3 < d.exactDot.size := by
  have ⟨_, ha, hr, he⟩ := decide_eq_true_eq.mp (Bool.and_eq_true _ _ |>.mp h).1
  have endrow := Nat.mul_le_mul_right (2*m) (show i+1 ≤ d.points.size from hi)
  have out := Head.matrix_lt hi hj
  simp only [row, ByteArray.size_extract, Nat.succ_mul] at *
  omega

theorem all_outputs (h : check w v m n r c p = true)
    (observed : verifyAll d w m n r c = true) {i : Nat} (hi : i < d.points.size) (hj : j < n) :
    let a := row d m i
    let z := point d i
    value d.exactDot n i j = reference (params z 0) ((List.range a.size).map (lanesAt a w n j)) ∧
    (∀ us, us.Perm (pieces rawPass (original a w m n j)) →
      (execute z (original a w m n j) us).toInt = value d.raw n i j) ∧
    ∀ vs, vs.Perm (pieces rawPass (rewritten a v m n j p)) →
      (execute z (rewritten a v m n j p) vs).toInt = value d.exactDot n i j := by
  have ha := (offsets observed hi hj).1
  have hz : U8 (point d i) := (lane_valid d.points w n j i).1
  simp only [verifyAll, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true, List.mem_range] at observed
  obtain ⟨clean, raw⟩ := observed.2 i hi j hj
  rw [sparse] at clean raw
  refine ⟨clean, fun us hu => ?_, fun vs hv => ?_⟩
  · have hp := List.Perm.refl (pieces rawPass (rewritten (row d m i) v m n j p))
    have eq := difference h _ ha hj hz hu hp
    rw [from_bytes (spec h).1 _ ha hj hz hp] at eq
    omega
  · exact (from_bytes (spec h).1 _ ha hj hz hv).trans clean.symm

end Full

end Quantization.Mlas.OnePair

open Quantization.Assignment Quantization.Mlas.OnePair in
def main (args : List String) : IO UInt32 := do
  let before :: after :: plan :: pair :: column :: extra := args | return 2
  let some r := pair.toNat? | return 2
  let some c := column.toNat? | return 2
  let words := ((← IO.FS.readFile plan).splitToList Char.isWhitespace).filter (!·.isEmpty)
  let some (k :: n :: ids) := words.mapM String.toNat? | return 2
  if k == 0 || k > 16384 || k%2 != 0 || ids.length != k then return 2
  let indices := ids.toArray
  let w ← IO.FS.readBinFile before
  let v ← IO.FS.readBinFile after
  if !check w v (k/2) n r c (fun i => indices.getD i 0) then return 1
  match extra with
  | [] => pure ()
  | [folder] =>
    let read := fun key => IO.FS.readBinFile (System.FilePath.mk folder / key)
    let d : Full.Capture := ⟨← read "activation.u8", ← read "points.u8",
                             ← read "raw.i32", ← read "exact.i32"⟩
    if !Full.verifyAll d w (k/2) n r c then return 1
  | _ => return 2
  IO.println (reprStr [weight w n (2*r) c, weight w n (2*r+1) c])
  return 0
