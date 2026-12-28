import Quantization.Pair.Order

/-!
# A two-channel intervention valid for every input row

The old matrix has exactly one unsafe pair in one output column.
The new signed matrix and its Gather indices pass the minimum-movement
check. For arbitrary activation bytes and accumulation orders, their
output difference is exactly the defect of that one pair.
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

end Quantization.Mlas.OnePair

open Quantization.Assignment Quantization.Mlas.OnePair in
def main (args : List String) : IO UInt32 := do
  let [before, after, plan, pair, column] := args | return 2
  let some r := pair.toNat? | return 2
  let some c := column.toNat? | return 2
  let words := ((← IO.FS.readFile plan).splitToList Char.isWhitespace).filter (!·.isEmpty)
  let some (k :: n :: ids) := words.mapM String.toNat? | return 2
  if k == 0 || k > 16384 || k%2 != 0 || ids.length != k then return 2
  let indices := ids.toArray
  let w ← IO.FS.readBinFile before
  let v ← IO.FS.readBinFile after
  if !check w v (k/2) n r c (fun i => indices.getD i 0) then return 1
  IO.println (reprStr [weight w n (2*r) c, weight w n (2*r+1) c])
  return 0
