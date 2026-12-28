import Quantization.Pair.Zero
import Quantization.Pair.Head

/-!
# Undoing individual adjacent-pair defects at an int32 projection output

For any partition of the signed pairs into corrected and pending terms,
the added tensor and the sum fit signed 32 bits. Every uncorrected
defect remains in the output, independently of the reduction order.

The command-line checker accepts two int32 snapshots differing in exactly
one cell. Their difference must equal the clipping error read from an
aligned activation pair and the corresponding two signed weights.

```
lake env lean --run examples/mlas/Correction.lean DIR M N PAIRS ROW COL SLOT [ZERO]
```

All positions are zero-based. K = 2 * PAIRS. The files in DIR are
activation.u8 (M × K), weights.s8 (K × N), before.i32 and after.i32
(M × N), all row-major with little-endian words. SLOT identifies
the two channels 2 * SLOT and 2 * SLOT + 1.
An optional ZERO checks a fully centered zero input row. It also requires
all its original columns to match the saturating kernel and all its
corrected columns to equal the exact zero dot.
-/

namespace Quantization.Mlas.Correction
open Linear Pair Order

def adjustment (done : List Block) := -(done.map errorAt).sum

def applyAt (z : Int) (ts : List Block) (xs : List Int) (done : List Block) :=
  execute z ts xs + w32 (adjustment done)

variable {ts done rest : List Block} {t : Block} {z : Int} {xs : List Int}

theorem one_bound (ht : t.valid) : (errorAt t).natAbs ≤ 32512 := by
  obtain ⟨hx, hy, hb, hc⟩ := ht
  have h := defect_bounds hx hy hb hc
  unfold S8 at hb hc
  unfold errorAt defect madd saturate at *
  omega

theorem bounds (ht : Valid ts) (hk : ts.length ≤ 8192) (hz : U8 z)
    (hx : xs.Perm (pieces rawPass ts)) (hp : (done ++ rest).Perm ts) :
    Fits32 (adjustment done) ∧ Fits32 ((execute z ts xs).toInt + adjustment done) := by
  have hl := hp.length_eq
  rw [List.length_append] at hl
  have small : (done.map errorAt).sum.natAbs ≤ 8192 * 32512 := by
    refine sum_bound _ (by omega) fun t h => one_bound (ht _ ?_)
    exact hp.mem_iff.mp (List.mem_append.mpr (.inl h))
  have raw : (ts.map rawPair).sum.natAbs ≤ 8192 * 32768 := by
    refine sum_bound _ hk fun t _ => ?_
    have := madd_range t.x t.y t.b t.c
    unfold rawPair
    omega
  have off := offset_bound ht hk hz
  have f : rawPass.value = rawPair := by funext u; exact Int.add_zero _
  rw [execute_corr ht hk hz (raw_small _) hx, f]
  unfold offset at off
  unfold Fits32 adjustment Pair.corrected
  omega

theorem remaining (ht : Valid ts) (hk : ts.length ≤ 8192) (hz : U8 z)
    (hx : xs.Perm (pieces rawPass ts)) (hp : (done ++ rest).Perm ts) :
    (applyAt z ts xs done).toInt = ideal z 0 ts + (rest.map errorAt).sum := by
  have fit := (bounds ht hk hz hx hp).2
  have h : applyAt z ts xs done = w32 ((execute z ts xs).toInt + adjustment done) := by
    unfold applyAt w32
    rw [BitVec.ofInt_add, BitVec.ofInt_toInt]
  have f : rawPass.value = rawPair := by funext u; exact Int.add_zero _
  rw [h, fit.exact, execute_corr ht hk hz (raw_small _) hx, f]
  have all := error_sum z 0 ts
  rw [← sum_perm (hp.map errorAt), List.map_append, List.sum_append] at all
  unfold adjustment
  omega

theorem step (ht : Valid ts) (hk : ts.length ≤ 8192) (hz : U8 z)
    (hx : xs.Perm (pieces rawPass ts)) (hp : (done ++ t :: rest).Perm ts) :
    (applyAt z ts xs done).toInt - (applyAt z ts xs (done ++ [t])).toInt = errorAt t := by
  have hp' : ((done ++ [t]) ++ rest).Perm ts := by simpa [List.append_assoc]
  rw [remaining ht hk hz hx hp, remaining ht hk hz hx hp', List.map_cons, List.sum_cons]
  omega

/-- Two complete, little-endian int32 tensors on either side of one correction. -/
structure Capture where
  rows : Nat
  cols : Nat
  pairs : Nat
  row : Nat
  col : Nat
  slot : Nat
  activation : ByteArray
  weights : ByteArray
  before : ByteArray
  after : ByteArray

variable (d : Capture)

def index := d.row*d.cols + d.col

def atSlot (j k : Nat) : Block :=
  let i := 2*k
  let p := d.row*(2*d.pairs) + i
  ⟨Head.byte d.activation p, Head.byte d.activation (p+1),
   Assignment.weight d.weights d.cols i j, Assignment.weight d.weights d.cols (i+1) j⟩

def pair := atSlot d d.col d.slot

def blocks (j : Nat) := (List.range d.pairs).map (atSlot d j)

def value (a : ByteArray) (i : Nat) : Int :=
  let x := Head.le32 a (4*i)
  if x < 2^31 then x else (x : Int) - 2^32

def Fits : Prop :=
  d.row < d.rows ∧ d.col < d.cols ∧ d.slot < d.pairs ∧ d.pairs ≤ 8192 ∧
  d.activation.size = d.rows*(2*d.pairs) ∧ d.weights.size = 2*d.pairs*d.cols ∧
  d.before.size = d.rows*d.cols*4 ∧ d.after.size = d.before.size ∧
  (pair d).valid ∧ errorAt (pair d) ≠ 0

instance : Decidable (Fits d) := by unfold Fits Block.valid; infer_instance

def check : Bool :=
  decide (Fits d) && (List.range (d.rows*d.cols)).all fun i =>
    decide (value d.before i - value d.after i = if i = index d then errorAt (pair d) else 0)

variable {d}

theorem support (h : check d = true) :
    Fits d ∧ index d < d.rows*d.cols ∧ ∀ i < d.rows*d.cols,
      4*i+3 < d.before.size ∧ 4*i+3 < d.after.size ∧
      (value d.before i ≠ value d.after i ↔ i = index d) ∧
      (i = index d → value d.before i - value d.after i = errorAt (pair d)) := by
  simp only [check, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true, List.mem_range] at h
  obtain ⟨fit, all⟩ := h
  have ⟨hr, hc, _, _, _, _, _, _, _, _⟩ := fit
  refine ⟨fit, Head.matrix_lt hr hc, fun i hi => ?_⟩
  have e := all i hi
  split at e <;> omega

theorem offsets (h : check d = true) (lane : Nat) (hl : lane < 2) :
    d.row*(2*d.pairs) + 2*d.slot + lane < d.activation.size ∧
    (2*d.slot + lane)*d.cols + d.col < d.weights.size := by
  obtain ⟨hr, hc, hi, _, ha, hw, _⟩ := (support h).1
  have valid : 2*d.slot + lane < 2*d.pairs := by omega
  rw [ha, hw, Nat.add_assoc]
  exact ⟨Head.matrix_lt hr valid, Head.matrix_lt valid hc⟩

def zeroCheck (d : Capture) (z : Int) : Bool :=
  check d && decide (U8 z) && ((List.range (2*d.pairs)).all fun i =>
    decide ((Head.byte d.activation (d.row*(2*d.pairs)+i) : Int) = z)) &&
  (List.range d.cols).all fun j =>
    let i := d.row*d.cols+j
    decide (value d.after i = 0 ∧ Pair.corrected z 0 rawPair (blocks d j) = value d.before i)

private theorem ideal_zero (h : ∀ t ∈ ts, t.x = z ∧ t.y = z) : ideal z 0 ts = 0 := by
  induction ts with
  | nil => rfl
  | cons t ts ih =>
    have ⟨hx, hy⟩ := h t (by simp)
    have tail := ih fun u hu => h u (by simp [hu])
    rw [← corrected_unbounded, corrected_cons, corrected_unbounded, tail]
    simp [unbounded, hx, hy, Int.mul_add]

theorem zero_row (h : zeroCheck d z = true) :
    check d = true ∧ U8 z ∧
    (∀ i < 2*d.pairs, (Head.byte d.activation (d.row*(2*d.pairs)+i) : Int) = z) ∧
    ∀ j < d.cols,
      ideal z 0 (blocks d j) = 0 ∧ value d.after (d.row*d.cols+j) = 0 ∧
      ∀ ys, ys.Perm (pieces rawPass (blocks d j)) →
        (execute z (blocks d j) ys).toInt = value d.before (d.row*d.cols+j) := by
  simp only [zeroCheck, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true, List.mem_range] at h
  obtain ⟨⟨⟨ok, hz⟩, equal⟩, out⟩ := h
  refine ⟨ok, hz, equal, fun j hj => ⟨ideal_zero ?_, (out j hj).1, ?_⟩⟩
  · intro t ht
    obtain ⟨k, hk, rfl⟩ := List.mem_map.mp ht
    have := List.mem_range.mp hk
    exact ⟨equal (2*k) (by omega), by
      simpa only [atSlot, Nat.add_assoc] using equal (2*k+1) (by omega)⟩
  · intro ys hp
    have valid : Valid (blocks d j) := by
      intro t ht
      obtain ⟨k, _, rfl⟩ := List.mem_map.mp ht
      have lane := lane_valid d.activation d.weights d.cols j
      exact ⟨(lane (d.row*(2*d.pairs)+2*k)).1, (lane (d.row*(2*d.pairs)+2*k+1)).1,
             (lane (2*k)).2, (lane (2*k+1)).2⟩
    have small : (blocks d j).length ≤ 8192 := by
      simpa [blocks] using (support ok).1.2.2.2.1
    have f : rawPass.value = rawPair := by funext u; exact Int.add_zero _
    rw [execute_corr valid small hz (raw_small _) hp, f, (out j hj).2]

theorem qwen_zero_cell (h : zeroCheck d 253 = true)
    (hb : (pair d).b = -7) (hc : (pair d).c = -127) :
    value d.before (index d) = 1134 ∧ value d.after (index d) = 0 := by
  obtain ⟨ok, hz, all, row⟩ := zero_row h
  obtain ⟨fit, hi, atIndex⟩ := support ok
  have hx : (pair d).x = 253 := all (2*d.slot) (by have := fit.2.2.1; omega)
  have hy : (pair d).y = 253 := by
    have := fit.2.2.1
    simpa only [pair, atSlot, Nat.add_assoc] using all (2*d.slot+1) (by omega)
  have e := (atIndex (index d) hi).2.2.2 rfl
  have ha : value d.after (index d) = 0 := (row d.col fit.2.1).2.1
  rw [errorAt, defect, hx, hy, hb, hc, ← Int.mul_add 253 (-7) (-127)] at e
  have clip := qwen_zero 253 hz
  unfold zeroContribution at clip
  omega

end Quantization.Mlas.Correction

open Quantization.Pair Quantization.Mlas.Correction in
def main (args : List String) : IO UInt32 := do
  let path :: rest := args | return 2
  let some [m, n, p, r, c, i] := (rest.take 6).mapM String.toNat? | return 2
  let load := fun name => IO.FS.readBinFile (System.FilePath.mk path / name)
  let data : Capture := ⟨m, n, p, r, c, i, ← load "activation.u8", ← load "weights.s8",
                          ← load "before.i32", ← load "after.i32"⟩
  match rest.drop 6 with
  | [] => if !check data then return 1
  | [zero] =>
    let some z := zero.toInt? | return 2
    if !zeroCheck data z then return 1
  | _ => return 2
  let t := pair data
  IO.println (reprStr [value data.before (index data), value data.after (index data), errorAt t,
                        t.x, t.y, t.b, t.c])
  return 0
