import Quantization.Pair.Order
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
lake env lean --run examples/mlas/Correction.lean DIR M N PAIRS ROW COL SLOT
```

All positions are zero-based. K = 2 * PAIRS. The files in DIR are
activation.u8 (M × K), weights.s8 (K × N), before.i32 and after.i32
(M × N), all row-major with little-endian words. SLOT identifies
the two channels 2 * SLOT and 2 * SLOT + 1.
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

def pair : Block :=
  let i := 2*d.slot
  let j := d.row*(2*d.pairs) + i
  ⟨Head.byte d.activation j, Head.byte d.activation (j+1),
   Assignment.weight d.weights d.cols i d.col, Assignment.weight d.weights d.cols (i+1) d.col⟩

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

end Quantization.Mlas.Correction

open Quantization.Pair Quantization.Mlas.Correction in
def main (args : List String) : IO UInt32 := do
  let path :: rest := args | return 2
  let some [m, n, p, r, c, i] := rest.mapM String.toNat? | return 2
  let load := fun name => IO.FS.readBinFile (System.FilePath.mk path / name)
  let data : Capture := ⟨m, n, p, r, c, i, ← load "activation.u8", ← load "weights.s8",
                          ← load "before.i32", ← load "after.i32"⟩
  if !check data then return 1
  let t := pair data
  IO.println (reprStr [value data.before (index data), value data.after (index data), errorAt t,
                        t.x, t.y, t.b, t.c])
  return 0
