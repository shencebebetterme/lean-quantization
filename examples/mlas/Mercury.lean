import Quantization.Pair.Zero
import Quantization.Choice

/-!
# One measured activation row, two int32 tensors and two full vocabulary rows

Qwen2.5 on Mercury_407327. Compare the first 23 pair corrections with
the first 24, in row order. The model, prefix, probe and other inputs
are fixed. See ARC.md for the exact intervention and provenance.
-/

namespace Quantization.Mlas.Mercury
open Pair

structure Capture where
  activation : ByteArray
  raw : ByteArray
  before : ByteArray
  after : ByteArray
  logits : ByteArray

def record : Nat :=
  0xff7fffff41817c5c41548c134167aace4181112cff7fffff417bb674416cac61415758004182eac803000303

def tokens (i : Nat) := [362,425,356,422][i]?.getD 0
def predictions := ByteArray.mk #[106, 1, 0, 0, 166, 1, 0, 0]
def options (r : Nat) := if r = 0 then Choice.left record else Choice.right record

def int32 (a : ByteArray) (r j : Nat) : Int :=
  let x := Head.le32 a ((r*896+j)*4)
  if x < 2^31 then x else (x : Int) - 2^32

def adjustment (k r j : Nat) : Int := if 0 < r ∧ r ≤ k ∧ j = 62 then 1134 else 0

variable (d : Capture)

def input (r k : Nat) : Int := Head.byte d.activation (r*4864 + k)
def word (r i : Nat) := Head.le32 d.logits ((r*151936+i)*4)
def winner (r : Nat) := if r = 0 then 362 else 422
def value (r i : Nat) := Head.decode32 (word d r i)

def Shape : Prop :=
  d.activation.size = 91*4864 ∧ d.raw.size = 91*896*4 ∧
  d.before.size = d.raw.size ∧ d.after.size = d.raw.size

instance : Decidable (Shape d) := by unfold Shape; infer_instance

def Cell (r j : Nat) : Prop :=
  int32 d.before r j = int32 d.raw r j - adjustment 23 r j ∧
  int32 d.after r j = int32 d.raw r j - adjustment 24 r j ∧
  (r = 24 → int32 d.after r j = 0)

instance (r j : Nat) : Decidable (Cell d r j) := by unfold Cell; infer_instance

def check : Bool :=
  decide (Shape d) &&
  ((List.range 4864).all fun k => decide (input d 24 k = 253)) &&
  ((List.range 91).all fun r =>
    decide (0 < r → input d r 2246 = 253 ∧ input d r 2247 = 253) &&
    (List.range 896).all fun j => decide (Cell d r j)) &&
  Greedy.Rows.check d.logits predictions 151936 2 &&
  ((List.range 2).all fun r => (List.range 151936).all fun j =>
    decide (j ≠ winner r → value d r j + 2^144 < value d r (winner r))) &&
  (List.range 2).all fun r => (List.range 4).all fun j =>
    decide (word d r (tokens j) = Choice.code (options r) j)

structure Verdict : Prop where
  shape : Shape d
  zero : ∀ k < 4864, input d 24 k = 253
  lanes : ∀ r < 91, 0 < r → input d r 2246 = 253 ∧ input d r 2247 = 253
  cells : ∀ r < 91, ∀ j < 896, Cell d r j
  full : Greedy.Rows.Fits d.logits predictions 151936 2
  finite : ∀ r < 2, ∀ i < 151936, Head.finite32 (word d r i)
  gap : ∀ r < 2, ∀ i < 151936, i ≠ Mercury.winner r →
    value d r i + 2^144 < value d r (Mercury.winner r)
  selected : ∀ r < 2, ∀ j < 4, word d r (tokens j) = Choice.code (options r) j
  winner : ∀ r < 2, (ArgMax.first (n := 151935) fun j =>
    Head.decode32 (word d r j.val)).val = if r = 0 then 362 else 422

variable {d}

theorem sound (h : check d = true) : Verdict d := by
  simp only [check, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true, List.mem_range] at h
  obtain ⟨⟨⟨⟨⟨shape, zero⟩, matrix⟩, full⟩, gap⟩, selected⟩ := h
  have ⟨fits, rows⟩ := (Greedy.Rows.check_iff (n := 151935)).mp full
  refine ⟨shape, zero, fun r hr => (matrix r hr).1, fun r hr => (matrix r hr).2,
          fits, fun r hr => (rows r hr).1, gap, selected, fun r hr => ?_⟩
  have code : Head.le32 predictions (r*4) = if r = 0 then 362 else 422 := by
    have : r = 0 ∨ r = 1 := by omega
    rcases this with rfl | rfl <;> decide
  exact (rows r hr).2.trans code

theorem centered (h : check d = true) (w : Nat → Int) :
    ((List.range 4864).map fun k => (input d 24 k - 253)*w k).sum = 0 := by
  have eq : ((List.range 4864).map fun k => (input d 24 k - 253)*w k) =
      ((List.range 4864).map fun _ => (0 : Int)) := by
    apply List.map_congr_left
    intro k hk
    simp [(sound h).zero k (List.mem_range.mp hk)]
  have zeros (xs : List Nat) : (xs.map fun _ => (0 : Int)).sum = 0 := by
    induction xs with
    | nil => rfl
    | cons _ _ ih => simp [ih]
  rw [eq, zeros]

theorem defects (h : check d = true) {r : Nat} (hr : r < 91) (hr' : 0 < r) :
    defect (input d r 2246) (input d r 2247) (-7) (-127) = 1134 := by
  obtain ⟨a,b⟩ := (sound h).lanes r hr hr'
  rw [a,b,defect,← Int.mul_add]
  exact (qwen_zero 253 (by decide)).trans (by decide)

theorem one_cell (h : check d = true) {r j : Nat} (hr : r < 91) (hj : j < 896) :
    int32 d.before r j - int32 d.after r j = (if r = 24 ∧ j = 62 then 1134 else 0) ∧
    (r = 24 → int32 d.after r j = 0 ∧ int32 d.before r j = if j = 62 then 1134 else 0) := by
  obtain ⟨a,b,c⟩ := (sound h).cells r hr j hj
  unfold adjustment at a b
  by_cases hr' : r = 24
  · subst r
    by_cases hj' : j = 62 <;> simp [hj'] at a b c ⊢ <;> omega
  · have same : (0 < r ∧ r ≤ 23 ∧ j = 62) ↔ (0 < r ∧ r ≤ 24 ∧ j = 62) := by omega
    simp only [same] at a
    simp [hr', a, b]

/-- Every byte used for these conclusions belongs to the supplied matrix. -/
theorem offsets (h : check d = true) {r k j u v : Nat}
    (hr : r < 91) (hk : k < 4864) (hj : j < 896) (hu : u < 2) (hv : v < 151936) :
    r*4864+k < d.activation.size ∧
    (r*896+j)*4+3 < d.raw.size ∧ (r*896+j)*4+3 < d.before.size ∧
    (r*896+j)*4+3 < d.after.size ∧ (u*151936+v)*4+3 < d.logits.size := by
  obtain ⟨_,_,_,_⟩ := (sound h).shape
  have := (Greedy.Rows.offset_lt (sound h).full hu hv).2
  omega

theorem record_valid : Choice.Valid (2^143) record ∧ Choice.label record = 3 ∧
    Choice.base record = 0 ∧ Choice.test record = 3 := by
  exact ⟨Choice.check_iff.mp (by decide +kernel), by decide +kernel⟩

/-- All 151,936 scores can each move by 1/64 independently. -/
theorem unrestricted (h : check d = true) {r : Nat} (hr : r < 2) {f : Fin 151936 → Int}
    (hf : ∀ j, (f j - value d r j.val).natAbs ≤ 2^143) :
    (ArgMax.first f).val = winner r := by
  have hw : winner r < 151936 := by unfold winner; split <;> decide
  apply Classical.byContradiction
  intro ne
  have gap := (sound h).gap r hr _ (ArgMax.first f).isLt ne
  have best := (ArgMax.first_spec f ⟨winner r,hw⟩).1
  have a := hf ⟨winner r,hw⟩
  have b := hf (ArgMax.first f)
  dsimp only at a
  omega

/-- Even under independent ±1/64 score changes, A wins before and D after. -/
theorem answers (h : check d = true) {f g : Fin 4 → Int}
    (hf : ∀ j, (f j - Head.decode32 (word d 0 (tokens j.val))).natAbs ≤ 2^143)
    (hg : ∀ j, (g j - Head.decode32 (word d 1 (tokens j.val))).natAbs ≤ 2^143) :
    (ArgMax.first f).val = 0 ∧ (ArgMax.first g).val = 3 := by
  have left : Choice.Stable 3 (Choice.left record) 0 (2^143) :=
    Choice.margin_iff.mp (by decide +kernel)
  have right : Choice.Stable 3 (Choice.right record) 3 (2^143) :=
    Choice.margin_iff.mp (by decide +kernel)
  refine ⟨left f (fun j => ?_), right g (fun j => ?_)⟩
  · have near := hf j
    rw [(sound h).selected 0 (by decide) j.val j.isLt] at near
    change (f j - Choice.value (Choice.left record) j.val).natAbs ≤ 2^143 at near
    omega
  · have near := hg j
    rw [(sound h).selected 1 (by decide) j.val j.isLt] at near
    change (g j - Choice.value (Choice.right record) j.val).natAbs ≤ 2^143 at near
    omega

end Quantization.Mlas.Mercury

open Quantization.Mlas.Mercury in
def main (args : List String) : IO UInt32 := do
  let [dir] := args | return 2
  let read := fun name => IO.FS.readBinFile (System.FilePath.mk dir / name)
  let d : Capture := ⟨← read "activation.u8", ← read "raw.i32", ← read "before.i32",
                       ← read "after.i32", ← read "logits.f32"⟩
  if !check d then return 1
  IO.println (reprStr record)
  return 0
