import Quantization.Pair.Zero
import Quantization.Choice

/-!
# One-cell interventions in the original signed Qwen2.5 graph

Each case compares an unmodified activation and its measured raw int32
output with an output in which just one cell on a centered row is zeroed.
Each logit matrix has the two complete final vocabulary rows. See DIRECT.md.
-/

namespace Quantization.Mlas.Direct
open Pair

structure Spec where
  rows : Nat
  row : Nat
  zero : Int
  first : Nat
  second : Nat
  radius : Nat
  record : Nat

def sample3 : Spec := ⟨91, 78, 253, 330, 422, 2^144,
  0xff7fffff418ffc484132ac2e41211f45417e181fff7fffff41703eea414bad21413e9d9d4178683a03000303⟩

def sample10 : Spec := ⟨62, 44, 252, 362, 425, 2^146,
  0xff7fffff41357d9541505a774171cc9d415a41b8ff7fffff412816624156507e414d8f06416d315b01000103⟩

def sample14 : Spec := ⟨39, 12, 252, 425, 356, 2^146,
  0xff7fffff412b99a04164c6dd415d7bb9414f2a82ff7fffff412e40a6415d942d41723acc414d9ce802010203⟩

structure Capture where
  activation : ByteArray
  before : ByteArray
  after : ByteArray
  logits : ByteArray

def int32 (a : ByteArray) (r j : Nat) : Int :=
  let w := Head.le32 a ((r*896+j)*4)
  if w < 2^31 then w else (w : Int) - 2^32

def token (j : Nat) := [362,425,356,422][j]?.getD 0

variable (c : Spec) (d : Capture)

def top (t : Nat) := if t = 0 then c.first else c.second
def options (t : Nat) := if t = 0 then Choice.left c.record else Choice.right c.record
def answer (t : Nat) := if t = 0 then Choice.base c.record else Choice.test c.record
def change : Int := max 0 (134*c.zero-32768)

def input (k : Nat) : Int := Head.byte d.activation (c.row*4864+k)
def word (t i : Nat) := Head.le32 d.logits ((t*151936+i)*4)
def value (t i : Nat) := Head.decode32 (word d t i)

def Shape : Prop :=
  c.row < c.rows ∧ (c.zero = 252 ∨ c.zero = 253) ∧
  d.activation.size = c.rows*4864 ∧ d.before.size = c.rows*896*4 ∧
  d.after.size = d.before.size ∧ d.logits.size = 2*151936*4

instance : Decidable (Shape c d) := by unfold Shape; infer_instance

def Cell (r j : Nat) : Prop :=
  int32 d.before r j - int32 d.after r j = (if r = c.row ∧ j = 62 then change c else 0) ∧
  (r = c.row → int32 d.after r j = 0)

instance (r j : Nat) : Decidable (Cell c d r j) := by unfold Cell; infer_instance

def Scores (t i : Nat) : Prop :=
  Head.finite32 (word d t i) ∧
  (i ≠ top c t → value d t i + 2*(c.radius : Int) < value d t (top c t))

instance (t i : Nat) : Decidable (Scores c d t i) := by unfold Scores; infer_instance

def check : Bool :=
  decide (Shape c d) &&
  ((List.range 4864).all fun k => decide (input c d k = c.zero)) &&
  ((List.range c.rows).all fun r => (List.range 896).all fun j => decide (Cell c d r j)) &&
  (List.range 2).all fun t =>
    decide (top c t < 151936) &&
    ((List.range 151936).all fun i => decide (Scores c d t i)) &&
    ((List.range 4).all fun i => decide (word d t (token i) = Choice.code (options c t) i))

structure Verified : Prop where
  shape : Shape c d
  centered : ∀ k < 4864, input c d k = c.zero
  cells : ∀ r < c.rows, ∀ j < 896, Cell c d r j
  top_lt : ∀ t < 2, top c t < 151936
  scores : ∀ t < 2, ∀ i < 151936, Scores c d t i
  selected : ∀ t < 2, ∀ i < 4, word d t (token i) = Choice.code (options c t) i

variable {c d}

theorem sound (h : check c d = true) : Verified c d := by
  simp only [check, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true, List.mem_range] at h
  obtain ⟨⟨⟨fit, center⟩, matrix⟩, rows⟩ := h
  exact ⟨fit, center, matrix, fun t ht => (rows t ht).1.1,
         fun t ht => (rows t ht).1.2, fun t ht => (rows t ht).2⟩

theorem offsets (h : check c d = true) {r k j t i : Nat}
    (hr : r < c.rows) (hk : k < 4864) (hj : j < 896) (ht : t < 2) (hi : i < 151936) :
    c.row*4864+k < d.activation.size ∧ (r*896+j)*4+3 < d.before.size ∧
    (r*896+j)*4+3 < d.after.size ∧ (t*151936+i)*4+3 < d.logits.size := by
  obtain ⟨_,_,_,_,_,_⟩ := (sound h).shape
  omega

theorem centered (h : check c d = true) (w : Nat → Int) :
    ((List.range 4864).map fun k => (input c d k - c.zero)*w k).sum = 0 := by
  have zeros (xs : List Nat) (hx : ∀ k ∈ xs, k < 4864) :
      (xs.map fun k => (input c d k-c.zero)*w k).sum = 0 := by
    induction xs with
    | nil => rfl
    | cons k xs ih =>
      simp [(sound h).centered k (hx k (by simp)), ih (fun i hi => hx i (by simp [hi]))]
  exact zeros _ (fun _ => List.mem_range.mp)

theorem one_cell (h : check c d = true) {r j : Nat} (hr : r < c.rows) (hj : j < 896) :
    (int32 d.before r j ≠ int32 d.after r j ↔ r = c.row ∧ j = 62) ∧
    (r = c.row → int32 d.after r j = 0 ∧
      int32 d.before r j = if j = 62 then zeroContribution c.zero (-7) (-127) else 0) := by
  have hz := (sound h).shape.2.1
  have pos : 0 < change c := by unfold change; omega
  have eq : zeroContribution c.zero (-7) (-127) = change c :=
    qwen_zero _ (by unfold U8; omega)
  obtain ⟨a,b⟩ := (sound h).cells r hr j hj
  rw [eq]
  by_cases er : r = c.row
  · have after := b er
    by_cases ej : j = 62 <;> simp [er, ej] at a after ⊢ <;> omega
  · simp [er] at a ⊢
    omega

theorem unrestricted (h : check c d = true) {t : Nat} (ht : t < 2) {f : Fin 151936 → Int}
    (hf : ∀ j, (f j - value d t j.val).natAbs ≤ c.radius) :
    (ArgMax.first f).val = top c t := by
  have hw := (sound h).top_lt t ht
  apply Classical.byContradiction
  intro ne
  have gap := ((sound h).scores t ht _ (ArgMax.first f).isLt).2 ne
  have best := (ArgMax.first_spec f ⟨top c t,hw⟩).1
  have a := hf ⟨top c t,hw⟩
  have b := hf (ArgMax.first f)
  dsimp only at a
  omega

/-- A compact answer record is checked even when the unrestricted winner
    (330 on the first baseline) falls outside the offered choices. -/
def choices (c : Spec) :=
  (List.range 2).all fun t => Choice.margin 3 (options c t) (answer c t) c.radius

theorem selected (h : check c d = true) (hc : choices c = true)
    {t : Nat} (ht : t < 2) {g : Fin 4 → Int}
    (hg : ∀ j, (g j - value d t (token j.val)).natAbs ≤ c.radius) :
    (ArgMax.first g).val = answer c t := by
  simp only [choices, List.all_eq_true, List.mem_range] at hc
  refine Choice.margin_iff.mp (hc t ht) g (fun i => ?_)
  have a := hg i
  unfold value at a
  rw [(sound h).selected t ht i.val i.isLt] at a
  change (g i - Choice.value (options c t) i.val).natAbs ≤ c.radius at a
  omega

def result (c : Spec) (base gold : Nat) : Prop :=
  choices c = true ∧ Choice.Valid c.radius c.record ∧
  Choice.width c.record = 4 ∧ Choice.label c.record = gold ∧
  Choice.base c.record = base ∧ Choice.test c.record = gold

theorem answers :
    result sample3 0 3 ∧ result sample10 0 1 ∧ result sample14 1 2 := by
  unfold result
  simp only [← Choice.check_iff]
  decide +kernel

/-- The same radius 1/8 applies to both unrestricted and selected
    winners of the unreordered graph at samples 10 and 14. -/
theorem direct (h : check c d = true) (hc : c = sample10 ∨ c = sample14)
    {t : Nat} (ht : t < 2) {f : Fin 151936 → Int} {g : Fin 4 → Int}
    (hf : ∀ j, (f j - value d t j.val).natAbs ≤ 2^146)
    (hg : ∀ j, (g j - value d t (token j.val)).natAbs ≤ 2^146) :
    (ArgMax.first f).val = top c t ∧ (ArgMax.first g).val = answer c t ∧
    token (ArgMax.first g).val = (ArgMax.first f).val := by
  have hr : c.radius = 2^146 := by rcases hc with rfl|rfl <;> rfl
  have ok : choices c = true := by
    rcases hc with rfl|rfl
    · exact answers.2.1.1
    · exact answers.2.2.1
  rw [← hr] at hf hg
  rw [unrestricted h ht hf, selected h ok ht hg]
  have : t = 0 ∨ t = 1 := by omega
  rcases hc with rfl|rfl <;> rcases this with rfl|rfl <;> decide +kernel

end Quantization.Mlas.Direct

open Quantization.Mlas.Direct in
def main (args : List String) : IO UInt32 := do
  let [path] := args | return 2
  let mut verdict := #[]
  for (sample, c) in [("3", sample3), ("10", sample10), ("14", sample14)] do
    let read := fun name => IO.FS.readBinFile (System.FilePath.mk path / sample / name)
    let data : Capture := ⟨← read "activation.u8", ← read "before.i32",
                             ← read "after.i32", ← read "logits.f32"⟩
    if !check c data then return 1
    verdict := verdict.push [c.record, c.first, c.second]
  IO.println (reprStr verdict.toList)
  return 0
