import Quantization.Greedy

/-!
# Multiple choice from full vocabulary rows

The ARC protocol gathers three to five answer tokens, in answer order,
and pads the rest of a five-word row with binary32's least finite value.
The label order and the vocabulary order need not coincide.

After `lake --wfail build qgreedy`, run from the repository root.

```
lake env lean --run examples/mlas/Choices.lean [--codes A B C D E] VOCAB DIR KEY ...
```

Each byte of `DIR/widths.u8` gives the number of allowed answers for
one row. Each KEY names three row-major little-endian files in DIR.
`KEY.f32` stores VOCAB words per row, `KEY.choices.f32` stores five
words per row, and `KEY.pred.i32` stores one zero-based answer index
per row. The five decimal token IDs default to the Qwen continuations.
Each JSON result row starts with the verified answer index followed by
the unpadded answer scores in units of 2⁻¹⁴⁹. The outer list follows
the order of keys. Use `qgreedy --rows` separately for the maximum and
finiteness of the entire vocabulary, including non-answer tokens.
-/

namespace Quantization.Mlas.Choices
open Greedy

/-- Qwen's single-token continuations of "Answer:" with a space then A to E. -/
def qwenCodes : Array Nat := #[362, 425, 356, 422, 468]

structure Capture where
  vocab : Nat
  codes : Array Nat
  widths : ByteArray
  full : ByteArray
  choices : ByteArray
  pred : ByteArray

variable (d : Capture)

def code (j : Nat) := d.codes.getD j 0
def Labels : Prop :=
  d.codes.size = 5 ∧ d.codes.toList.Nodup ∧ ∀ j < 5, code d j < d.vocab

def labels : Bool :=
  decide (d.codes.size = 5 ∧ d.codes.toList.Nodup) &&
    (List.range 5).all fun j => decide (code d j < d.vocab)

theorem labels_iff : labels d = true ↔ Labels d := by
  simp [labels, Labels, and_assoc]

def width (i : Nat) := Head.byte d.widths i
def winner (i : Nat) := Head.le32 d.pred (i*4)
def word (i j : Nat) := Head.le32 d.full ((i*d.vocab + code d j)*4)
def choice (i j : Nat) := Head.le32 d.choices ((i*5+j)*4)
def score (i j : Nat) := Head.decode32 (word d i j)

def check : Bool :=
  labels d && decide (d.full.size = d.widths.size*d.vocab*4) &&
    Rows.check d.choices d.pred 5 d.widths.size &&
    (List.range d.widths.size).all fun i =>
      decide (3 ≤ width d i ∧ width d i ≤ 5 ∧ winner d i < width d i) &&
      (List.range 5).all fun j =>
        decide (choice d i j = if j < width d i then word d i j else 0xff7fffff)

structure Verdict (i : Nat) : Prop where
  allowed : 3 ≤ width d i ∧ width d i ≤ 5 ∧ winner d i < width d i
  selected : ∀ j < 5, choice d i j = if j < width d i then word d i j else 0xff7fffff
  finite : ∀ j < width d i, Head.finite32 (word d i j)
  best : ∀ j < width d i, score d i j ≤ score d i (winner d i) ∧
    (j < winner d i → score d i j < score d i (winner d i))

variable {d} {i j : Nat}

/-- Every accepted prediction is the earliest maximum on the actual
    answer tokens. No claim depends on the columns used for padding. -/
theorem sound (h : check d = true) :
    Labels d ∧ d.full.size = d.widths.size*d.vocab*4 ∧
    Rows.Fits d.choices d.pred 5 d.widths.size ∧ ∀ i < d.widths.size, Verdict d i := by
  simp only [check, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true, List.mem_range] at h
  obtain ⟨⟨⟨hv, hf⟩, ok⟩, table⟩ := h
  obtain ⟨fit, rows⟩ := (Rows.check_iff (n := 4)).mp ok
  refine ⟨(labels_iff d).mp hv, hf, fit, fun i hi => ?_⟩
  obtain ⟨allowed, selected⟩ := table i hi
  obtain ⟨finite, first⟩ := rows i hi
  have use (j : Nat) (hj : j < width d i) : choice d i j = word d i j := by
    rw [selected j (Nat.lt_of_lt_of_le hj allowed.2.1), ite_eq_left hj]
  refine ⟨allowed, selected, ?_, ?_⟩
  · intro j hj
    rw [← use j hj]
    exact finite _ (Nat.lt_of_lt_of_le hj allowed.2.1)
  · intro j hj
    let f (k : Fin 5) := Head.decode32 (choice d i k.val)
    change (ArgMax.first f).val = winner d i at first
    have m := ArgMax.first_spec f ⟨j, Nat.lt_of_lt_of_le hj allowed.2.1⟩
    change Head.decode32 (choice d i j) ≤ Head.decode32 (choice d i (ArgMax.first f).val) ∧
      (j < (ArgMax.first f).val →
        Head.decode32 (choice d i j) < Head.decode32 (choice d i (ArgMax.first f).val)) at m
    rw [first, use j hj, use _ allowed.2.2] at m
    exact m

theorem offsets (h : check d = true) (hi : i < d.widths.size) (hj : j < 5) :
    j < d.codes.size ∧ code d j < d.vocab ∧ (i*d.vocab + code d j)*4+3 < d.full.size ∧
    (i*5+j)*4+3 < d.choices.size ∧ i*4+3 < d.pred.size := by
  obtain ⟨hv, hf, fit, _⟩ := sound h
  have hc := hv.2.2 j hj
  have := Head.matrix_lt hi hc
  obtain ⟨hp, ha⟩ := Rows.offset_lt fit hi hj
  exact ⟨hv.1.symm ▸ hj, hc, by omega, ha, hp⟩

/-- Index characterization for the unpadded choice set, even for tied scores. -/
theorem first (h : check d = true) (hi : i < d.widths.size)
    {n : Nat} (hn : width d i = n+1) :
    (ArgMax.first (n := n) fun j => score d i j.val).val = winner d i := by
  have v := (sound h).2.2.2 i hi
  let f (j : Fin (n+1)) := score d i j.val
  let a := ArgMax.first f
  have ha : a.val < width d i := hn.symm ▸ a.isLt
  have hw : winner d i < n + 1 := hn ▸ v.allowed.2.2
  have one := v.best a.val ha
  have two := ArgMax.first_spec f ⟨winner d i, hw⟩
  change a.val = winner d i
  exact Nat.le_antisymm (Nat.le_of_not_lt fun hr => Int.not_lt.mpr one.1 (two.2 hr))
    (Nat.le_of_not_lt fun hr => Int.not_lt.mpr two.1 (one.2 hr))

/-- A changed answer forces a strict gain in the new winner's relative
    score. One of the two margins can be zero, including signed zero. -/
theorem swing {e : Capture} (hd : check d = true) (he : check e = true)
    (hs : d.widths = e.widths) (hi : i < d.widths.size)
    (change : winner d i ≠ winner e i) :
    let x := winner d i
    let y := winner e i
    let before := score d i x - score d i y
    let after := score e i y - score e i x
    0 ≤ before ∧ 0 ≤ after ∧ 0 < before + after ∧
    before + after = (score e i y - score d i y) - (score e i x - score d i x) := by
  have a := (sound hd).2.2.2 i hi
  have b := (sound he).2.2.2 i (hs ▸ hi)
  have same : width d i = width e i := by simp only [width, hs]
  have one := a.best (winner e i) (same.symm ▸ b.allowed.2.2)
  have two := b.best (winner d i) (same ▸ a.allowed.2.2)
  dsimp only
  omega

end Quantization.Mlas.Choices

open Quantization.Mlas.Choices

private def parse : List String → Option (Array Nat × List String)
  | "--codes" :: a :: b :: c :: d :: e :: rest => do
    pure (#[← a.toNat?, ← b.toNat?, ← c.toNat?, ← d.toNat?, ← e.toNat?], rest)
  | "--codes" :: _ => none
  | rest => some (qwenCodes, rest)

def main (args : List String) : IO UInt32 := do
  let some (codes, vocab :: path :: keys) := parse args | return 2
  let some n := vocab.toNat? | return 2
  if keys.isEmpty then return 2
  let load := fun name => IO.FS.readBinFile (System.FilePath.mk path / name)
  let widths ← load "widths.u8"
  let mut result := #[]
  for key in keys do
    let d : Capture := ⟨n, codes, widths, ← load (key ++ ".f32"), ← load (key ++ ".choices.f32"),
      ← load (key ++ ".pred.i32")⟩
    if !check d then return 1
    let rows := (List.range widths.size).map fun i =>
      (winner d i : Int) :: (List.range (width d i)).map (score d i)
    result := result.push rows
  IO.println (reprStr result.toList)
  return 0
