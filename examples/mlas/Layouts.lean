import Quantization.Choice

/-!
# Which combinations of two permutations give the correct answer?

The first switch replaces two K channels of layer 3's MLP down projection.
The second switch reorders the other 167 projections. Each record begins
with the width minus one, gold index and both winners in the low four
bytes. The scores are the captured little-endian binary32 words.
See ARC.md for provenance and attribution.
-/

namespace Quantization.Mlas.Layouts
open Choice

structure Grid where
  original : Nat
  reordered : Nat

def record (d : Grid) (others : Bool) := if others then d.reordered else d.original

def scores (d : Grid) (swap others : Bool) :=
  let r := record d others
  if swap then right r else left r

def proposed (d : Grid) (swap others : Bool) :=
  let r := record d others
  if swap then test r else base r

def radius : Nat := 2^144 -- 1/32 in units of 2⁻¹⁴⁹

def check (d : Grid) (gold e : Nat) (rule : Bool → Bool → Bool) : Bool :=
  decide (gold < 4) && [false, true].all fun others =>
    let r := record d others
    decide (r < 2^352 ∧ width r = 4 ∧ label r = gold) &&
    [false, true].all fun swap =>
      let x := scores d swap others
      let w := proposed d swap others
      well 3 x && margin 3 x w e && decide (w = gold ↔ rule swap others = true)

def CorrectWhen (d : Grid) (gold e : Nat) (rule : Bool → Bool → Bool) : Prop :=
  ∀ swap others, label (record d others) = gold ∧ Well 3 (scores d swap others) ∧
    ∀ f, Within 3 (scores d swap others) e f →
      ((ArgMax.first f).val = gold ↔ rule swap others = true)

theorem sound {d : Grid} {gold e : Nat} {rule : Bool → Bool → Bool}
    (h : check d gold e rule = true) : CorrectWhen d gold e rule := by
  simp only [check, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true] at h
  intro swap others
  obtain ⟨⟨_, _, labelOk⟩, choices⟩ := h.2 others (by cases others <;> simp)
  obtain ⟨⟨ok, m⟩, chosen⟩ := choices swap (by cases swap <;> simp)
  refine ⟨labelOk, well_iff.mp ok, fun f hf => ?_⟩
  rw [margin_iff.mp m f hf]
  exact chosen

-- ARC-Challenge test rows 2, 3, 4 in source order.
def mercury408547 : Grid := ⟨
  0xff7fffff41933b18419baa204196e4ba419ad3caff7fffff4139326c413392f8411f80004141710102000203,
  0xff7fffff419fdfa341a135e341a2993441988829ff7fffff413c182241397b4c4120dca441604d8401000203⟩

def mercury407327 : Grid := ⟨
  0xff7fffff41337b574135092741454b7c416cff98ff7fffff41703eea414bad21413e9d9d4178683a00000303,
  0xff7fffff419216a1418e0524418ae9b941880349ff7fffff416c875e4152fddc413887a541714e0f03000303⟩

def mcas2006 : Grid := ⟨
  0xff7fffff41a4093c41a9543a41a09d3a4195cc2dff7fffff4147fce341506a7a414a9fe041476e1402020303,
  0xff7fffff419f87a341a689f641a05fbf419044e1ff7fffff414f1613413cbc9c4138ed99414254b202030303⟩

theorem pattern :
    CorrectWhen mercury408547 2 radius (fun s o => s && !o) ∧
    CorrectWhen mercury407327 3 radius (fun s o => s && o) ∧
    CorrectWhen mcas2006 3 radius (fun s o => !s && o) := by
  exact ⟨sound (by decide +kernel), sound (by decide +kernel), sound (by decide +kernel)⟩

/-- With either switch on, exactly one answer is correct. Which one depends
    on the combination. Each score can vary independently by up to 1/32. -/
theorem hits {s o : Bool} {f g h : Fin 4 → Int}
    (hf : Within 3 (scores mercury408547 s o) radius f)
    (hg : Within 3 (scores mercury407327 s o) radius g)
    (hh : Within 3 (scores mcas2006 s o) radius h) :
    (if (ArgMax.first f).val = 2 then 1 else 0) +
    (if (ArgMax.first g).val = 3 then 1 else 0) +
    (if (ArgMax.first h).val = 3 then 1 else 0) = if s || o then 1 else 0 := by
  have a := (pattern.1 s o).2.2 f hf
  have b := (pattern.2.1 s o).2.2 g hg
  have c := (pattern.2.2 s o).2.2 h hh
  cases s <;> cases o <;> simp [a, b, c]

-- ARC-Challenge test row 14. Either switch alone is right, both are wrong.
def mercury7212993 : Grid := ⟨
  0xff7fffff419a05b4419ade0f419a25d04188e3a1ff7fffff412e40a6415d942d41723acc414d9ce802010203,
  0xff7fffff419a8e5e4197678c419a5209418b7132ff7fffff4137e0b641686be2416076bb415a005a03020203⟩

theorem reversal : CorrectWhen mercury7212993 2 (2^142) (fun s o => s != o) :=
  sound (by decide +kernel)

end Quantization.Mlas.Layouts

open Quantization.Mlas.Layouts in
def main : IO Unit :=
  IO.println (reprStr ([mercury408547, mercury407327, mcas2006, mercury7212993].map fun d =>
    [d.original, d.reordered]))
