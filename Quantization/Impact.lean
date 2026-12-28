import Quantization.Decisions

/-!
A labeled audit for a finite cohort. Regressions and improvements can cancel
in the total number of correct predictions. A switch between two wrong
classes never affects that total. These statements apply to any cohort.
-/

namespace Quantization.ArgMax

structure Impact where
  rows : Nat
  referenceCorrect : Nat
  directCorrect : Nat
  changes : Nat
  improvements : Nat
  regressions : Nat
  wrongSwitches : Nat
  robust : Nat
  deriving DecidableEq, Repr

namespace Impact

def empty : Impact := ⟨0, 0, 0, 0, 0, 0, 0, 0⟩

def merge (a b : Impact) : Impact :=
  ⟨a.rows + b.rows, a.referenceCorrect + b.referenceCorrect,
   a.directCorrect + b.directCorrect, a.changes + b.changes,
   a.improvements + b.improvements, a.regressions + b.regressions,
   a.wrongSwitches + b.wrongSwitches, a.robust + b.robust⟩

theorem merge_assoc (a b c : Impact) : (a.merge b).merge c = a.merge (b.merge c) := by
  simp only [merge, Nat.add_assoc]

theorem empty_merge (a : Impact) : empty.merge a = a := by
  simp [empty, merge]

def Balanced (a : Impact) : Prop :=
  a.directCorrect + a.regressions = a.referenceCorrect + a.improvements ∧
  a.changes = a.improvements + a.regressions + a.wrongSwitches ∧
  a.robust + a.changes ≤ a.rows

theorem Balanced.merge {a b : Impact} (ha : a.Balanced) (hb : b.Balanced) :
    (a.merge b).Balanced := by
  unfold Balanced at *
  simp only [Impact.merge]
  omega

end Impact

variable {n : Nat}

abbrev Sample (n : Nat) := Vector Int (n+1) × Fin (n+1)

def classify (a : Decision (n+1)) (label : Fin (n+1)) : Impact :=
  let r := a.reference
  let d := a.direct
  ⟨1, if r = label then 1 else 0, if d = label then 1 else 0,
   if d ≠ r then 1 else 0, if r ≠ label ∧ d = label then 1 else 0,
   if r = label ∧ d ≠ label then 1 else 0,
   if d ≠ r ∧ r ≠ label ∧ d ≠ label then 1 else 0, a.robust.toNat⟩

theorem classify_balanced (a : Decision (n+1)) (label : Fin (n+1))
    (safe : a.robust = true → a.direct = a.reference) :
    (classify a label).Balanced := by
  by_cases h : a.direct = a.reference
  · by_cases hr : a.reference = label <;> cases hb : a.robust <;>
      simp [Impact.Balanced, classify, h, hr, hb]
  · have hb : a.robust = false := Bool.eq_false_iff.mpr (fun e => h (safe e))
    by_cases hr : a.reference = label
    · have hd : a.direct ≠ label := by omega
      simp [Impact.Balanced, classify, hr, hd, hb]
    · have hr' : label ≠ a.reference := Ne.symm hr
      by_cases hd : a.direct = label <;>
        simp [Impact.Balanced, classify, h, hr, hr', hd, hb]

def tally (p : Params) : List (Sample n) → Impact
  | [] => .empty
  | (scores, label) :: rest => (classify (audit p scores.get) label).merge (tally p rest)

theorem tally_append (p : Params) (a b : List (Sample n)) :
    tally p (a ++ b) = (tally p a).merge (tally p b) := by
  induction a with
  | nil => simp only [List.nil_append, tally, Impact.empty_merge]
  | cons row rest ih =>
    rcases row with ⟨scores, label⟩
    rw [List.cons_append, tally, tally, ih, Impact.merge_assoc]

theorem tally_balanced {p : Params} (hp : p.Legal) (rows : List (Sample n)) :
    (tally p rows).Balanced := by
  induction rows with
  | nil => simp [tally, Impact.empty, Impact.Balanced]
  | cons row rest ih =>
    rcases row with ⟨scores, label⟩
    exact (classify_balanced _ label (robust_same hp scores.get)).merge ih

end Quantization.ArgMax
