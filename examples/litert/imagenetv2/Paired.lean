import Rank

/-!
One row contains five measured unsigned output vectors. The first three
also supply an expected winning index and a zero-based rank for the true
label. Verify every individual row, then combine measured counts across
consecutive blocks without dropping a row or resetting the label index.
-/

namespace MobileNet.ImageNetV2

structure Prediction where
  codes : Nat
  winner : Nat
  place : Nat

structure Row where
  anchor : Prediction
  left : Prediction
  right : Prediction
  extension : Nat
  portable : Nat
  leftDiff : Nat
  rightDiff : Nat

/-- Filenames are ordered within each class. Each successive group of
    1,000 inputs visits the same numeric class order. Zero is background. -/
def label (index : Nat) := index % 1000 + 1

theorem label_bounds (i : Nat) : 1 ≤ label i ∧ label i < 1001 := by
  unfold label
  omega

def Prediction.check (p : Prediction) (y : Nat) : Bool :=
  decide (p.winner < 1001) && position 1001 p.codes p.winner == 0 &&
  position 1001 p.codes y == p.place

def Prediction.Correct (p : Prediction) (y : Nat) : Prop :=
  p.winner < 1001 ∧ rank 1001 (lane p.codes) p.winner = 0 ∧
  rank 1001 (lane p.codes) y = p.place

theorem Prediction.check_iff (p : Prediction) (y : Nat) :
    p.check y = true ↔ p.Correct y := by
  simp only [check, Correct, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq,
    position_eq 1001 _ _ (by decide), and_assoc]

theorem Prediction.Correct.winner_eq {p : Prediction} {y : Nat} (h : p.Correct y) :
    p.winner = (Quantization.ArgMax.first
      (fun j : Fin 1001 => Int.ofNat (lane p.codes j.val))).val :=
  congrArg Fin.val ((rank_zero_iff _ ⟨p.winner, h.1⟩).mp h.2.1)

def Prediction.hit (p : Prediction) (k : Nat) : Bool := decide (p.place < k)

theorem Prediction.Correct.hit_iff {p : Prediction} {y : Nat} (h : p.Correct y) (k : Nat) :
    p.hit k = true ↔
      ((List.range 1001).countP fun j =>
        decide (lane p.codes y < lane p.codes j ∨
          lane p.codes y = lane p.codes j ∧ j < y)) < k := by
  rw [hit, decide_eq_true_eq, ← h.2.2]
  rfl

def Row.check (r : Row) (i : Nat) : Bool :=
  r.extension == r.anchor.codes && r.portable == r.anchor.codes &&
  r.anchor.check (label i) && r.left.check (label i) && r.right.check (label i) &&
  hamming 1001 r.anchor.codes r.left.codes == r.leftDiff &&
  hamming 1001 r.anchor.codes r.right.codes == r.rightDiff

def differences (a b : Nat) :=
  (List.range 1001).countP fun j => decide (lane a j ≠ lane b j)

def Row.Correct (r : Row) (i : Nat) : Prop :=
  r.extension = r.anchor.codes ∧ r.portable = r.anchor.codes ∧
  r.anchor.Correct (label i) ∧ r.left.Correct (label i) ∧ r.right.Correct (label i) ∧
  differences r.anchor.codes r.left.codes = r.leftDiff ∧
  differences r.anchor.codes r.right.codes = r.rightDiff

theorem Row.check_iff (r : Row) (i : Nat) : r.check i = true ↔ r.Correct i := by
  simp only [check, Correct, Bool.and_eq_true, beq_iff_eq, Prediction.check_iff, differences,
    hamming_eq 1001 _ _ (by decide), and_assoc]

def verify : Nat → List Row → Bool
  | _, [] => true
  | i, r :: rs => r.check i && verify (i+1) rs

theorem verify_iff (i : Nat) (rs : List Row) :
    verify i rs = true ↔ ∀ j (hj : j < rs.length), rs[j].Correct (i+j) := by
  induction rs generalizing i with
  | nil => simp [verify]
  | cons r rs ih =>
    rw [verify, Bool.and_eq_true, Row.check_iff, ih]
    constructor
    · rintro ⟨h, rest⟩ (_ | j) hj
      · exact h
      · simpa only [List.getElem_cons_succ, Nat.add_assoc, Nat.add_comm 1] using
          rest j (Nat.lt_of_succ_lt_succ hj)
    · intro h
      exact ⟨h 0 (by simp), fun j hj => by
        simpa only [List.getElem_cons_succ, Nat.add_assoc, Nat.add_comm 1] using
          h (j+1) (Nat.succ_lt_succ hj)⟩

theorem verify_append (i : Nat) (a b : List Row) :
    verify i (a ++ b) = (verify i a && verify (i + a.length) b) := by
  induction a generalizing i with
  | nil => simp [verify]
  | cons r rs ih =>
    simp only [List.cons_append, List.length_cons, verify, ih, Bool.and_assoc,
      Nat.add_assoc, Nat.add_comm 1]

/-- Correct totals and the two directional transitions vs the anchor model. -/
structure Counts where
  correct : Nat
  lost : Nat
  gained : Nat
  deriving DecidableEq

def compare (rs : List Row) (pick : Row → Prediction) (k : Nat) : Counts :=
  ⟨rs.countP (fun r => (pick r).hit k),
   rs.countP (fun r => r.anchor.hit k && !(pick r).hit k),
   rs.countP (fun r => !r.anchor.hit k && (pick r).hit k)⟩

structure Variant where
  top1 : Counts
  top5 : Counts
  winnerChanges : Nat
  scoreChanges : Nat
  deriving DecidableEq

def variant (rs : List Row) (pick : Row → Prediction) (diff : Row → Nat) : Variant :=
  ⟨compare rs pick 1, compare rs pick 5,
    rs.countP (fun r => r.anchor.winner != (pick r).winner), (rs.map diff).sum⟩

structure Summary where
  size : Nat
  anchor1 : Nat
  anchor5 : Nat
  left : Variant
  right : Variant
  deriving DecidableEq

def summary (rs : List Row) : Summary :=
  ⟨rs.length, rs.countP (fun r => r.anchor.hit 1), rs.countP (fun r => r.anchor.hit 5),
    variant rs Row.left Row.leftDiff, variant rs Row.right Row.rightDiff⟩

def Counts.merge (a b : Counts) : Counts :=
  ⟨a.correct + b.correct, a.lost + b.lost, a.gained + b.gained⟩

def Variant.merge (a b : Variant) : Variant :=
  ⟨a.top1.merge b.top1, a.top5.merge b.top5,
    a.winnerChanges + b.winnerChanges, a.scoreChanges + b.scoreChanges⟩

def Summary.merge (a b : Summary) : Summary :=
  ⟨a.size + b.size, a.anchor1 + b.anchor1, a.anchor5 + b.anchor5,
    a.left.merge b.left, a.right.merge b.right⟩

theorem summary_append (a b : List Row) : summary (a ++ b) = (summary a).merge (summary b) := by
  simp only [summary, variant, compare, Summary.merge, Variant.merge, Counts.merge,
    List.length_append, List.countP_append, List.map_append, List.sum_append]

def Checked (i : Nat) (rs : List Row) (s : Summary) : Prop :=
  verify i rs = true ∧ summary rs = s

instance (i : Nat) (rs : List Row) (s : Summary) : Decidable (Checked i rs s) := by
  unfold Checked
  infer_instance

theorem join {i : Nat} {a b : List Row} {s t : Summary}
    (left : Checked i a s) (right : Checked (i + s.size) b t) :
    Checked i (a ++ b) (s.merge t) := by
  have hsize : a.length = s.size := congrArg Summary.size left.2
  constructor
  · rw [verify_append, left.1, hsize, right.1]
    rfl
  · rw [summary_append, left.2, right.2]

theorem Checked.row {i : Nat} {rs : List Row} {s : Summary}
    (h : Checked i rs s) (j : Nat) (hj : j < rs.length) : rs[j].Correct (i+j) :=
  (verify_iff i rs).mp h.1 j hj

end MobileNet.ImageNetV2
