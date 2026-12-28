import Binary32
import Paired

/-!
Pair the observed stem Hamming distance with the final output vectors
at the same row index. For distance one, check both scalar formulas and
count changes of winner, both with and without a tie at the cutoff.
-/

namespace MobileNet.ImageNetV2.Cases

open Threshold

/-- Stored in image order. The distance is an external measurement. -/
structure Tag where
  distance : Nat
  witness : Option Observation

def Tag.valid (t : Tag) : Bool :=
  match t.witness with
  | none => decide (t.distance ≠ 1 ∧ t.distance ≤ 401408)
  | some w => t.distance == 1 && agrees w

theorem Tag.checked {t : Tag} (h : t.valid = true) (one : t.distance = 1) :
    ∃ w, t.witness = some w ∧ agrees w = true := by
  unfold Tag.valid at h
  cases e : t.witness with
  | none => simp [e, one] at h
  | some w =>
    simp only [e, one, beq_self_eq_true, Bool.true_and] at h
    exact ⟨w, rfl, h⟩

/-- Count competitors at least as large as the winner, including itself. -/
def unique (p : Prediction) : Bool :=
  count 1001 p.codes (lane p.codes p.winner) 1001 == 1

theorem unique_winner {p : Prediction} (hp : p.winner < 1001) (h : unique p = true)
    (j : Nat) (hj : j < 1001) (other : j ≠ p.winner) :
    lane p.codes j < lane p.codes p.winner := by
  let competitors := fun k =>
    decide (lane p.codes p.winner < lane p.codes k ∨
      lane p.codes p.winner = lane p.codes k ∧ k < 1001)
  have ht : lane p.codes p.winner < 256 := Nat.mod_lt _ (by decide)
  rw [unique, beq_iff_eq, count_eq _ _ _ _ (by decide) ht, above,
    List.countP_eq_length_filter, List.length_eq_one_iff] at h
  obtain ⟨i, hi⟩ := h
  change (List.range 1001).filter competitors = [i] at hi
  have hw : p.winner ∈ (List.range 1001).filter competitors := by
    simp [competitors, hp]
  rw [hi, List.mem_singleton] at hw
  by_cases he : lane p.codes j < lane p.codes p.winner
  · exact he
  have hm : j ∈ (List.range 1001).filter competitors := by
    simp only [List.mem_filter, List.mem_range, competitors, decide_eq_true_eq]
    omega
  rw [hi, List.mem_singleton] at hm
  omega

def selected (rows : List Row) (tags : List Tag) : List Row :=
  ((rows.zip tags).filter (fun x => x.2.distance == 1)).map Prod.fst

/-- Restrict to rows with a different winner. Each count is a transition
    between the pristine delegate and its Q31 first-convolution variant. -/
structure Moves where
  changed : Nat
  lost : Nat
  gained : Nat
  deriving DecidableEq

def moves (rs : List Row) : Moves :=
  ⟨rs.length, rs.countP (fun r => r.anchor.hit 1 && !(r.left.hit 1)),
    rs.countP (fun r => !r.anchor.hit 1 && r.left.hit 1)⟩

structure Totals where
  single : Nat
  allMoves : Moves
  untied : Moves
  deriving DecidableEq

def totals (rs : List Row) (ts : List Tag) : Totals :=
  let one := selected rs ts
  let switched := one.filter (fun r => r.anchor.winner != r.left.winner)
  ⟨one.length, moves switched,
    moves (switched.filter fun r => unique r.anchor && unique r.left)⟩

def Moves.merge (a b : Moves) : Moves :=
  ⟨a.changed + b.changed, a.lost + b.lost, a.gained + b.gained⟩

def Totals.merge (a b : Totals) : Totals :=
  ⟨a.single + b.single, a.allMoves.merge b.allMoves, a.untied.merge b.untied⟩

theorem totals_append (a b : List Row) (t u : List Tag) (ht : a.length = t.length) :
    totals (a ++ b) (t ++ u) = (totals a t).merge (totals b u) := by
  simp only [totals, selected, moves, Totals.merge, Moves.merge, List.zip_append ht,
    List.filter_append, List.map_append, List.length_append, List.countP_append]

def Certified (rs : List Row) (ts : List Tag) (s : Totals) : Prop :=
  rs.length = ts.length ∧ ts.all Tag.valid = true ∧ totals rs ts = s

instance (rs : List Row) (ts : List Tag) (s : Totals) : Decidable (Certified rs ts s) := by
  unfold Certified
  infer_instance

theorem join {a b : List Row} {t u : List Tag} {s r : Totals} (left : Certified a t s)
    (right : Certified b u r) : Certified (a ++ b) (t ++ u) (s.merge r) := by
  refine ⟨?_, ?_, ?_⟩
  · simp only [List.length_append, left.1, right.1]
  · simp only [List.all_append, left.2.1, right.2.1, Bool.and_self]
  · rw [totals_append _ _ _ _ left.1, left.2.2, right.2.2]

theorem Certified.one {rs : List Row} {ts : List Tag} {s : Totals} (h : Certified rs ts s)
    (i : Nat) (hi : i < ts.length) (one : ts[i].distance = 1) :
    ∃ w, ts[i].witness = some w ∧ ∃ c, channels[w.channel]? = some c ∧
      (candidate c w.acc : Int) - 128 = w.alternative ∧
      (search (target c) w.acc 255 : Int) - 128 = w.original ∧
      (w.original = w.alternative + 1 ∨ w.original = w.alternative - 1) := by
  obtain ⟨w, hw, ok⟩ := Tag.checked (List.all_eq_true.mp h.2.1 ts[i]
    (List.getElem_mem hi)) one
  exact ⟨w, hw, observed ok⟩

theorem Certified.binary {rs : List Row} {ts : List Tag} {s : Totals} (h : Certified rs ts s)
    (i : Nat) (hi : i < ts.length) (one : ts[i].distance = 1) :
    ∃ w, ts[i].witness = some w ∧ ∃ b, Binary32.bits[w.channel]? = some b ∧
      Binary32.output w.acc b - 128 = w.original := by
  obtain ⟨w, hw, ok⟩ := Tag.checked (List.all_eq_true.mp h.2.1 ts[i]
    (List.getElem_mem hi)) one
  exact ⟨w, hw, Binary32.observation ok⟩

end MobileNet.ImageNetV2.Cases
