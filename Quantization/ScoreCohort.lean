import Quantization.ScorePacked

/-!
# Certifying two ordered sets of observed binary64 score rows

Each row contains two *entire* score buffers, the two stored predictions
and the ground-truth label. A change is indexed by its zero-based position
in this sequence. The index is computed rather than taken from a file.
-/

namespace Quantization.Score

structure Row where
  recodeScores : Nat
  rawScores : Nat
  recode : Nat
  raw : Nat
  label : Nat

structure Row.Valid (n : Nat) (r : Row) : Prop where
  recodeWidth : r.recodeScores < 1 <<< (64*n)
  rawWidth : r.rawScores < 1 <<< (64*n)
  labelRange : r.label < n
  recodeFirst : First n r.recodeScores r.recode
  rawFirst : First n r.rawScores r.raw

def Row.check (n : Nat) (r : Row) : Bool :=
  decide (r.recodeScores < 1 <<< (64*n) ∧ r.rawScores < 1 <<< (64*n) ∧ r.label < n) &&
  accept n r.recodeScores r.recode && accept n r.rawScores r.raw

theorem Row.check_iff (n : Nat) (r : Row) : r.check n = true ↔ r.Valid n := by
  simp only [check, Bool.and_eq_true, decide_eq_true_eq, accept_iff]
  exact ⟨fun ⟨⟨⟨a,b,c⟩,d⟩,e⟩ => ⟨a,b,c,d,e⟩,
    fun ⟨a,b,c,d,e⟩ => ⟨⟨⟨a,b,c⟩,d⟩,e⟩⟩

def winner (n x : Nat) : Nat :=
  (ArgMax.first fun i : Fin (n+1) => decode (word x i.val)).val

theorem Row.Valid.winners {n : Nat} {r : Row} (h : r.Valid (n+1)) :
    winner n r.recodeScores = r.recode ∧ winner n r.rawScores = r.raw :=
  ⟨h.recodeFirst.argmax, h.rawFirst.argmax⟩

/-- Recompute both predictions directly from the bytes and retain the label.
Neither prediction field of r is read. Use n+1 score columns. -/
def Row.recomputed (n : Nat) (r : Row) : Row :=
  ⟨r.recodeScores, r.rawScores, byteWinner n (rowBytes (n+1) r.recodeScores),
    byteWinner n (rowBytes (n+1) r.rawScores), r.label⟩

theorem Row.Valid.recomputed_eq {n : Nat} {r : Row} (h : r.Valid (n+1)) :
    r.recomputed n = r := by
  rw [Row.recomputed, h.recodeFirst.byteWinner_eq h.recodeWidth,
    h.rawFirst.byteWinner_eq h.rawWidth]

def Row.changed (r : Row) := r.recode != r.raw
def Row.regressed (r : Row) := r.recode == r.label && r.raw != r.label
def Row.improved (r : Row) := r.recode != r.label && r.raw == r.label
def Row.switched (r : Row) := r.changed && r.recode != r.label && r.raw != r.label

/-- Positions are the original zero-based sample IDs in the full input. -/
def positions (offset : Nat) (p : Row → Bool) (xs : List Row) : List Nat :=
  ((xs.zipIdx offset).filter fun r => p r.1).map Prod.snd

theorem positions_nodup (offset : Nat) (p : Row → Bool) (xs : List Row) :
    (positions offset p xs).Nodup := by
  apply List.Sublist.nodup (List.filter_sublist.map Prod.snd)
  rw [List.zipIdx_map_snd]
  exact List.nodup_range' 1

theorem positions_append (offset : Nat) (p : Row → Bool) (xs ys : List Row) :
    positions offset p (xs ++ ys) = positions offset p xs ++ positions (offset + xs.length) p ys := by
  simp only [positions, List.zipIdx_append, List.filter_append, List.map_append]

theorem mem_positions {p : Row → Bool} {xs : List Row} {i : Nat} :
    i ∈ positions 0 p xs ↔ ∃ r, xs[i]? = some r ∧ p r = true := by
  simp only [positions, List.mem_map, List.mem_filter, List.mem_zipIdx_iff_getElem?]
  constructor
  · rintro ⟨⟨r, j⟩, ⟨he, hp⟩, rfl⟩
    exact ⟨r, he, hp⟩
  · rintro ⟨r, he, hp⟩
    exact ⟨(r,i), ⟨he,hp⟩, rfl⟩

structure Summary where
  rows : Nat
  recodeCorrect : Nat
  rawCorrect : Nat
  changes : List Nat
  regressions : List Nat
  improvements : List Nat
  wrongSwitches : List Nat
  deriving DecidableEq, Repr

def Summary.merge (a b : Summary) : Summary :=
  ⟨a.rows + b.rows, a.recodeCorrect + b.recodeCorrect, a.rawCorrect + b.rawCorrect,
   a.changes ++ b.changes, a.regressions ++ b.regressions,
   a.improvements ++ b.improvements, a.wrongSwitches ++ b.wrongSwitches⟩

def summarize (offset : Nat) (xs : List Row) : Summary :=
  ⟨xs.length, xs.countP (fun r => r.recode == r.label), xs.countP (fun r => r.raw == r.label),
   positions offset Row.changed xs, positions offset Row.regressed xs,
   positions offset Row.improved xs, positions offset Row.switched xs⟩

theorem summarize_append (offset : Nat) (xs ys : List Row) :
    summarize offset (xs ++ ys) =
      (summarize offset xs).merge (summarize (offset + xs.length) ys) := by
  simp only [summarize, List.length_append, List.countP_append, positions_append, Summary.merge]

/-- The three transition classes account for every changed winner and
only corrections or regressions can affect the number of correct labels. -/
def Summary.balanced (s : Summary) : Prop :=
  s.changes.length = s.regressions.length + s.improvements.length + s.wrongSwitches.length ∧
  s.recodeCorrect + s.improvements.length = s.rawCorrect + s.regressions.length

theorem summarize_balanced (offset : Nat) (xs : List Row) :
    (summarize offset xs).balanced := by
  induction xs generalizing offset with
  | nil => exact ⟨rfl, rfl⟩
  | cons r xs ih =>
    have step : (summarize offset [r]).balanced := by
      by_cases he : r.recode = r.raw
      · simp [Summary.balanced, summarize, positions, Row.changed, Row.regressed,
          Row.improved, Row.switched, he]
      by_cases ha : r.recode = r.label
      · have hb : r.raw ≠ r.label := by omega
        simp [Summary.balanced, summarize, positions, Row.changed, Row.regressed,
          Row.improved, Row.switched, ha, hb, Ne.symm hb]
      by_cases hb : r.raw = r.label <;>
        simp [Summary.balanced, summarize, positions, Row.changed, Row.regressed,
          Row.improved, Row.switched, he, ha, hb]
    have rest := ih (offset+1)
    rw [← List.singleton_append, summarize_append]
    simp only [Summary.balanced, Summary.merge, List.length_append, List.length_singleton]
      at step rest ⊢
    omega

structure Checked (n offset : Nat) (xs : List Row) (s : Summary) : Prop where
  valid : ∀ r ∈ xs, r.Valid n
  observed : summarize offset xs = s

def verify (n offset : Nat) (xs : List Row) (s : Summary) : Bool :=
  xs.all (Row.check n) && decide (summarize offset xs = s)

variable {n offset : Nat} {xs ys : List Row} {s t : Summary}

theorem verify_iff : verify n offset xs s = true ↔ Checked n offset xs s := by
  simp only [verify, Bool.and_eq_true, List.all_eq_true, Row.check_iff, decide_eq_true_eq]
  exact ⟨fun ⟨a,b⟩ => ⟨a,b⟩, fun ⟨a,b⟩ => ⟨a,b⟩⟩

theorem Checked.length (h : Checked n offset xs s) : xs.length = s.rows :=
  congrArg Summary.rows h.observed

/-- The offset for the second block is forced by the length of the first. -/
theorem Checked.append (hx : Checked n offset xs s) (hy : Checked n (offset + s.rows) ys t) :
    Checked n offset (xs ++ ys) (s.merge t) := by
  constructor
  · intro r hr
    exact (List.mem_append.mp hr).elim (hx.valid r) (hy.valid r)
  · rw [summarize_append, hx.length, hx.observed, hy.observed]

/-- Every stored prediction agrees with the exact first-index maximum
recomputed from the little-endian binary64 bytes. -/
theorem Checked.recomputed_eq (h : Checked (n+1) offset xs s) :
    xs.map (Row.recomputed n) = xs :=
  (List.map_congr_left (g := id) fun r hr => (h.valid r hr).recomputed_eq).trans (List.map_id _)

theorem Checked.from_bytes (h : Checked (n+1) offset xs s) :
    summarize offset (xs.map (Row.recomputed n)) = s := by
  rw [h.recomputed_eq, h.observed]

theorem Checked.balanced (h : Checked n offset xs s) : s.balanced := by
  rw [← h.observed]
  exact summarize_balanced _ _

theorem Checked.distinct (h : Checked n offset xs s) : s.changes.Nodup := by
  rw [← h.observed]
  exact positions_nodup _ _ _

theorem Checked.change_iff (h : Checked (n+1) 0 xs s) (i : Nat) :
    i ∈ s.changes ↔ ∃ r, xs[i]? = some r ∧ winner n r.recodeScores ≠ winner n r.rawScores := by
  rw [← h.observed]
  change i ∈ positions 0 Row.changed xs ↔ _
  rw [mem_positions]
  constructor
  · rintro ⟨r, hr, hc⟩
    obtain ⟨ha, hb⟩ := (h.valid r (List.mem_iff_getElem?.mpr ⟨i, hr⟩)).winners
    exact ⟨r, hr, by simpa [ha, hb, Row.changed] using hc⟩
  · rintro ⟨r, hr, hc⟩
    obtain ⟨ha, hb⟩ := (h.valid r (List.mem_iff_getElem?.mpr ⟨i, hr⟩)).winners
    exact ⟨r, hr, by simpa [ha, hb, Row.changed] using hc⟩

end Quantization.Score
