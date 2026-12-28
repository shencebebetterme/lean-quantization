import Quantization.ScoreMargin

/-!
# Sharp uniform score tolerances for a finite cohort

The perturbed scores may use a common positive denominator d in units
of 2^(-1074), or be finite binary64 words. In both models each score
may move independently, including in opposite directions in the same row.
-/

namespace Quantization.Score.Margin

/-- Coordinates of an extremal pair, using zero-based input positions. -/
structure Spot where
  sample : Nat
  pick : Nat
  rival : Nat

def AtSpot (n : Nat) (xs : List Row) (path : Path) (k : Spot) (pred : Nat → Prop) : Prop :=
  match xs[k.sample]? with
  | none => False
  | some r => path.pick r = k.pick ∧ k.rival < n ∧ k.rival ≠ k.pick ∧ pred (path.scores r)

instance (n : Nat) (xs : List Row) (path : Path) (k : Spot) (pred : Nat → Prop)
    [DecidablePred pred] : Decidable (AtSpot n xs path k pred) := by
  unfold AtSpot
  split <;> infer_instance

/-- This pair realizes the minimum gap. If any competitor can win a tie
at that gap, the exhibited pair must also have the earlier competitor. -/
def Tight (n : Nat) (xs : List Row) (path : Path) (s : Limits) (k : Spot) : Prop :=
  AtSpot n xs path k fun x =>
    value x k.pick - value x k.rival = (s.gap : Int) ∧ decide (k.rival < k.pick) = s.earlier

instance (n : Nat) (xs : List Row) (path : Path) (s : Limits) (k : Spot) :
    Decidable (Tight n xs path s k) := by
  unfold Tight
  infer_instance

/-- Replace the winner and one rival with the two finite words u and v.
All other words can stay fixed. -/
def Breaks (n : Nat) (xs : List Row) (path : Path) (s : Limits) (k : Spot) (u v : Nat) : Prop :=
  AtSpot n xs path k fun x =>
    finite u ∧ finite v ∧
    value x k.pick - s.failure ≤ decode u ∧ decode u ≤ value x k.pick + s.failure ∧
    value x k.rival - s.failure ≤ decode v ∧ decode v ≤ value x k.rival + s.failure ∧
    (decode u < decode v ∨ (k.rival < k.pick ∧ decode u ≤ decode v))

instance (n : Nat) (xs : List Row) (path : Path) (s : Limits) (k : Spot) (u v : Nat) :
    Decidable (Breaks n xs path s k u v) := by
  unfold Breaks
  infer_instance

/-- A closed error box with rational tolerance e/d in least-subnormal units. -/
def Near {n : Nat} (d e x : Nat) (f : Fin (n+1) → Int) : Prop :=
  ∀ i, d * value x i.val - e ≤ f i ∧ f i ≤ d * value x i.val + e

def Stable (n : Nat) (xs : List Row) (path : Path) (d e : Nat) : Prop :=
  ∀ r ∈ xs, ∀ f : Fin (n+1) → Int, Near d e (path.scores r) f →
    (ArgMax.first f).val = path.pick r

def Stable64 (n : Nat) (xs : List Row) (path : Path) (e : Nat) : Prop :=
  ∀ r ∈ xs, ∀ g : Fin (n+1) → Nat, (∀ i, finite (g i)) →
    Near 1 e (path.scores r) (fun i => decode (g i)) →
    (ArgMax.first (fun i => decode (g i))).val = path.pick r

/-- A binary64 perturbation with rational tolerance e/d in the same units. -/
def Scaled64 (n : Nat) (xs : List Row) (path : Path) (d e : Nat) : Prop :=
  ∀ r ∈ xs, ∀ g : Fin (n+1) → Nat, (∀ i, finite (g i)) →
    (∀ i, (value (path.scores r) i.val - decode (g i)).natAbs * d ≤ e) →
    (ArgMax.first (fun i => decode (g i))).val = path.pick r

variable {n p q d e u v : Nat} {xs : List Row} {path : Path} {s : Limits} {k : Spot}
  {result : Summary}

theorem scaled64_iff (hd : 0 < d) :
    Scaled64 n xs path d e ↔ Stable64 n xs path (e/d) := by
  have box (x : Nat) (g : Fin (n+1) → Nat) :
      (∀ i, (value x i.val - decode (g i)).natAbs * d ≤ e) ↔
      Near 1 (e/d) x (fun i => decode (g i)) := by
    unfold Near
    refine forall_congr' fun i => ?_
    rw [← Nat.le_div_iff_mul_le hd]
    simp only [Int.natCast_one, Int.one_mul]
    omega
  simp only [Scaled64, Stable64, box]

private theorem AtSpot.unpack {pred : Nat → Prop} (h : AtSpot n xs path k pred) :
    ∃ r ∈ xs, path.pick r = k.pick ∧ k.rival < n ∧ k.rival ≠ k.pick ∧ pred (path.scores r) := by
  unfold AtSpot at h
  split at h
  · contradiction
  · rename_i r he
    exact ⟨r, List.mem_iff_getElem?.mpr ⟨_, he⟩, h⟩

private theorem keep {f : Fin (n+1) → Int} (hp : p < n+1)
    (h : ∀ i, i.val ≠ p → f i ≤ f ⟨p,hp⟩ ∧ (i.val < p → f i < f ⟨p,hp⟩)) :
    (ArgMax.first f).val = p := by
  apply Decidable.byContradiction
  intro hne
  have h₁ := ArgMax.first_spec f ⟨p,hp⟩
  have h₂ := h (ArgMax.first f) hne
  by_cases small : p < (ArgMax.first f).val
  · have := h₁.2 small; omega
  · have := h₂.2 (by omega); omega

private theorem preferred {f : Fin (n+1) → Int} (hp : p < n+1)
    (h : (ArgMax.first f).val = p) (hq : q < n+1) :
    f ⟨q,hq⟩ ≤ f ⟨p,hp⟩ ∧ (q < p → f ⟨q,hq⟩ < f ⟨p,hp⟩) := by
  have hw := ArgMax.first_spec f ⟨q,hq⟩
  rw [show ArgMax.first f = ⟨p,hp⟩ from Fin.ext h] at hw
  exact hw

theorem Covered.stable (h : Covered (n+1) s path xs) (ok : Checked (n+1) 0 xs result)
    (hd : 0 < d) (he : 2 * e + s.earlier.toNat ≤ d * s.gap) : Stable n xs path d e := by
  intro r hr f hf
  have hp := (path.first (ok.valid r hr)).1
  apply keep hp
  intro i hi
  have h₁ := hf ⟨path.pick r, hp⟩
  have h₂ := hf i
  simp only at h₁
  have cmp := (h r hr i.val i.isLt hi).rational hd he
    (u := f ⟨path.pick r, hp⟩) (v := f i) (by omega) (by omega)
  simpa only [decide_eq_true_eq] using cmp

/-- Necessity uses a simultaneous decrease of the winner and increase
of its competitor. At equal scores the smaller class index wins. -/
theorem Tight.necessary (ht : Tight (n+1) xs path s k) (ok : Checked (n+1) 0 xs result)
    (h : Stable n xs path d e) : 2 * e + s.earlier.toNat ≤ d * s.gap := by
  obtain ⟨r, hr, hp, hq, hne, gap, early⟩ := AtSpot.unpack ht
  have valid := (path.first (ok.valid r hr)).1
  rw [hp] at valid
  let f (i : Fin (n+1)) := (d : Int) * value (path.scores r) i.val +
    (if i.val = k.pick then -(e : Int) else (e : Int))
  have near : Near d e (path.scores r) f := by
    intro i
    unfold f
    split <;> omega
  have chosen := h r hr f near
  rw [hp] at chosen
  have cmp := preferred valid chosen hq
  simp only [f, hne, ite_false, ite_true] at cmp
  have dist := congrArg (fun z : Int => d * z) gap
  rw [Int.mul_sub, ← Int.natCast_mul] at dist
  rw [← early]
  by_cases before : k.rival < k.pick
  · rw [decide_eq_true before, Bool.toNat_true]
    have := cmp.2 before
    omega
  · rw [decide_eq_false before, Bool.toNat_false]
    omega

theorem Tight.allowance (ht : Tight (n+1) xs path s k) (ok : Checked (n+1) 0 xs result)
    (hd : 0 < d) : s.earlier.toNat ≤ d * s.gap := by
  obtain ⟨r, hr, hp, hq, _, gap, early⟩ := AtSpot.unpack ht
  have h := ((path.first (ok.valid r hr)).2 k.rival hq).2.2
  rw [hp] at h
  change k.rival < k.pick → value (path.scores r) k.rival < value (path.scores r) k.pick at h
  rw [← early]
  by_cases before : k.rival < k.pick
  · rw [decide_eq_true before, Bool.toNat_true]
    exact Nat.mul_pos hd (by have := h before; omega)
  · rw [decide_eq_false before, Bool.toNat_false]
    omega

theorem Covered.stable64 (h : Covered (n+1) s path xs) (ok : Checked (n+1) 0 xs result)
    (he : e < s.failure) : Stable64 n xs path e := by
  intro r hr g finiteAll near
  have hp := (path.first (ok.valid r hr)).1
  apply keep hp
  intro i hi
  have h₁ := near ⟨path.pick r, hp⟩
  have h₂ := near i
  simp only [Int.natCast_one, Int.one_mul] at h₁ h₂
  have cmp := (h r hr i.val i.isLt hi).binary (finiteAll ⟨path.pick r,hp⟩) (finiteAll i)
    (by omega) (by omega)
  simpa only [decide_eq_true_eq] using cmp

theorem Breaks.necessary (hb : Breaks (n+1) xs path s k u v) (ok : Checked (n+1) 0 xs result)
    (h : Stable64 n xs path e) : e < s.failure := by
  apply Decidable.byContradiction
  intro hlarge
  obtain ⟨r, hr, hp, hq, hne, hu, hv, ha, hb, hc, hd, lost⟩ := AtSpot.unpack hb
  have first := path.first (ok.valid r hr)
  have valid := first.1
  rw [hp] at valid
  let g (i : Fin (n+1)) := if i.val = k.pick then u else
    if i.val = k.rival then v else word (path.scores r) i.val
  have finiteAll : ∀ i, finite (g i) := by
    intro i
    unfold g
    split
    · exact hu
    split
    · exact hv
    · exact (first.2 _ i.isLt).1
  have near : Near 1 e (path.scores r) (fun i => decode (g i)) := by
    intro i
    simp only [Int.natCast_one, Int.one_mul, g]
    split
    · rename_i eq
      rw [eq]
      omega
    split
    · rename_i eq
      rw [eq]
      omega
    · unfold value
      omega
  have chosen := h r hr g finiteAll near
  rw [hp] at chosen
  have cmp := preferred valid chosen hq
  simp only [g, hne, ite_false, ite_true] at cmp
  rcases lost with lt|⟨before, le⟩
  · omega
  · have := cmp.2 before
    omega


/-- An exact minimum gap and sharp tolerances in two perturbation models.
The gap and binary64 failure can be attained at different coordinates. -/
structure Sharp (n : Nat) (xs : List Row) (path : Path) (s : Limits)
    (gapSpot failureSpot : Spot) (u v : Nat) : Prop where
  lower : ∀ r ∈ xs, ∀ i < n+1, i ≠ path.pick r →
    (s.gap : Int) ≤ value (path.scores r) (path.pick r) - value (path.scores r) i
  attained : Tight (n+1) xs path s gapSpot
  rational : ∀ d, 0 < d → ∀ e, Stable n xs path d e ↔
    2 * e + s.earlier.toNat ≤ d * s.gap
  rounded : ∀ d, 0 < d → ∀ e, Stable n xs path d e ↔
    e ≤ (d * s.gap - s.earlier.toNat) / 2
  binary64 : ∀ e, Stable64 n xs path e ↔ e < s.failure
  binaryScaled : ∀ d, 0 < d → ∀ e, Scaled64 n xs path d e ↔ e < d * s.failure
  witness : Breaks (n+1) xs path s failureSpot u v

theorem Covered.sharp {k' : Spot} (h : Covered (n+1) s path xs)
    (ok : Checked (n+1) 0 xs result) (ht : Tight (n+1) xs path s k)
    (hb : Breaks (n+1) xs path s k' u v) : Sharp n xs path s k k' u v := by
  have rat (d) (hd : 0 < d) (e) : Stable n xs path d e ↔ 2 * e + s.earlier.toNat ≤ d * s.gap :=
    ⟨ht.necessary ok, h.stable ok hd⟩
  have bin (e) : Stable64 n xs path e ↔ e < s.failure :=
    ⟨hb.necessary ok, h.stable64 ok⟩
  refine ⟨fun r hr i hi hne => (h r hr i hi hne).gap, ht, rat, ?_, bin, ?_, hb⟩
  · intro d hd e
    rw [rat d hd]
    have := ht.allowance ok hd
    omega
  · intro d hd e
    rw [scaled64_iff hd, bin, Nat.div_lt_iff_lt_mul hd, Nat.mul_comm s.failure]

/-- Retain the original score buffers and labels, and replace just the
predictions by those made on the perturbed rows. The index allows
independent perturbations even at duplicate inputs. -/
def repredict (f g : Nat → Fin (n+1) → Int) (t : Row × Nat) : Row :=
  { t.1 with recode := (ArgMax.first (f t.2)).val, raw := (ArgMax.first (g t.2)).val }

def Preserves (n : Nat) (xs : List Row) (result : Summary) (d e : Nat) : Prop :=
  ∀ f g : Nat → Fin (n+1) → Int,
    (∀ i r, xs[i]? = some r → Near d e r.recodeScores (f i) ∧ Near d e r.rawScores (g i)) →
    (xs.zipIdx.map (repredict f g) = xs ∧
     summarize 0 (xs.zipIdx.map (repredict f g)) = result)

theorem Stable.preserves (a : Stable n xs .recode d e) (b : Stable n xs .raw d e)
    (ok : Checked (n+1) 0 xs result) : Preserves n xs result d e := by
  intro f g perturb
  have fixed : xs.zipIdx.map (repredict f g) = xs := by
    refine (List.map_congr_left (g := Prod.fst) ?_).trans (List.zipIdx_map_fst _ _)
    rintro ⟨r,i⟩ hr
    have hi : xs[i]? = some r := List.mem_zipIdx_iff_getElem?.mp hr
    have mem : r ∈ xs := List.mem_iff_getElem?.mpr ⟨i, hi⟩
    have ha : (ArgMax.first (f i)).val = r.recode := a _ mem _ (perturb _ _ hi).1
    have hb : (ArgMax.first (g i)).val = r.raw := b _ mem _ (perturb _ _ hi).2
    simp only [repredict, ha, hb]
  exact ⟨fixed, by rw [fixed, ok.observed]⟩

/-- All rational error budgets e/d up to and including E/D, in least-subnormal
units. The common denominator may be arbitrarily fine. -/
def PreservesTo (n : Nat) (xs : List Row) (result : Summary) (D E : Nat) : Prop :=
  ∀ d e, 0 < d → D * e ≤ d * E → Preserves n xs result d e

private theorem within {D E : Nat} (hD : 0 < D) (hd : 0 < d) (h : D * e ≤ d * E)
    (upper : 2 * E + s.earlier.toNat ≤ D * s.gap) :
    2 * e + s.earlier.toNat ≤ d * s.gap := by
  have low : D * (2*e) ≤ d * (2*E) := by
    rw [Nat.mul_left_comm D 2, Nat.mul_left_comm d 2]
    exact Nat.mul_le_mul_left _ h
  have high := Nat.mul_le_mul_left d upper
  rw [Nat.mul_add, Nat.mul_left_comm d D] at high
  cases he : s.earlier with
  | false =>
    rw [Bool.toNat_false, Nat.add_zero]
    exact Nat.le_of_mul_le_mul_left (by omega) hD
  | true =>
    rw [Bool.toNat_true]
    rw [he, Bool.toNat_true, Nat.mul_one] at high
    exact Nat.lt_of_mul_lt_mul_left (a := D) (by omega)

theorem Bands.preservesTo {D E : Nat} {sa sb : Limits} (h : Bands (n+1) sa sb xs)
    (ok : Checked (n+1) 0 xs result) (hD : 0 < D)
    (a : 2 * E + sa.earlier.toNat ≤ D * sa.gap)
    (b : 2 * E + sb.earlier.toNat ≤ D * sb.gap) : PreservesTo n xs result D E := by
  intro d e hd he
  exact Stable.preserves (h.recode.stable ok hd (within hD hd he a))
    (h.raw.stable ok hd (within hD hd he b)) ok

end Quantization.Score.Margin
