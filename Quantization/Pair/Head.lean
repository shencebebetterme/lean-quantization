import Quantization.Score
import Quantization.ArgMax

/-!
# Exact inference from the hidden-state boundary

A masked mean followed by positive L2 normalization multiplies all scores
by the same positive factor. The unnormalized sums below use the *stored*
centroids as dyadic numbers. This makes scalar products and comparisons
exact. A separate check compares the floating implementation's winners.
-/

namespace Quantization.Head

/-- A finite binary32 encoding represents this integer times 2⁻¹⁴⁹. -/
def decode32 (u : Nat) : Int :=
  let m := u % 2^31
  let e := m / 2^23
  let f := m % 2^23
  let a := if e = 0 then f else (2^23 + f) <<< (e-1)
  if u < 2^31 then a else -(a : Int)

def finite32 (u : Nat) : Prop := u < 2^32 ∧ (u % 2^31) / 2^23 < 255

instance (u : Nat) : Decidable (finite32 u) := by
  unfold finite32
  infer_instance

def sum (d : Nat) (f : Nat → Int) := ((List.range d).map f).sum

def masked (len : Nat) (mask : Nat → Bool) (x : Nat → Nat → Int) (i : Nat) :=
  sum len fun t => if mask t then x t i else 0

def logits (len width : Nat) (mask : Nat → Bool) (x c : Nat → Nat → Int) (j : Nat) :=
  sum width fun i => masked len mask x i * c j i

/-- Materializing the pooled vector once is important for full-corpus replay. -/
def cache (d : Nat) (f : Nat → Int) : Array Int := ((List.range d).map f).toArray

theorem read_cache {d i : Nat} (f : Nat → Int) (h : i < d) :
    (cache d f).getD i 0 = f i := by
  simp [cache, Array.getD, h]

def evaluate (len width classes : Nat) (mask : Nat → Bool) (x c : Nat → Nat → Int) :=
  let vector := cache width (masked len mask x)
  cache classes fun j => sum width fun i => vector.getD i 0 * c j i

theorem evaluate_eq (len width classes : Nat) (mask : Nat → Bool) (x c : Nat → Nat → Int)
    {j : Nat} (h : j < classes) :
    (evaluate len width classes mask x c).getD j 0 = logits len width mask x c j := by
  unfold evaluate
  dsimp only
  rw [read_cache _ h]
  unfold logits sum
  congr 1
  apply List.map_congr_left
  intro i hi
  rw [read_cache _ (List.mem_range.mp hi)]

def winner (n : Nat) (v : Array Int) :=
  ArgMax.first (n := n) fun i => v.getD i.val 0

theorem winner_spec (len width n : Nat) (mask : Nat → Bool) (x c : Nat → Nat → Int)
    (i : Fin (n+1)) :
    let w := winner n (evaluate len width (n+1) mask x c)
    let f := logits len width mask x c
    f i ≤ f w ∧ (i < w → f i < f w) := by
  let v := evaluate len width (n+1) mask x c
  let w := winner n v
  have h := ArgMax.first_spec (n := n) (fun j => v.getD j.val 0) i
  change v.getD i.val 0 ≤ v.getD w.val 0 ∧ (i < w → v.getD i.val 0 < v.getD w.val 0) at h
  rw [show v.getD i.val 0 = _ from evaluate_eq _ _ _ _ _ _ i.isLt,
      show v.getD w.val 0 = _ from evaluate_eq _ _ _ _ _ _ w.isLt] at h
  exact h

theorem positive_scale {n : Nat} (f : Fin (n+1) → Int) {q : Int} (h : 0 < q) :
    ArgMax.first (fun i => q * f i) = ArgMax.first f := by
  let g := fun i => q * f i
  have h₁ := ArgMax.first_spec f (ArgMax.first g)
  have h₂ := ArgMax.first_spec g (ArgMax.first f)
  rcases Nat.lt_trichotomy (ArgMax.first g).val (ArgMax.first f).val with hlt|he|hgt
  · exact False.elim ((Int.not_lt.mpr h₂.1) (Int.mul_lt_mul_of_pos_left (h₁.2 hlt) h))
  · exact Fin.ext he
  · exact False.elim ((Int.not_lt.mpr (Int.mul_le_mul_of_nonneg_left h₁.1 (Int.le_of_lt h))) (h₂.2 hgt))

/-- Byte offsets, little endian. Invalid lengths are rejected before scoring. -/
@[inline] def byte (a : ByteArray) (i : Nat) := (a[i]?.getD 0).toNat

@[inline] def le32 (a : ByteArray) (i : Nat) :=
  byte a i + 256 * (byte a (i+1) + 256 * (byte a (i+2) + 256 * byte a (i+3)))

def le64 (a : ByteArray) (i : Nat) := le32 a i + 2^32 * le32 a (i+4)

structure Data where
  hidden : ByteArray
  masks : ByteArray
  centers : ByteArray
  claims : ByteArray

structure Shape where
  rows : Nat
  len : Nat
  width : Nat
  last : Nat

def Shape.fits (s : Shape) (d : Data) : Prop :=
  0 < s.rows ∧ 0 < s.len ∧ 0 < s.width ∧ s.last < 256 ∧
  d.hidden.size = s.rows*s.len*s.width*4 ∧ d.masks.size = s.rows*s.len ∧
  d.centers.size = (s.last+1)*s.width*8 ∧ d.claims.size = s.rows

instance (s : Shape) (d : Data) : Decidable (s.fits d) := by unfold Shape.fits; infer_instance

def validMask (s : Shape) (d : Data) (r t : Nat) := byte d.masks (r*s.len+t) == 1

def hiddenWord (s : Shape) (d : Data) (r t i : Nat) :=
  le32 d.hidden (((r*s.len+t)*s.width+i)*4)

def activation (s : Shape) (d : Data) (r t i : Nat) := decode32 (hiddenWord s d r t i)

def centroid (s : Shape) (d : Data) (j i : Nat) :=
  Score.decode (le64 d.centers ((j*s.width+i)*8))

def exact (s : Shape) (d : Data) (r : Nat) :=
  logits s.len s.width (validMask s d r) (activation s d r) (centroid s d)

def packed (s : Shape) (d : Data) :=
  cache ((s.last+1)*s.width) fun m => Score.decode (le64 d.centers (m*8))

def unpack (s : Shape) (p : Array Int) (j i : Nat) := p.getD (j*s.width+i) 0

theorem matrix_lt {cols n j i : Nat} (hj : j < n) (hi : i < cols) : j*cols+i < n*cols := by
  have h := Nat.mul_le_mul_right cols hj
  rw [Nat.succ_mul] at h
  omega

theorem unpack_eq (s : Shape) (d : Data) {j i : Nat} (hj : j < s.last+1) (hi : i < s.width) :
    unpack s (packed s d) j i = centroid s d j i := read_cache _ (matrix_lt hj hi)

def scores (s : Shape) (d : Data) (p : Array Int) (r : Nat) :=
  evaluate s.len s.width (s.last+1) (validMask s d r) (activation s d r) (unpack s p)

theorem scores_eq (s : Shape) (d : Data) (r : Nat) {j : Nat} (hj : j < s.last+1) :
    (scores s d (packed s d) r).getD j 0 = exact s d r j := by
  rw [scores, evaluate_eq _ _ _ _ _ _ hj]
  unfold exact logits sum
  congr 1
  apply List.map_congr_left
  intro i hi
  rw [unpack_eq _ _ hj (List.mem_range.mp hi)]

def checkRow (s : Shape) (d : Data) (p : Array Int) (r : Nat) : Bool :=
  let v := scores s d p r
  ((List.range (s.last+1)).any fun j => v.getD j 0 != 0) &&
    ((winner s.last v).val == byte d.claims r)

def check (s : Shape) (d : Data) : Bool :=
  decide (s.fits d) &&
  ((List.range (s.rows*s.len)).all fun m => byte d.masks m ≤ 1) &&
  ((List.range ((s.last+1)*s.width)).all fun m => decide (Score.finite (le64 d.centers (m*8)))) &&
  ((List.range s.rows).all fun r => (List.range s.len).all fun t =>
    (List.range s.width).all fun i => decide (finite32 (hiddenWord s d r t i))) &&
  ((List.range s.rows).all (checkRow s d (packed s d)))

structure Verdict (s : Shape) (d : Data) (r : Nat) : Prop where
  inRange : byte d.claims r < s.last+1
  nonzero : ∃ j < s.last+1, exact s d r j ≠ 0
  maximal : ∀ i < s.last+1, exact s d r i ≤ exact s d r (byte d.claims r)
  first : ∀ i < byte d.claims r, exact s d r i < exact s d r (byte d.claims r)

theorem row_sound {s : Shape} {d : Data} {r : Nat}
    (h : checkRow s d (packed s d) r = true) : Verdict s d r := by
  let v := scores s d (packed s d) r
  have he (i : Fin (s.last+1)) : v.getD i 0 = exact s d r i := scores_eq s d r i.isLt
  simp only [checkRow, Bool.and_eq_true, List.any_eq_true, List.mem_range,
    bne_iff_ne, beq_iff_eq] at h
  obtain ⟨⟨j, hj, hn⟩, hw⟩ := h
  let w := winner s.last v
  have hs (i : Fin (s.last+1)) := ArgMax.first_spec (n := s.last) (fun k => v.getD k 0) i
  change w.val = byte d.claims r at hw
  have hspec (i : Fin (s.last+1)) :
      exact s d r i ≤ exact s d r w ∧ (i < w → exact s d r i < exact s d r w) := by
    rw [← he, ← he]
    exact hs i
  have lt := w.isLt
  rw [hw] at lt
  refine ⟨lt, ⟨j, hj, ?_⟩, ?_, ?_⟩
  · rwa [← scores_eq s d r hj]
  · intro i hi
    rw [← hw]
    exact (hspec ⟨i, hi⟩).1
  · intro i hi
    rw [← hw] at *
    exact (hspec ⟨i, by omega⟩).2 hi

/-- Acceptance includes every physical word, even masked padding positions. -/
theorem check_sound {s : Shape} {d : Data} (h : check s d = true) :
    s.fits d ∧
    (∀ r < s.rows, ∀ t < s.len, byte d.masks (r*s.len+t) ≤ 1) ∧
    (∀ j < s.last+1, ∀ i < s.width, Score.finite (le64 d.centers ((j*s.width+i)*8))) ∧
    (∀ r < s.rows, ∀ t < s.len, ∀ i < s.width, finite32 (hiddenWord s d r t i)) ∧
    (∀ r < s.rows, Verdict s d r) := by
  simp only [check, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true, List.mem_range] at h
  obtain ⟨⟨⟨⟨fit, hm⟩, hc⟩, hx⟩, hr⟩ := h
  exact ⟨fit, fun _ h₁ _ h₂ => hm _ (matrix_lt h₁ h₂),
      fun _ h₁ _ h₂ => hc _ (matrix_lt h₁ h₂), hx, fun r h => row_sound (hr r h)⟩

theorem offsets {s : Shape} {d : Data} (h : s.fits d)
    {r t i j : Nat} (hr : r < s.rows) (ht : t < s.len) (hi : i < s.width) (hj : j < s.last+1) :
    r < d.claims.size ∧ r*s.len+t < d.masks.size ∧
    ((r*s.len+t)*s.width+i)*4 + 3 < d.hidden.size ∧ (j*s.width+i)*8 + 7 < d.centers.size := by
  obtain ⟨_, _, _, _, hh, hm, hc, hp⟩ := h
  have h₁ := matrix_lt hr ht
  have h₂ := matrix_lt h₁ hi
  have h₃ := matrix_lt hj hi
  omega

end Quantization.Head
