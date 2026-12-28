import Quantization.Choice

/-!
# The three correction predicates on every captured activation

Each matrix combines the token rows in the 32-prompt ARC prefix. Check
every word, locate every missed residual, and check the unrestricted
and offered winners of the 43-token prompt at rows 1270 through 1312.
-/

namespace Quantization.Mlas.GuardTrace

structure Capture where
  a : ByteArray
  points : ByteArray
  raw : ByteArray
  row : ByteArray
  pair : ByteArray
  exactDot : ByteArray
  scores : ByteArray

def int32 (b : ByteArray) (r j : Nat) : Int :=
  let u := Head.le32 b ((r*896+j)*4)
  if u < 2^31 then u else (u : Int)-2^32

def misses : List Nat := [190, 811, 925, 975, 1018, 1214, 1285, 1470, 1717]

variable (d : Capture)

def code (r k : Nat) : Int := Head.byte d.a (r*4864+k)
def point (r : Nat) : Int := Head.byte d.points r
def x (r : Nat) := code d r 2246
def y (r : Nat) := code d r 2247

def centered (r : Nat) := (List.range 4864).all fun k => code d r k == point d r

def both (r : Nat) := x d r == point d r && y d r == point d r

def delta (r : Nat) := min 0 (32768-(7*x d r+127*y d r))

def eligible (r : Nat) := if both d r then min 0 (32768-134*point d r) else 0

def Shape : Prop :=
  d.a.size = 2002*4864 ∧ d.points.size = 2002 ∧ d.raw.size = 2002*896*4 ∧
  d.row.size = d.raw.size ∧ d.pair.size = d.raw.size ∧ d.exactDot.size = d.raw.size ∧
  d.scores.size = 2*151936*4

instance : Decidable (Shape d) := by unfold Shape; infer_instance

def Cell (r j : Nat) (zero : Bool) : Prop :=
  let u := int32 d.raw r j
  int32 d.row r j = (if zero then 0 else u) ∧
  int32 d.pair r j = u + (if j = 62 then eligible d r else 0) ∧
  int32 d.exactDot r j = u + (if j = 62 then delta d r else 0) ∧
  (zero = true → int32 d.exactDot r j = 0)

instance (r j : Nat) (z : Bool) : Decidable (Cell d r j z) := by unfold Cell; infer_instance

def matrix : Bool :=
  (List.range 2002).all fun r =>
    let z := centered d r
    (List.range 896).all fun j => decide (Cell d r j z)

def support (b : ByteArray) :=
  (List.range 2002).filter fun r => int32 b r 62 != int32 d.raw r 62

def exceptions :=
  (List.range 2002).filter fun r => int32 d.pair r 62 != int32 d.exactDot r 62

def Stats : Prop :=
  (support d d.row).length = 347 ∧ (support d d.pair).length = 1961 ∧
  (support d d.exactDot).length = 1970 ∧ exceptions d = misses ∧
  (List.range 2002).countP (centered d) = 347 ∧
  (List.range 2002).countP (both d) = 1961 ∧
  point d 1285 = 252 ∧ x d 1285 = 252 ∧ y d 1285 = 251 ∧
  int32 d.pair 1285 62 = 1125 ∧ int32 d.exactDot 1285 62 = 252

instance : Decidable (Stats d) := by unfold Stats; infer_instance

def check := decide (Shape d) && matrix d && decide (Stats d)

variable {d}

theorem sound (h : check d = true) :
    Shape d ∧ Stats d ∧ ∀ r < 2002, ∀ j < 896, Cell d r j (centered d r) := by
  simp only [check, matrix, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true, List.mem_range] at h
  exact ⟨h.1.1, h.2, h.1.2⟩

theorem offsets (h : check d = true) {r k j i t : Nat} (hr : r < 2002)
    (hk : k < 4864) (hj : j < 896) (hi : i < 151936) (ht : t < 2) :
    r*4864+k < d.a.size ∧ r < d.points.size ∧ (r*896+j)*4+3 < d.raw.size ∧
    (r*896+j)*4+3 < d.row.size ∧ (r*896+j)*4+3 < d.pair.size ∧
    (r*896+j)*4+3 < d.exactDot.size ∧ (t*151936+i)*4+3 < d.scores.size := by
  obtain ⟨_,_,_,_,_,_,_⟩ := (sound h).1
  omega

theorem centered_iff {r : Nat} :
    centered d r = true ↔ ∀ k < 4864, code d r k = point d r := by
  simp [centered]

theorem support_iff (h : check d = true) {r j : Nat} (hr : r < 2002) (hj : j < 896) :
    (int32 d.row r j ≠ int32 d.raw r j ↔ j = 62 ∧ r ∈ support d d.row) ∧
    (int32 d.pair r j ≠ int32 d.raw r j ↔ j = 62 ∧ r ∈ support d d.pair) ∧
    (int32 d.exactDot r j ≠ int32 d.raw r j ↔ j = 62 ∧ r ∈ support d d.exactDot) ∧
    (int32 d.pair r j ≠ int32 d.exactDot r j ↔ j = 62 ∧ r ∈ misses) := by
  obtain ⟨_,_,_,ex,_⟩ := (sound h).2.1
  rw [← ex]
  by_cases col : j = 62
  · subst j
    simp [support, exceptions, hr]
  · obtain ⟨a,b,c,e⟩ := (sound h).2.2 r hr j hj
    cases z : centered d r <;> simp [col,z] at a b c e ⊢ <;> omega

def starts := [0, 66, 147, 220, 311, 421, 534, 644, 719, 818, 868, 930, 986, 1058,
               1120, 1159, 1203, 1270, 1313, 1363, 1394, 1453, 1498, 1555, 1604, 1630,
               1704, 1765, 1853, 1907, 1939, 1969, 2002]

def offset (i : Nat) := starts[i]?.getD 0

def residue : Nat → Option Nat
  | 2 => some 190 | 8 => some 811 | 10 => some 925 | 11 => some 975
  | 12 => some 1018 | 16 => some 1214 | 17 => some 1285 | 21 => some 1470
  | 26 => some 1717 | _ => none

def window (i : Nat) :=
  misses.filter fun r => decide (offset i ≤ r ∧ r < offset (i+1))

theorem windows : ∀ i < 32, window i = (residue i).toList := by
  have all : (List.range 32).all (fun i => decide (window i = (residue i).toList)) = true :=
    by decide +kernel
  simpa [List.all_eq_true] using all

/-- For every prompt, at most one cell changes between the pair and
    exact guards. The nine locations are given by the explicit table. -/
theorem location (h : check d = true) {i r j : Nat} (hi : i < 32)
    (hr : r < 2002) (hj : j < 896) (lo : offset i ≤ r) (lt : r < offset (i+1)) :
    int32 d.pair r j ≠ int32 d.exactDot r j ↔ j = 62 ∧ residue i = some r := by
  have eq : r ∈ misses ↔ r ∈ window i := by simp [window, lo, lt]
  rw [(support_iff h hr hj).2.2.2, eq, windows i hi]
  cases residue i <;> simp [eq_comm]

theorem single (h : check d = true) {r j : Nat}
    (lo : 1270 ≤ r) (hi : r < 1313) (hj : j < 896) :
    int32 d.pair r j - int32 d.exactDot r j = (if r = 1285 ∧ j = 62 then 873 else 0) := by
  have ne := (support_iff h (by omega : r < 2002) hj).2.2.2
  obtain ⟨_,_,_,_,_,_,_,_,_,a,b⟩ := (sound h).2.1
  by_cases event : r = 1285 ∧ j = 62
  · obtain ⟨rfl, rfl⟩ := event
    simp [a,b]
  · simp [misses] at ne
    rw [ite_eq_right event]
    omega

/-- ARC-Easy sample 1 (overall 17), centered-pair to exact correction. -/
def record : Nat :=
  0xff7fffff4190af7441848db041ae8680416ecb50ff7fffff4194405f418d18284193af6a419c118a01000103

def token (j : Nat) := [362,425,356,422][j]?.getD 0
def top (t : Nat) := if t = 0 then 362 else 425
def options (t : Nat) := if t = 0 then Choice.left record else Choice.right record
def answer (t : Nat) := if t = 0 then 0 else 1

def word (c : Capture) (t i : Nat) := Head.le32 c.scores ((t*151936+i)*4)
def score (c : Capture) (t i : Nat) := Head.decode32 (word c t i)

def verify (c : Capture) := check c && (List.range 2).all fun t =>
  ((List.range 4).all fun j => decide (word c t (token j) = Choice.code (options t) j)) &&
  (List.range 151936).all fun i =>
    decide (Head.finite32 (word c t i) ∧ (i ≠ top t → score c t i + 2^148 < score c t (top t)))

theorem verified (h : verify d = true) :
    check d = true ∧ ∀ t < 2,
      (∀ j < 4, word d t (token j) = Choice.code (options t) j) ∧
      (∀ i < 151936, Head.finite32 (word d t i) ∧
        (i ≠ top t → score d t i + 2^148 < score d t (top t))) := by
  simpa only [verify, Bool.and_eq_true, List.all_eq_true, List.mem_range, decide_eq_true_eq] using h

theorem record_valid : Choice.Valid (2^147) record ∧ Choice.label record = 1 ∧
    Choice.base record = 0 ∧ Choice.test record = 1 :=
  ⟨Choice.check_iff.mp (by decide +kernel), by decide +kernel⟩

theorem robust (h : verify d = true) {t : Nat} (ht : t < 2)
    {f : Fin 151936 → Int} {g : Fin 4 → Int}
    (hf : ∀ j, (f j - score d t j.val).natAbs ≤ 2^147)
    (hg : ∀ j, (g j - score d t (token j.val)).natAbs ≤ 2^147) :
    (ArgMax.first f).val = top t ∧ (ArgMax.first g).val = answer t := by
  obtain ⟨letters, gap⟩ := (verified h).2 t ht
  constructor
  · have hw : top t < 151936 := by unfold top; split <;> decide
    apply Classical.byContradiction
    intro ne
    have strict := (gap _ (ArgMax.first f).isLt).2 ne
    have best := (ArgMax.first_spec f ⟨top t,hw⟩).1
    have a := hf ⟨top t,hw⟩
    have b := hf (ArgMax.first f)
    dsimp only at a
    omega
  · have margin : Choice.margin 3 (options t) (answer t) (2^147) = true := by
      have : t = 0 ∨ t = 1 := by omega
      rcases this with rfl|rfl <;> decide +kernel
    refine Choice.margin_iff.mp margin g (fun i => ?_)
    have a := hg i
    unfold score at a
    rw [letters i.val i.isLt] at a
    change (g i - Choice.value (options t) i.val).natAbs ≤ 2^147 at a
    omega

end Quantization.Mlas.GuardTrace

open Quantization.Mlas.GuardTrace in
def main (args : List String) : IO UInt32 := do
  let [path] := args | return 2
  let load := fun name => IO.FS.readBinFile (System.FilePath.mk path / name)
  let d : Capture := ⟨← load "activation.u8", ← load "points.u8", ← load "raw.i32",
                       ← load "row.i32", ← load "pair.i32", ← load "exact.i32", ← load "scores.f32"⟩
  if !verify d then return 1
  IO.println (reprStr (record :: starts))
  return 0
