import Quantization.Linear.Certificate
import Quantization.Linear.PackedSums
import Quantization.Linear.Bytes

/-!
# Binding a prepacked i32 compensation table to constant B

Each little-endian natural encodes an entire buffer. Rows have a multiple
of four bytes, with any trailing padding ignored. The packed i32 table is
laid out as four groups, one for each residue of the column index mod 4.
-/

namespace Quantization.Linear

open Radix

structure Pack where
  entry : Entry
  weights : Nat
  zeros : Nat
  table : Nat

namespace Pack

abbrev shape (p : Pack) := p.entry.shape
def groups (p : Pack) := (p.shape.n + 3) / 4

def matrix (p : Pack) : Matrix p.shape.k p.shape.n :=
  fun i j => BitVec.ofNat 8 (byte p.weights (i.val * (4*p.groups) + j.val))

def bz (p : Pack) (j : Fin p.shape.n) : Int :=
  p.shape.b.decode (BitVec.ofNat 8 (byte p.zeros j.val))

def cached (p : Pack) (j : Fin p.shape.n) : Word :=
  BitVec.ofNat 32 (digit (group p.groups p.table (j.val % 4)) (j.val / 4))

def base (p : Pack) (z : Int) := (z + offset p.shape.b).toNat

def check (p : Pack) (r : Nat) : Bool :=
  let n := p.groups
  let z := splitBytes p.shape.b n p.zeros r
  checkGroup p.shape.b p.shape.k n p.weights p.zeros p.table r &&
  lanesLE n (rep n * p.base p.shape.bz.lo) z &&
  lanesLE n z (rep n * p.base p.shape.bz.hi)

def valid (p : Pack) : Bool :=
  p.entry.valid &&
  decide (p.shape.k * 255 < half ∧ p.weights < stride (p.shape.k * p.groups) ∧
          p.zeros < stride p.groups ∧ p.table < stride (4 * p.groups)) &&
  (List.range 4).all p.check

def total (p : Pack) (j : Fin p.shape.n) : Int :=
  ((List.finRange p.shape.k).map fun i => p.shape.b.decode (p.matrix i j)).sum - p.shape.k * p.bz j

theorem div_lt (p : Pack) (j : Fin p.shape.n) : j.val / 4 < p.groups := by
  unfold groups
  omega

theorem offset_range {c : Code} {x : Int} (h : c.contains x) :
    0 ≤ x + offset c ∧ x + offset c ≤ 255 := by
  cases c <;> simp only [Code.contains, Code.lo, Code.hi, offset] at * <;> omega

theorem indexed_zero (p : Pack) (j : Fin p.shape.n) :
    (selected p.shape.b p.zeros (j.val % 4) (j.val / 4) : Int) = p.bz j + offset p.shape.b := by
  rw [selected, show 4 * (j.val / 4) + j.val % 4 = j.val by omega, rebased_eq]
  rfl

theorem indexed_weight (p : Pack) (i : Fin p.shape.k) (j : Fin p.shape.n) :
    (selected p.shape.b p.weights (j.val % 4) (i.val * p.groups + j.val / 4) : Int) =
      p.shape.b.decode (p.matrix i j) + offset p.shape.b := by
  have h : 4*(i.val * p.groups + j.val / 4) + j.val % 4 = i.val * (4*p.groups) + j.val := by
    rw [Nat.mul_add, Nat.mul_left_comm 4 i.val]
    omega
  rw [selected, h, rebased_eq]
  rfl

theorem bounds {p : Pack} (hs : p.shape.Safe) {j : Fin p.shape.n}
    (h : p.check (j.val % 4) = true) : p.shape.bz.has (p.bz j) := by
  simp only [check, Bool.and_eq_true, splitBytes_eq, rep_mul] at h
  have hb := hs.2.2.2.1
  have lo := offset_range (c := p.shape.b) (x := p.shape.bz.lo) ⟨hb.1, Int.le_trans hb.2.1 hb.2.2⟩
  have hi := offset_range (c := p.shape.b) (x := p.shape.bz.hi) ⟨Int.le_trans hb.1 hb.2.1, hb.2.2⟩
  have lower := lanesLE_sound (fun _ => by unfold base; omega) (fun _ => rebased_le _ _ _)
    h.1.2 (p.div_lt j)
  have upper := lanesLE_sound (fun _ => rebased_le _ _ _) (fun _ => by unfold base; omega)
    h.2 (p.div_lt j)
  have e := p.indexed_zero j
  unfold selected at e
  unfold base at lower upper
  unfold Band.has
  omega

theorem sum_offsets {α : Type} (xs : List α) (f : α → Nat) (g : α → Int) (b : Int)
    (h : ∀ x, (f x : Int) = g x + b) :
    ((xs.map f).sum : Int) = (xs.map g).sum + xs.length * b := by
  induction xs with
  | nil => simp
  | cons a xs ih =>
    rw [List.map_cons, List.sum_cons, Int.natCast_add, h, ih, List.map_cons, List.sum_cons,
        List.length_cons, Int.natCast_add, Int.add_mul, Int.cast_ofNat_Int, Int.one_mul]
    omega

theorem cached_total {p : Pack} (hk : p.shape.k * 255 < half) {j : Fin p.shape.n}
    (h : p.check (j.val % 4) = true) : (p.cached j).toInt = p.total j := by
  simp only [check, Bool.and_eq_true] at h
  have ok := h.1.1
  rw [cached, checkGroup_sound ok hk (p.div_lt j), sumRows, p.indexed_zero, Int.mul_add]
  rw [sum_offsets _ _ _ _ (fun i => p.indexed_weight i j), List.length_finRange, total]
  omega

theorem cached_eq {p : Pack} {j : Fin p.shape.n} (h : (p.cached j).toInt = p.total j) :
    p.cached j = packColumn p.shape.b p.matrix (p.bz j) j := by
  rw [← BitVec.ofInt_toInt (x := p.cached j), h, total, packColumn,
      cast_sum _ (fun i => p.shape.b.decode (p.matrix i j))]
  exact (w32_sub _ _).trans (congrArg (fun x => _ - x) (BitVec.ofInt_mul _ _))

/-- The caller supplies each activation, its zero point, and a bias.
    The checked bytes fix both the weights and the actual B zero points. -/
def Deployed (p : Pack) : Prop :=
  ∀ {m : Nat} (A : Matrix m p.shape.k) (az : Fin m → Int) (bias : Fin p.shape.n → Int),
    (∀ i, p.shape.az.has (az i)) → (∀ j, p.shape.bias.has (bias j)) →
    ∀ tiles : List (List (Fin p.shape.k)), tiles.flatten.Perm (List.finRange p.shape.k) →
    ∀ i j, let q := p.shape.channel az p.bz bias i j
           AllPartials q (p.shape.lanes A p.matrix i j) ∧
           (kernel q (p.shape.tiled A p.matrix tiles i j) (p.cached j)).toInt =
             p.shape.matmul A p.matrix az p.bz bias i j

def Correct (p : Pack) : Prop :=
  p.entry.Correct ∧
  (∀ j, p.shape.bz.has (p.bz j) ∧ (p.cached j).toInt = p.total j) ∧ p.Deployed

theorem sound {p : Pack} (h : p.valid = true) : p.Correct := by
  simp only [valid, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true] at h
  obtain ⟨⟨he, hk, _⟩, hall⟩ := h
  have hv := Entry.sound he
  have ok (j : Fin p.shape.n) : p.check (j.val % 4) = true :=
    hall _ (List.mem_range.mpr (by omega))
  have hb (j : Fin p.shape.n) : p.shape.bz.has (p.bz j) := bounds hv.1 (ok j)
  have ht (j : Fin p.shape.n) : (p.cached j).toInt = p.total j := cached_total hk (ok j)
  refine ⟨hv, fun j => ⟨hb j, ht j⟩, ?_⟩
  intro m A az bias ha hc tiles hp i j
  rw [cached_eq (ht j)]
  exact hv.2.2.1 A p.matrix az p.bz bias ha hb hc tiles hp i j

/-- The four groups are contiguous, with four bytes per cached sum. -/
def tableIndex (p : Pack) (j : Fin p.shape.n) := p.groups * (j.val % 4) + j.val / 4

theorem digit_group {n i : Nat} (table r : Nat) (hi : i < n) :
    digit (group n table r) i = digit table (n*r+i) := by
  rw [group, stride, Nat.shiftLeft_eq, Nat.one_mul, digit, R, take_slice _ (by omega),
      ← Nat.shiftRight_add, digit, Nat.mul_add, Nat.mul_assoc]

def load (data : ByteArray) (i : Nat) : BitVec 8 :=
  if h : i < data.size then data[i].toBitVec else 0

theorem load_byte (data : ByteArray) {i : Nat} (hi : i < data.size) :
    BitVec.ofNat 8 (byte (readLE data 0 data.size) i) = load data i := by
  have h := (readLE_spec data 0 data.size (by omega)).2 i hi
  rw [h, load, dite_eq_left hi]
  apply BitVec.eq_of_toNat_eq
  simp
  rfl

/-- Byte-level interpretation of the certificate, including padded row stride
    and the position of each little-endian i32. The equalities to numerals
    are the explicit interface to the file reader and proof elaborator. -/
theorem Correct.fromBytes {p : Pack} (h : p.Correct) (w z t : ByteArray)
    (sw : w.size = p.shape.k * (4 * p.groups)) (sz : z.size = 4 * p.groups)
    (st : t.size = 16 * p.groups)
    (hw : p.weights = readLE w 0 w.size) (hz : p.zeros = readLE z 0 z.size)
    (ht : p.table = readLE t 0 t.size) (j : Fin p.shape.n) :
    (BitVec.ofNat 32 (readLE t (4 * p.tableIndex j) 4)).toInt =
      ((List.finRange p.shape.k).map fun i =>
        p.shape.b.decode (load w (i.val * (4 * p.groups) + j.val))).sum -
        p.shape.k * p.shape.b.decode (load z j.val) := by
  have hj : j.val < 4 * p.groups := by unfold groups; omega
  have hk : 4 * p.tableIndex j + 4 ≤ t.size := by
    have hu := Nat.mul_le_mul_left p.groups (show j.val % 4 ≤ 3 by omega)
    have := p.div_lt j
    unfold tableIndex
    omega
  have bw (i : Fin p.shape.k) :
      p.matrix i j = load w (i.val * (4 * p.groups) + j.val) := by
    rw [matrix, hw]
    apply load_byte
    rw [sw]
    exact offset_lt i (⟨j.val, hj⟩ : Fin (4 * p.groups))
  have e := (h.2.1 j).2
  unfold tableIndex at hk
  rw [cached, digit_group _ _ (p.div_lt j), ht, readLE_digit t hk, total, bz, hz,
    load_byte z (by omega)] at e
  simpa only [bw, tableIndex] using e

end Pack
end Quantization.Linear
