import Quantization.Pair.OrderDual
import Quantization.Pair.Zero

/-!
# Impossibility of sharing a single table

Given one row and a different row that might be paired with it, one
output column is enough to rule out the proposed edge. Different edges
may fail on different columns and in different matrices. Store for each
candidate a little-endian six-byte record consisting of two signed weights
and a 32-bit column number. The antecedent `Binds` specifies the connection
to the original row-major matrix. It is checked independently of the search.
-/

namespace Quantization.Order.Isolated
open Assignment Pair

def slot (data j : Nat) := data >>> (48*j)
def left (data j : Nat) := Packed.s (slot data j)
def right (data j : Nat) := Packed.s (slot data j / 256)
def column (data j : Nat) := slot data j / 65536 % 4294967296

def reject (m n r data : Nat) : Bool :=
  decide (m ≤ 8192 ∧ r < 2*m) &&
  (List.range (2*m)).all fun j =>
    decide (j ≠ r → column data j < n ∧ ¬ Safe (left data j) (right data j))

def Binds (w : ByteArray) (m n r data : Nat) : Prop :=
  w.size = 2*m*n ∧ ∀ j < 2*m, j ≠ r →
    weight w n r (column data j) = left data j ∧
    weight w n j (column data j) = right data j

variable {w : ByteArray} {m n r data : Nat} {p : Nat → Nat}

theorem blocked (ok : reject m n r data = true) (h : Binds w m n r data)
    {j : Nat} (hj : j < 2*m) (diff : j ≠ r) : ¬SafeAt w n r j := by
  simp only [reject, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true, List.mem_range] at ok

  have ⟨inRange, unsafePair⟩ := ok.2 j hj diff
  have ⟨a, b⟩ := h.2 j hj diff
  intro allowed
  apply unsafePair
  rw [← a, ← b]
  exact allowed _ inRange

theorem impossible (ok : reject m n r data = true) (h : Binds w m n r data)
    (perm : Permutation (2*m) p) : ¬ Clean w m n p := by
  have hr : r < 2*m := by
    simp only [reject, Bool.and_eq_true, decide_eq_true_eq] at ok
    exact ok.1.2
  have existsPos := perm.mem_iff.mpr (List.mem_range.mpr hr)
  obtain ⟨u, hu, e⟩ := List.mem_map.mp existsPos
  have hu' := List.mem_range.mp hu
  let i := u/2
  have hi : i < m := by unfold i; omega
  have ha : 2*i < 2*m := by omega
  have hb : 2*i+1 < 2*m := by omega
  have ne : p (2*i) ≠ p (2*i+1) := by
    have nodup := perm.symm.nodup List.nodup_range
    have eq := nodup.getElem_inj (i := 2*i) (j := 2*i+1)
      (hi := by simpa using ha) (hj := by simpa using hb)
    rw [List.getElem_map, List.getElem_map, List.getElem_range, List.getElem_range] at eq
    exact fun hh => absurd (eq.mp hh) (by omega)
  intro clean
  have pair := clean i hi
  have either : u = 2*i ∨ u = 2*i+1 := by unfold i; omega
  rcases either with he | he
  · rw [he] at e
    rw [e] at pair ne
    exact blocked ok h (perm.lt hb) (Ne.symm ne) pair
  · rw [he] at e
    rw [e] at pair ne
    apply blocked ok h (perm.lt ha) ne
    intro j hj
    simpa only [Safe, Int.add_comm] using pair j hj

theorem no_exact (ok : reject m n r data = true) (h : Binds w m n r data)
    (perm : Permutation (2*m) p) {z : Int} (hz : U8 z) : ¬ Dual.Exact w m n p z := by
  have hk : m ≤ 8192 := by
    simp only [reject, Bool.and_eq_true, decide_eq_true_eq] at ok
    exact ok.1.1
  exact fun he => impossible ok h perm ((Dual.exact_iff perm hk hz).mp he)

def verify (w : ByteArray) (m n r data : Nat) : Bool :=
  reject m n r data && decide (w.size = 2*m*n) &&
  (List.range (2*m)).all fun j =>
    decide (j ≠ r → weight w n r (column data j) = left data j ∧
                     weight w n j (column data j) = right data j)

theorem verify_iff :
    verify w m n r data = true ↔ reject m n r data = true ∧ Binds w m n r data := by
  simp only [verify, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true, List.mem_range,
    Binds, and_assoc]

end Quantization.Order.Isolated
