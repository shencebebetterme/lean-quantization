import Quantization.Pair.Repair
import Quantization.AssignmentMatching

/-!
# From accepted row matching to a signed matrix multiplication

Quantifiers range over all activation rows, output columns and interleavings
of widened products. The reference reads the original row-major bytes.
-/

namespace Quantization.Pair
open Linear Assignment Assignment.Matching

def lanesAt (a w : ByteArray) (n j i : Nat) : Lane :=
  ((a[i]?.getD 0).toNat, weight w n i j)

def paired (a w : ByteArray) (n j : Nat) (p : Pairs) : List Block :=
  p.map fun e =>
    let l := lanesAt a w n j e.1
    let r := lanesAt a w n j e.2
    ⟨l.1, r.1, l.2, r.2⟩

theorem lane_valid (a w : ByteArray) (n j i : Nat) :
    U8 (lanesAt a w n j i).1 ∧ S8 (lanesAt a w n j i).2 := by
  unfold U8 S8 lanesAt weight
  have raw (x : UInt8) : 0 ≤ (x.toNat : Int) ∧ (x.toNat : Int) ≤ 255 := by
    have := x.toNat_lt
    omega
  have signed (x : Int8) : -128 ≤ x.toInt ∧ x.toInt ≤ 127 := by
    have := x.toInt_lt
    have := x.le_toInt
    omega
  exact ⟨raw _, signed _⟩

theorem paired_valid (a w : ByteArray) (n j : Nat) (p : Pairs) : Valid (paired a w n j p) := by
  intro t ht
  obtain ⟨e, _, rfl⟩ := List.mem_map.mp ht
  obtain ⟨ha, hb⟩ := lane_valid a w n j e.1
  obtain ⟨hx, hy⟩ := lane_valid a w n j e.2
  exact ⟨ha, hx, hb, hy⟩

theorem paired_flat (a w : ByteArray) (n j : Nat) (p : Pairs) :
    (paired a w n j p).flatMap Block.lanes = (endpoints p).map (lanesAt a w n j) := by
  induction p with
  | nil => rfl
  | cons e p ih =>
    simp only [paired, List.map_cons, List.flatMap_cons, Block.lanes, endpoints,
      List.cons_append, List.nil_append] at ih ⊢
    rw [ih]

theorem endpoints_length (p : Pairs) : (endpoints p).length = 2*p.length := by
  induction p with
  | nil => rfl
  | cons e p ih =>
    simp only [endpoints, List.flatMap_cons, List.length_append, List.length_cons,
      List.length_nil] at ih ⊢
    omega

/-- Concrete connection of contiguous K×N weight bytes to the math lane,
    excluding all out-of-range defaults for an accepted matrix. -/
theorem lane_bytes {k n j i : Nat} {w a : ByteArray} {s : Matching.Certificate}
    (h : Matching.accept w k n s = true) (ha : a.size = k) (hj : j < n) (hi : i < k) :
    ∃ (iok : i < a.size) (ok : i*n+j < w.size),
      lanesAt a w n j i = ((↑(a[i]'iok).toNat : Int), (w[i*n+j]'ok).toInt8.toInt) := by
  have hs := (Matching.accept_iff.mp h).1.2.2.2.1
  have hlen := Nat.mul_le_mul_right n hi
  rw [Nat.succ_mul] at hlen
  have iok : i < a.size := by omega
  have wok : i*n+j < w.size := by omega
  refine ⟨iok, wok, ?_⟩
  have len := (Matching.accept_optimal h).1.length_eq
  rw [List.length_range, endpoints_length] at len
  have hw := weight_eq (m := s.pairs.length) (hs.trans (congrArg (· * n) len.symm))
    (r := i) (by omega) hj
  simp [lanesAt, iok, hw]

theorem accepted_exact {k n j : Nat} {w : ByteArray} {s : Matching.Certificate}
    (h : Matching.accept w k n s = true) (hk : k ≤ 16384)
    (a : ByteArray) (ha : a.size = k) (hj : j < n)
    {z : Int} (hz : U8 z) {r : Pass} (hr : r.legal)
    {ys : List Int} (hp : ys.Perm (pieces r (paired a w n j s.pairs))) :
    (execute z (paired a w n j s.pairs) ys).toInt =
      reference (params z 0) ((List.range a.size).map (lanesAt a w n j)) ∧
    ∀ i < k, ∃ (iok : i < a.size) (ok : i*n+j < w.size),
      lanesAt a w n j i = ((↑(a[i]'iok).toNat : Int), (w[i*n+j]'ok).toInt8.toInt) := by
  refine ⟨?_, fun _ hi => lane_bytes h ha hj hi⟩
  have perfect := (Matching.accept_optimal h).1
  refine execute_exact (paired_valid a w n j s.pairs) ?_ hz hr hp ?_
  · have len := perfect.length_eq
    rw [List.length_range, endpoints_length] at len
    rw [paired, List.length_map]
    omega
  · rw [paired_flat, ha]
    exact perfect.map _

end Quantization.Pair
