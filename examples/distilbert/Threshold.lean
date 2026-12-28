import Quantization.Greedy
import Quantization.Rounding

/-!
# An observed binary32 boundary between two SST-2 sentences

Units are 2^(-149). For any finite candidate, compare the absolute
residual after clearing a positive denominator. The two operands are
positive and the nearest value in each floating operation is unique.
Both rounded division and multiplication by a rounded reciprocal give
the observed integer codes. The exact rational quotients do not.

The classifier logits come from a separate trace. No part of this
statement assumes the rest of the floating graph runs exactly.
-/

namespace SST2.Threshold
open Quantization Quantization.Greedy.Rows

def units (x : UInt32) := Head.decode32 x.toNat
def one : Int := 2^149

/-- q is the unique closest finite binary32 value to (n/d) * 2^(-149). -/
def Closest (n d : Int) (q : UInt32) : Prop :=
  0 < d ∧ Head.finite32 q.toNat ∧
  ∀ v : UInt32, Head.finite32 v.toNat → units v ≠ units q →
    (units q * d - n).natAbs < (units v * d - n).natAbs

theorem closest {n d : Int} {q : UInt32} (lo hi : UInt32)
    (hd : 0 < d) (hq : Head.finite32 q.toNat)
    (hlo : (rank lo).toNat + 1 = (rank q).toNat)
    (hhi : (rank q).toNat + 1 = (rank hi).toNat)
    (low : (units lo + units q) * d < 2*n)
    (high : 2*n < (units q + units hi) * d) : Closest n d q := by
  refine ⟨hd, hq, ?_⟩
  intro v _ hv
  rw [Int.add_mul] at low high
  rcases Int.lt_or_gt_of_ne hv with h|h
  · have hr := UInt32.lt_iff_toNat_lt.mp ((rank_lt v q).mpr h)
    have he : units v ≤ units lo :=
      (rank_le v lo).mp (UInt32.le_iff_toNat_le.mpr (by omega))
    have := Int.mul_le_mul_of_nonneg_right he (Int.le_of_lt hd)
    have := Int.mul_lt_mul_of_pos_right h hd
    omega
  · have hr := UInt32.lt_iff_toNat_lt.mp ((rank_lt q v).mpr h)
    have he : units hi ≤ units v :=
      (rank_le hi v).mp (UInt32.le_iff_toNat_le.mpr (by omega))
    have := Int.mul_le_mul_of_nonneg_right he (Int.le_of_lt hd)
    have := Int.mul_lt_mul_of_pos_right h hd
    omega

def native : UInt32 := 0x3f4cd8a4
def guest : UInt32 := 0x3f4cd8a5
def scale : UInt32 := 0x3d187199
def inverse : UInt32 := 0x41d6f391
def below : UInt32 := 0x41abffff
def tie : UInt32 := 0x41ac0000

def u8 (n d : Int) := clip 0 255 (nearestEven n d + 96)

def Path (x q : UInt32) (code : Int) : Prop :=
  Head.finite32 x.toNat ∧
  Closest (units x * one) (units scale) q ∧
  Closest (units x * units inverse) one q ∧
  2 * units x < 43 * units scale ∧
  u8 (units x) (units scale) = 117 ∧ u8 (units q) one = code

abbrev Row := UInt32 × UInt32

def decision (r : Row) :=
  (ArgMax.first (n := 1) (fun i => if i.val = 0 then units r.1 else units r.2)).val

def finite (r : Row) := Head.finite32 r.1.toNat ∧ Head.finite32 r.2.toNat

instance (r : Row) : Decidable (finite r) := by unfold finite; infer_instance

/-- Index the eight paired rows by validation ID. -/
def changes (xs ys : List Row) :=
  (((xs.zip ys).zipIdx 248).filter fun e => decision e.1.1 != decision e.1.2).map Prod.snd

def Results (a b c d : List Row) : Prop :=
  a.length = 8 ∧ b.length = 8 ∧ c.length = 8 ∧ d.length = 8 ∧
  (∀ r ∈ a ++ b ++ c ++ d, finite r) ∧
  changes a c = [249] ∧ changes b d = [249] ∧ c = b ∧ d ≠ a ∧
  (a.map decision)[1]? = some 1 ∧ (b.map decision)[1]? = some 0

instance (a b c d : List Row) : Decidable (Results a b c d) := by
  unfold Results
  infer_instance

def Threshold (x y s : UInt32) (z a b : Int) : Prop :=
  s = scale ∧ z = 96 ∧ Head.finite32 s.toNat ∧ x.toNat + 1 = y.toNat ∧
  Closest (one * one) (units s) inverse ∧
  Path x below a ∧ Path y tie b ∧ 2 * units tie = 43 * one

theorem arithmetic : Threshold native guest scale 96 117 118 := by
  refine ⟨rfl, rfl, by decide +kernel, by decide +kernel, ?_, ?_, ?_, by decide +kernel⟩
  · apply closest 0x41d6f390 0x41d6f392 <;> decide +kernel
  · refine ⟨by decide +kernel, ?_, ?_, by decide +kernel, by decide +kernel, by decide +kernel⟩
    all_goals apply closest 0x41abfffe 0x41ac0000 <;> decide +kernel
  · refine ⟨by decide +kernel, ?_, ?_, by decide +kernel, by decide +kernel, by decide +kernel⟩
    all_goals apply closest 0x41abffff 0x41ac0001 <;> decide +kernel

#print axioms arithmetic
end SST2.Threshold
