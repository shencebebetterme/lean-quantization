import Quantization.DivMulFloat
import Quantization.Rounding

/-!
The integer table in repair.py, for all 128 normalized BF16 significands m.
Work in units of 2⁻¹⁴⁹. The normalized projection peak is m, the scale
is RN32(m/127), and the input magnitude is m/2. Each FP step below has a
strictly closest result among all finite binary32 encodings.
-/
namespace Quantization.HalfPeak
open DivMul.Float Head
set_option maxHeartbeats 4000000
set_option maxRecDepth 4096
set_option exponentiation.threshold 400

def table : Nat := 0x38000000f8000003f8000

def code (f : Nat) : Int := 64 - (((table >>> f) % 2 : Nat) : Int)

def scale (f : Nat) : Nat :=
  let m := 128 + f
  let k := if m < 254 then 23 else 22
  (149-k)*2^23 + (nearestEven (m * 2^k : Nat) 127).toNat

def quotient (f : Nat) : Nat :=
  -- 63.5 lies in the binade [32, 64).
  131*2^23 + (nearestEven (((128+f : Nat) : Int) * 2^166) (decode32 (scale f))).toNat

def close (n d : Int) (u : Nat) : Prop :=
  (0 < u ∧ u+1 < 2^31) ∧ finite32 u ∧ 0 < d ∧
  d * decode32 (u-1) + d * decode32 u < 2*n ∧
  2*n < d * decode32 u + d * decode32 (u+1)

instance (n d : Int) (u : Nat) : Decidable (close n d u) := by unfold close; infer_instance

private theorem sound {n d : Int} {u : Nat} (h : close n d u) : Nearest n d u :=
  neighbors h.1 h.2.1 h.2.2.1 h.2.2.2.1 h.2.2.2.2

def test (f : Nat) : Prop :=
  close ((128+(f : Int))*2^149) 127 (scale f) ∧
  close ((128+(f : Int))*2^297) (decode32 (scale f)) (quotient f) ∧
  nearestEven (decode32 (quotient f)) (2^149) = code f ∧
  nearestEven (-decode32 (quotient f)) (2^149) = -code f

instance (f : Nat) : Decidable (test f) := by unfold test; infer_instance

private theorem checked : (List.range 128).all (fun f => decide (test f)) = true := by
  decide +kernel

theorem half_peak (f : Nat) (hf : f < 128) :
    Nearest ((128+(f : Int))*2^149) 127 (scale f) ∧
    Nearest ((128+(f : Int))*2^297) (decode32 (scale f)) (quotient f) ∧
    nearestEven (decode32 (quotient f)) (2^149) = code f ∧
    nearestEven (-decode32 (quotient f)) (2^149) = -code f := by
  have h : test f := of_decide_eq_true (List.all_eq_true.mp checked f (List.mem_range.mpr hf))
  exact ⟨sound h.1, sound h.2.1, h.2.2⟩

end Quantization.HalfPeak
