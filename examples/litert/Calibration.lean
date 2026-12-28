import Proof

/-!
# Binding all convolution channels to the residual-network theorem

The replay appends literal data and closed proofs from channels.csv.gz.
A 100-bit word records the binary32 weight scale, the int32 bias in
offset binary, the Q31 multiplier and the additional right shift.
All formulas refer to the decoded words. The learned int8 filter values
can be arbitrary. The checker consumes the exact declared channel count.
-/

namespace MobileNet.Calibration

open Quantization Quantization.Lite Quantization.Lite.Graph

structure Table where
  inputBits : Nat
  outputBits : Nat
  data : Nat

abbrev Catalog := Nat → Table

def weightBits (n : Nat) := n % 2 ^ 32

def decodeBias (n : Nat) : Int := Int.ofNat (n / 2 ^ 32 % 2 ^ 32) - 2147483648

def decodeScale (n : Nat) : Scale :=
  ⟨Int.ofNat (n / 2 ^ 64 % 2 ^ 31), n / 2 ^ 95⟩

def normal (n : Nat) : Prop := 2 ^ 23 ≤ n ∧ n < 255 * 2 ^ 23

instance (n : Nat) : Decidable (normal n) := by unfold normal; infer_instance

/-- Sufficient margin in units of the normalized Q31 multiplier. -/
def Stable (n d m : Int) : Prop :=
  0 < d ∧ 1073741824 < m ∧ m < 2147483648 ∧
  -16383 * d < 32768 * (n - m * d) ∧ 32768 * (n - m * d) < 16383 * d

instance (n d m : Int) : Decidable (Stable n d m) := by unfold Stable; infer_instance

/-- Even perturbing the scaled ratio by 1/32768 preserves the normalization
    interval and the selected multiplier. An error of zero checks the exact
    rational. A floating-point implementation must justify its own error. -/
theorem Stable.exact {n d m : Int} (h : Stable n d m) {err : Int}
    (he : -d ≤ 32768 * err ∧ 32768 * err ≤ d) :
    1073741824 * d < n + err ∧ n + err < 2147483648 * d ∧ nearestUp (n + err) d = m := by
  obtain ⟨hd, hlo, hhi, hl, hu⟩ := h
  have ha := Int.mul_le_mul_of_nonneg_right (show 1073741825 ≤ m by omega) (Int.le_of_lt hd)
  have hb := Int.mul_le_mul_of_nonneg_right (show m ≤ 2147483647 by omega) (Int.le_of_lt hd)
  refine ⟨by omega, by omega, Int.le_antisymm ?_ ?_⟩
  · rw [nearestUp, Int.ediv_le_iff_le_mul hd]
    omega
  · rw [nearestUp, Int.le_ediv_iff_mul_le hd]
    omega

/-- In the binade [2^30, 2^31) the binary64 spacing is 2^-22.
    Round the normalized rational to that grid with ties to even and
    then prepare the positive Q31 integer with ties up. This models
    the rounding points and does not depend on a host floating type. -/
theorem Stable.binary64_grid {n d m : Int} (h : Stable n d m) :
    let bits := nearestEven (n * 4194304) d
    4503599627370496 ≤ bits ∧ bits < 9007199254740992 ∧ nearestUp bits 4194304 = m := by
  obtain ⟨hd, hm, hm', hl, hu⟩ := h
  have spec := nearestEven_spec (n * 4194304) hd
  let bits := nearestEven (n * 4194304) d
  have gap : -2097152 < bits - m * 4194304 ∧ bits - m * 4194304 < 2097152 := by
    rw [← Int.mul_lt_mul_right hd, ← Int.mul_lt_mul_right (b := bits - _) hd,
        Int.sub_mul, Int.mul_right_comm m 4194304]
    unfold bits
    omega
  change 4503599627370496 ≤ bits ∧ bits < 9007199254740992 ∧ nearestUp bits 4194304 = m
  unfold nearestUp
  omega

/-- Binary32 values in units of 2^-149. -/
def numerator (t : Table) (n : Nat) : Int :=
  units t.inputBits * units (weightBits n) * 2 ^ (31 + (decodeScale n).r)

def denominator (t : Table) : Int := units t.outputBits * 2 ^ 149

def Good (f : Filter) (t : Table) (n : Nat) : Prop :=
  f.conv.biasLo ≤ decodeBias n ∧ decodeBias n ≤ f.conv.biasHi ∧
  (decodeScale n).Valid ∧ normal (weightBits n) ∧
  Stable (numerator t n) (denominator t) (decodeScale n).m

instance (f : Filter) (t : Table) (n : Nat) : Decidable (Good f t n) := by
  unfold Good
  infer_instance

def entry : Nat → Nat → Nat
  | n, 0 => n % 2 ^ 100
  | n, i+1 => entry (n >>> 100) i

def validate (f : Filter) (t : Table) : Nat → Nat → Bool
  | n, 0 => n == 0
  | n, k+1 => decide (Good f t (n % 2 ^ 100)) && validate f t (n >>> 100) k

theorem validate_good {f : Filter} {t : Table} {n k : Nat} (hv : validate f t n k = true)
    {i : Nat} (hi : i < k) : Good f t (entry n i) := by
  induction k generalizing n i with
  | zero => omega
  | succ k ih =>
    simp only [validate, Bool.and_eq_true, decide_eq_true_eq] at hv
    cases i with
    | zero => exact hv.1
    | succ i => exact ih hv.2 (Nat.lt_of_succ_lt_succ hi)

def accepts (catalog : Catalog) : Stage → Bool
  | .conv f =>
    let t := catalog f.dst
    decide (normal t.inputBits ∧ normal t.outputBits) && validate f t t.data f.conv.channels
  | _ => true

theorem checked_channel {catalog : Catalog} (h : program.all (accepts catalog) = true)
    {f : Filter} (hf : Stage.conv f ∈ program) {i : Nat} (hi : i < f.conv.channels) :
    let t := catalog f.dst
    normal t.inputBits ∧ normal t.outputBits ∧ Good f t (entry t.data i) := by
  have valid := List.all_eq_true.mp h _ hf
  simp only [accepts, Bool.and_eq_true, decide_eq_true_eq] at valid
  exact ⟨valid.1.1, valid.1.2, validate_good valid.2 hi⟩

abbrev Weights := Filter → Nat → Nat → Byte

def parameters (catalog : Catalog) (weights : Weights) : Parameters :=
  fun f i =>
    let n := entry (catalog f.dst).data i
    ⟨weights f i, decodeBias n, decodeScale n⟩

/-- Discharge the graph theorem's bias and scale hypotheses for every
    output channel, with no premise on the signs of the weight bytes. -/
theorem covers {catalog : Catalog} (h : program.all (accepts catalog) = true)
    (weights : Weights) : Fits program (parameters catalog weights) := by
  intro s hs
  cases s with
  | conv f =>
    intro i hi
    have hb := (checked_channel h hs hi).2.2
    exact ⟨hb.1, hb.2.1, hb.2.2.1⟩
  | add | mean => trivial

/-- Reduce one layer per proof term so the kernel can release temporary
    arithmetic expressions before moving to the next layer. -/
theorem step {p : Stage → Bool} {s : Stage} {rest : List Stage}
    (hs : p s = true) (hr : rest.all p = true) : (s :: rest).all p = true := by
  simp [hs, hr]

-- Strict margin, half-way value, and a trailing undeclared channel.
example : Stable (1073741825 * 32768 + 16382) 32768 1073741825 ∧
    ¬Stable (1073741825 * 32768 + 16383) 32768 1073741825 ∧
    ¬Stable (1073741825 * 32768 + 16384) 32768 1073741825 := by decide +kernel

example (f : Filter) (t : Table) : validate f t 1 0 = false := rfl

end MobileNet.Calibration
