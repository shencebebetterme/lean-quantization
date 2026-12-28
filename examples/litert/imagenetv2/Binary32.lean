import Tables
import Quantization.ArgMax

/-!
Exact finite binary32 model for the input convolution. Units are 2^-149.
The arithmetic reference minimizes distance over all nonnegative finite
binary32 encodings, breaking ties by the low bit of the significand, and
then rounds once more on an integer grid. This search is a specification.
The integer graph instead uses two lookups. No hardware floats occur here.
-/

namespace MobileNet.ImageNetV2.Binary32

open Threshold

abbrev Grid := Nat → Int

def increasing (v : Grid) : Prop := ∀ i j, i < j → v i < v j

/-- Twice the absolute error, plus the parity bit. Since grid units are
    integers, one unit of error always dominates the parity term. -/
def score (v : Grid) (x : Int) (i : Nat) : Int :=
  -2 * max (x - v i) (v i - x) - ((i % 2 : Nat) : Int)

def nearest (v : Grid) (cap : Nat) (x : Int) : Nat :=
  (Quantization.ArgMax.first (n := cap) (fun i => score v x i.val)).val

theorem bounded (v : Grid) (cap : Nat) (x : Int) : nearest v cap x ≤ cap :=
  Nat.le_of_lt_succ (Quantization.ArgMax.first (n := cap) (fun i => score v x i.val)).isLt

theorem best (v : Grid) (x : Int) {i cap : Nat} (hi : i ≤ cap) :
    score v x i ≤ score v x (nearest v cap x) :=
  (Quantization.ArgMax.first_spec (n := cap) (fun j => score v x j.val)
    ⟨i, Nat.lt_succ_of_le hi⟩).1

/-- Exact adjacent-level decision, including which side receives equality. -/
theorem crosses {v : Grid} (hv : increasing v) (x : Int) {t cap : Nat} (ht : t < cap) :
    t < nearest v cap x ↔
      v t + v (t+1) < 2*x ∨ v t + v (t+1) = 2*x ∧ t % 2 = 1 := by
  let k := nearest v cap x
  have h := hv t (t+1) (by omega)
  constructor
  · intro hit
    change t < k at hit
    have a : score v x t ≤ score v x k := best _ _ (by omega)
    unfold score at a
    by_cases e : k = t+1
    · rw [e] at a; omega
    have next := hv (t+1) k (by omega)
    omega
  · intro hi
    change t < k
    by_cases e : t < k
    · exact e
    have a : score v x (t+1) ≤ score v x k := best _ _ ht
    unfold score at a
    by_cases same : k = t
    · rw [same] at a; omega
    have prev := hv k t (by omega)
    omega

/-- Maximum finite positive binary32 bit pattern. -/
def last : Nat := 0x7f7fffff

/-- Nonnegative binary32 on the finite range, including zero and subnormals. -/
def units (k : Nat) : Nat :=
  let e := k / 8388608
  let f := k % 8388608
  if e = 0 then f else (8388608 + f) * 2 ^ (e - 1)

def value (k : Nat) : Int := units k

theorem units_step (k : Nat) : units k < units (k+1) := by
  simp only [units]
  by_cases e : (k + 1) / 8388608 = k / 8388608
  · rw [e]
    split
    · omega
    exact Nat.mul_lt_mul_of_pos_right (by omega) (Nat.pow_pos (by decide))
  have endExp : k % 8388608 = 8388607 := by omega
  have startExp : (k+1) % 8388608 = 0 := by omega
  have step : (k+1) / 8388608 = k / 8388608 + 1 := by omega
  rw [endExp, startExp, step]
  by_cases sub : k / 8388608 = 0
  · rw [sub]; decide
  rw [ite_eq_right sub, ite_eq_right (by omega : k/8388608+1 ≠ 0), Nat.add_sub_cancel,
    show k/8388608 = k/8388608 - 1 + 1 from by omega] -- expose the doubled spacing
  rw [Nat.pow_succ, Nat.add_sub_cancel]
  have pos : 0 < 2^(k/8388608-1) := Nat.pow_pos (by decide)
  omega

theorem value_increasing : increasing value := by
  intro i j hij
  unfold value
  rw [Int.ofNat_lt]
  induction j with
  | zero => omega
  | succ j ih =>
    by_cases e : i = j
    · rw [e]; exact units_step _
    exact Nat.lt_trans (ih (by omega)) (units_step _)

def unitScale : Int := 2 ^ 149

def intGrid (n : Nat) : Int := n * unitScale

theorem intGrid_increasing : increasing intGrid := by
  intro i j h
  exact Int.mul_lt_mul_of_pos_right (Int.ofNat_lt.mpr h) (by decide : 0 < unitScale)

theorem scaled_increasing {d : Int} (hd : 0 < d) : increasing (fun k => value k * d) :=
  fun i j h => Int.mul_lt_mul_of_pos_right (value_increasing i j h) hd

/-- Positive binary32 encoding of the midpoint j - 1/2. -/
def center (j : Nat) : Nat :=
  let e := (2*j - 1).log2
  (125 + e) * 8388608 + (2*j - 1) * 2^(23-e)

/-- For an odd j the integer tie excludes the midpoint. For an even j
    the preceding binary32 level is the last one below the threshold. -/
def edge (j : Nat) : Nat := if j % 2 = 1 then center j else center j - 1

def adjusted (j : Nat) : Int :=
  if j % 2 = 1 then midpoint j + radius j else midpoint j - radius j

/-- Check the encodings and their neighboring spacing on the complete
    output alphabet. The final factor is 2 * 2^(149-26). -/
def Boundary (j : Nat) : Prop :=
  edge j < last ∧ 0 < center j ∧ (edge j % 2 = 1 ↔ j % 2 ≠ 1) ∧
  2 * value (center j) = intGrid (j-1) + intGrid j ∧
  value (edge j) + value (edge j + 1) = adjusted j * 2^124

instance (j : Nat) : Decidable (Boundary j) := by unfold Boundary; infer_instance

set_option maxRecDepth 4096 in
theorem boundaries : (List.range 255).all (fun j => decide (Boundary (j+1))) = true := by
  decide +kernel

theorem boundary {j : Nat} (lo : 1 ≤ j) (hi : j ≤ 255) : Boundary j := by
  have h := List.all_eq_true.mp boundaries (j-1) (List.mem_range.mpr (by omega))
  simp only [decide_eq_true_eq, show j-1+1 = j by omega] at h
  exact h

theorem integer_iff (k : Nat) {j cap : Nat} (large : 255 ≤ cap) (lo : 1 ≤ j) (hi : j ≤ 255) :
    j ≤ nearest intGrid cap (value k) ↔ edge j < k := by
  obtain ⟨_, pos, _, middle, _⟩ := boundary lo hi
  have h := crosses intGrid_increasing (value k) (show j-1 < cap by omega)
  rw [show j - 1 + 1 = j by omega, ← middle] at h
  by_cases e : k = center j
  · rw [e] at h ⊢
    unfold edge
    split <;> omega
  by_cases lt : k < center j
  · have earlier := value_increasing k (center j) lt
    unfold edge
    split <;> omega
  have later := value_increasing (center j) k (by omega)
  unfold edge
  split <;> omega

/-- Place a rational scaled product on the positive finite binary32 grid.
    Multiplying both distance arguments by the common positive denominator
    preserves comparisons and equality of errors. -/
def product (c : Channel) (x : Int) : Nat :=
  nearest (fun k => value k * c.den) last (x * (c.num * unitScale))

theorem product_iff {c : Channel} (x : Int) (hd : 0 < c.den)
    {j : Nat} (lo : 1 ≤ j) (hi : j ≤ 255) :
    edge j < product c x ↔ reaches c x j := by
  obtain ⟨bound, _, parity, _, pair⟩ := boundary lo hi
  have left : value (edge j) * c.den + value (edge j + 1) * c.den =
      adjusted j * c.den * 2^124 := by
    rw [← Int.add_mul, pair, Int.mul_assoc, Int.mul_comm (2^124 : Int), ← Int.mul_assoc]
  have right : 2 * (x * (c.num * unitScale)) = x * (c.num * 67108864) * 2^124 := by
    rw [Int.mul_comm 2 _, Int.mul_assoc, Int.mul_assoc, Int.mul_assoc x, Int.mul_assoc,
      show unitScale * 2 = 67108864 * 2^124 by decide]
  rw [product, crosses (scaled_increasing hd) _ bound]
  rw [left, right, parity, adjusted, reaches]
  by_cases e : j % 2 = 1
  · simp only [e, ite_true]; omega
  · simp only [e, ite_false]; omega

theorem times {v : Grid} (hv : increasing v) {d : Int} (hd : 0 < d)
    (x : Int) (cap : Nat) :
    nearest (fun i => v i * d) cap (x*d) = nearest v cap x := by
  have larger : increasing (fun i => v i * d) :=
    fun i j h => Int.mul_lt_mul_of_pos_right (hv i j h) hd
  have levels : ∀ t, t < cap →
      (t < nearest (fun i => v i * d) cap (x*d) ↔ t < nearest v cap x) := by
    intro t ht
    rw [crosses larger _ ht, crosses hv _ ht, ← Int.add_mul, ← Int.mul_assoc 2 x d,
      Int.mul_lt_mul_right hd, Int.mul_eq_mul_right_iff (by omega : d ≠ 0)]
  have h := bounded (fun i => v i * d) cap (x*d)
  have g := bounded v cap x
  by_cases a : nearest v cap x < nearest (fun i => v i * d) cap (x*d)
  · have := (levels _ (Nat.lt_of_lt_of_le a h)).mp a
    omega
  by_cases b : nearest (fun i => v i * d) cap (x*d) < nearest v cap x
  · have := (levels _ (Nat.lt_of_lt_of_le b g)).mpr b
    omega
  omega

/-- Integer-to-binary32 conversion of a magnitude. -/
def convert (n : Nat) := nearest value last (intGrid n)

/-- Binary32 multiplication of two nonnegative finite values. The grid
    is scaled by 2^149 once more to keep their exact product integral. -/
def multiply (a b : Nat) :=
  nearest (fun i => value i * unitScale) last (value a * value b)

/-- Nonnegative finite inputs up to 2^24 have an exact encoding. -/
theorem representable {n : Nat} (hn : n ≤ 16777216) :
    ∃ k, k ≤ last ∧ value k = intGrid n := by
  by_cases zero : n = 0
  · subst n; exact ⟨0, by decide, by decide⟩
  by_cases full : n = 16777216
  · subst n; exact ⟨0x4b800000, by decide, by decide⟩
  let e := n.log2
  have he : e < 24 := (Nat.log2_lt zero).mpr (by omega)
  let m := n * 2^(23-e)
  have lo : 8388608 ≤ m := calc
    8388608 = 2^e * 2^(23-e) := by rw [← Nat.pow_add, show e + (23-e) = 23 by omega]
    _ ≤ m := Nat.mul_le_mul_right _ (Nat.log2_self_le zero)
  have hi : m < 16777216 := calc
    m < 2^(e+1) * 2^(23-e) :=
      Nat.mul_lt_mul_of_pos_right Nat.lt_log2_self (Nat.pow_pos (by decide))
    _ = 16777216 := by rw [← Nat.pow_add, show e + 1 + (23-e) = 24 by omega]
  let k := (126+e) * 8388608 + m
  have limit : k ≤ last := by unfold k last; omega
  have exponent : k / 8388608 = 127+e := by unfold k; omega
  have fraction : k % 8388608 = m-8388608 := by unfold k; omega
  have exactUnits : units k = n * 2^149 := by
    simp only [units, exponent, fraction, ite_eq_right (by omega : 127 + e ≠ 0)]
    rw [Nat.add_sub_of_le lo]
    unfold m
    rw [Nat.mul_assoc, ← Nat.pow_add, show 23 - e + (127 + e - 1) = 149 by omega]
  refine ⟨k, limit, ?_⟩
  rw [value, exactUnits, Int.natCast_mul, Int.natCast_pow, intGrid, unitScale]
  rfl

theorem convert_exact {n : Nat} (hn : n ≤ 16777216) : value (convert n) = intGrid n := by
  obtain ⟨k, hk, he⟩ := representable hn
  have h : score value (intGrid n) k ≤ score value (intGrid n) (convert n) := best _ _ hk
  unfold score at h
  rw [he] at h
  omega

/-- This equality connects the exact model scale ratio to the *stored*
    binary32 multiplier. Encodings are checked independently below. -/
def Represents (c : Channel) (b : Nat) : Prop :=
  b ≤ last ∧ 0 < value b ∧ value b ≤ unitScale ∧ value b * c.den = c.num * unitScale

instance (c : Channel) (b : Nat) : Decidable (Represents c b) := by unfold Represents; infer_instance

theorem multiply_exact {c : Channel} {b n : Nat} (h : Represents c b) (hd : 0 < c.den)
    (hn : n ≤ 16777216) : multiply (convert n) b = product c n := by
  rw [multiply, convert_exact hn, intGrid, Int.mul_right_comm, times value_increasing
    (by decide : 0 < unitScale), product, ← h.2.2.2, ← Int.mul_assoc, times value_increasing hd]

theorem nearest_le {v : Grid} (hv : increasing v) {x : Int} {t cap : Nat} (h : x ≤ v t) :
    nearest v cap x ≤ t := by
  by_cases e : t < nearest v cap x
  · have ht := Nat.lt_of_lt_of_le e (bounded v cap x)
    have cross := (crosses hv x ht).mp e
    have step := hv t (t+1) (by omega)
    omega
  omega

theorem value_le {i j : Nat} (h : i ≤ j) : value i ≤ value j := by
  by_cases eq : i = j
  · rw [eq]; exact Int.le_refl _
  exact Int.le_of_lt (value_increasing i j (by omega))

def roundedMagnitude (x : Int) (b : Nat) :=
  nearest intGrid 2147483647 (value (multiply (convert x.natAbs) b))

/-- No overflow of the finite multiplication or the signed integer cast.
    A rounded input below 2^30 times a scale at most one is still at most
    2^30, an exact value in both formats. -/
theorem magnitude_bound {c : Channel} {b : Nat} {x : Int} (h : Represents c b)
    (lo : -1073741824 ≤ x) (hi : x ≤ 16777216) :
    convert x.natAbs ≤ 0x4e800000 ∧ multiply (convert x.natAbs) b ≤ 0x4e800000 ∧
      roundedMagnitude x b ≤ 1073741824 := by
  have exactLimit : value 0x4e800000 = intGrid 1073741824 := by decide
  have input : intGrid x.natAbs ≤ value 0x4e800000 := by
    rw [exactLimit, intGrid, intGrid]
    exact Int.mul_le_mul_of_nonneg_right (by omega) (by decide)
  have hc : convert x.natAbs ≤ 0x4e800000 := nearest_le value_increasing input
  have hp : value (convert x.natAbs) * value b ≤ value 0x4e800000 * unitScale := by
    have hu : 0 ≤ value (convert x.natAbs) := by unfold value; omega
    exact Int.le_trans (Int.mul_le_mul_of_nonneg_left h.2.2.1 hu)
      (Int.mul_le_mul_of_nonneg_right (value_le hc) (by decide))
  have hm : multiply (convert x.natAbs) b ≤ 0x4e800000 :=
    nearest_le (scaled_increasing (by decide : 0 < unitScale)) hp
  exact ⟨hc, hm, nearest_le intGrid_increasing (by rw [← exactLimit]; exact value_le hm)⟩

/-- Original signs are carried through both magnitude conversions.
    Output is offset-binary. Subtract 128 for a signed int8 result. -/
def output (x : Int) (b : Nat) : Int :=
  let q := (roundedMagnitude x b : Int)
  Quantization.clip 0 255 (if x < 0 then -q else q)

theorem corrected_bounds {c : Channel} {x : Int} (hc : calibrated c = true)
    (lo : -1073741824 ≤ x) (hi : x < 1073741824) :
    0 ≤ corrected c x ∧ corrected c x ≤ 255 := by
  have hs := (calibration hc).2.2.2
  have u := (search_level hs (show target c 0 ≤ x from lo)
    (show x < target c 256 from hi)).1
  rw [corrected_eq hc lo hi]
  omega

theorem negative {c : Channel} {x : Int} (hc : calibrated c = true)
    (lo : -1073741824 ≤ x) (hi : x < 0) : corrected c x = 0 := by
  obtain ⟨⟨hn, hd, _⟩, _⟩ := calibration hc
  have no : ¬ reaches c x 1 := by
    have nonpos := Int.mul_nonpos_of_nonpos_of_nonneg (Int.le_of_lt hi)
      (by omega : 0 ≤ c.num * 67108864)
    rw [reaches, ite_eq_left (by decide : 1 % 2 = 1),
        show midpoint 1 + radius 1 = 33554434 by decide]
    omega
  have h := mt (corrected_iff hc lo (by omega) (by decide : 1 ≤ (1 : Nat)) (by decide)).mp no
  have hl := (corrected_bounds hc lo (by omega)).1
  omega

theorem positive_iff {c : Channel} {b : Nat} {x : Int} (hc : calibrated c = true)
    (h : Represents c b) (lo : 0 ≤ x) (hi : x ≤ 16777216)
    {j : Nat} (jl : 1 ≤ j) (jh : j ≤ 255) :
    (j : Int) ≤ corrected c x ↔ j ≤ roundedMagnitude x b := by
  have hd := (calibration hc).1.2.1
  rw [corrected_iff hc (by omega) (by omega) jl jh, roundedMagnitude, multiply_exact h hd
    (show x.natAbs ≤ 16777216 by omega), Int.natAbs_of_nonneg lo, integer_iff _ (by decide) jl jh,
    product_iff x hd jl jh]

/-- Universal refinement of this model of the source arithmetic. Includes
    exact integer input casting, scale storage, both nearest-even rounds,
    clamp, signed inputs and the two lookup repair of the Q31 candidate. -/
theorem corrected_output {c : Channel} {b : Nat} {x : Int} (hc : calibrated c = true)
    (h : Represents c b) (lo : -1073741824 ≤ x) (hi : x ≤ 16777216) :
    corrected c x = output x b := by
  by_cases sign : x < 0
  · rw [negative hc lo sign]
    unfold output Quantization.clip
    simp only [sign, ite_true]
    omega
  have bound := corrected_bounds hc lo (by omega)
  have eq := fun j => positive_iff hc h (by omega : 0 ≤ x) hi (j := j)
  unfold output Quantization.clip
  simp only [sign, ite_false]
  by_cases low : corrected c x < max 0 (min 255 (roundedMagnitude x b : Int))
  · have e := eq ((corrected c x).toNat + 1) (by omega) (by omega)
    omega
  by_cases high : max 0 (min 255 (roundedMagnitude x b : Int)) < corrected c x
  · have e := eq (corrected c x).toNat (by omega) (by omega)
    omega
  omega

/-- Bit patterns of the prepared binary32 scale factors. -/
def bits : List Nat := [
  995158508, 1007993789, 1003969733, 884143356,
  983130563, 987495673, 1002294766, 884143356,
  1006782442, 995951601, 1004929763, 884143356,
  884143356, 884143356, 986438810, 993715486,
  916672139, 994842170, 993335609, 884143356,
  981777577, 982853487, 999678873, 994363070,
  982658876, 996470522, 945953875, 1008471726,
  884143356, 980639087, 1008414133, 973795810]

theorem bit_count : bits.length = 32 := by decide

theorem exact_scales :
    (channels.zip bits).all (fun p => decide (Represents p.1 p.2)) = true := by decide +kernel

theorem lookup {i : Nat} {c : Channel} (hc : channels[i]? = some c) :
    ∃ b, bits[i]? = some b ∧ Represents c b := by
  obtain ⟨hi, rfl⟩ := List.getElem?_eq_some_iff.mp hc
  have h : i < bits.length := by simpa only [bit_count, channel_count] using hi
  refine ⟨bits[i], List.getElem?_eq_getElem h, ?_⟩
  have ok : i < (channels.zip bits).length := by rw [List.length_zip]; omega
  have he := List.all_eq_true.mp exact_scales _ (List.getElem_mem ok)
  rw [List.getElem_zip] at he
  exact of_decide_eq_true he

/-- A closed refinement theorem per actual channel. The upper input
    limit is the exact-conversion bound. Negative inputs can have larger
    magnitudes because the output activation clamps them to zero. -/
theorem mobileNet {i b : Nat} {c : Channel} {x : Int}
    (hc : channels[i]? = some c) (hb : bits[i]? = some b)
    (lo : -1073741824 ≤ x) (hi : x ≤ 16777216) :
    Quantization.Valid32 x c.m c.s ∧ candidate c x ≤ 255 ∧
    roundedMagnitude x b ≤ 1073741824 ∧
    Quantization.clip (-128) 127 (corrected c x - 128) = output x b - 128 := by
  obtain ⟨b', hb', h⟩ := lookup hc
  rw [hb] at hb'
  cases hb'
  have cal := every_channel (List.mem_of_getElem? hc)
  obtain ⟨valid, bound⟩ := legal cal lo (by omega)
  refine ⟨valid, bound, (magnitude_bound h lo hi).2.2, ?_⟩
  have limits := corrected_bounds cal lo (by omega)
  rw [← corrected_output cal h lo hi]
  unfold Quantization.clip
  omega

/-- Each measured witness agrees with the explicitly encoded arithmetic. -/
theorem observation {w : Observation} (h : agrees w = true) :
    ∃ b, bits[w.channel]? = some b ∧ output w.acc b - 128 = w.original := by
  unfold agrees at h
  cases hc : channels[w.channel]? with
  | none => simp [hc] at h
  | some c =>
    simp only [hc, decide_eq_true_eq] at h
    obtain ⟨lo, hi, _, code, _⟩ := h
    obtain ⟨b, hb, scale⟩ := lookup hc
    rw [corrected_output (every_channel (List.mem_of_getElem? hc)) scale lo hi] at code
    exact ⟨b, hb, code⟩

end MobileNet.ImageNetV2.Binary32
