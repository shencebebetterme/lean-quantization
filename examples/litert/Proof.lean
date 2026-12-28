import Quantization.LiteConv
import Quantization.ArgMax

/-!
MobileNetV2 from Coral test_data. See NOTICE.md for the pinned sources.
`run.py` regenerates the data from the model, the crop and actual executions.
The Lean boundary consists of the layer descriptors, one RGB receptive
field and its filter, and sparse rows of observed uint8 output codes.
-/

namespace MobileNet

open Quantization Quantization.Lite

set_option maxRecDepth 4096
set_option maxHeartbeats 2000000

abbrev Row := List (Nat × Int)

-- BEGIN GENERATED
def stem : Conv := ⟨27, 32, -1, -128, -324204896, 11169961⟩

def convs : List Conv := [
  stem,
  ⟨9, 32, -128, -128, -43172, 35016⟩,
  ⟨32, 16, -128, 7, -24807, 31973⟩,
  ⟨16, 96, 7, -128, -9294, 23559⟩,
  ⟨9, 96, -128, -128, -75778, 114254⟩,
  ⟨96, 24, -128, -7, -31323, 40542⟩,
  ⟨24, 144, -7, -128, -7520473, 77682⟩,
  ⟨9, 144, -128, -128, -7147, 69752⟩,
  ⟨144, 24, -128, -3, -90124, 83395⟩,
  ⟨24, 144, -1, -128, -7797, 27715⟩,
  ⟨9, 144, -128, -128, -26228, 133654⟩,
  ⟨144, 32, -128, 2, -65444, 45043⟩,
  ⟨32, 192, 2, -128, -12450, 73070⟩,
  ⟨9, 192, -128, -128, -39384, 35063⟩,
  ⟨192, 32, -128, -14, -49487, 48983⟩,
  ⟨32, 192, 6, -128, -8389, 122038⟩,
  ⟨9, 192, -128, -128, -24889, 57218⟩,
  ⟨192, 32, -128, -6, -58805, 37905⟩,
  ⟨32, 192, -3, -128, -9541, 24052⟩,
  ⟨9, 192, -128, -128, -4765, 103443⟩,
  ⟨192, 64, -128, -6, -80945, 89424⟩,
  ⟨64, 384, -6, -128, -21437, 205561⟩,
  ⟨9, 384, -128, -128, -27136, 41074⟩,
  ⟨384, 64, -128, -31, -45322, 33089⟩,
  ⟨64, 384, -14, -128, -13286, 124217⟩,
  ⟨9, 384, -128, -128, -33791, 52753⟩,
  ⟨384, 64, -128, -8, -28151, 29990⟩,
  ⟨64, 384, -9, -128, -12505, 48099⟩,
  ⟨9, 384, -128, -128, -48371, 28241⟩,
  ⟨384, 64, -128, -4, -36176, 39272⟩,
  ⟨64, 384, -3, -128, -13986, 56861⟩,
  ⟨9, 384, -128, -128, -16987, 49371⟩,
  ⟨384, 96, -128, -1, -90749, 91597⟩,
  ⟨96, 576, -1, -128, -18928, 14593724⟩,
  ⟨9, 576, -128, -128, -42818, 32506⟩,
  ⟨576, 96, -128, -15, -71002, 70744⟩,
  ⟨96, 576, -1, -128, -21355, 71385⟩,
  ⟨9, 576, -128, -128, -43893, 47455⟩,
  ⟨576, 96, -128, -1, -62397, 61775⟩,
  ⟨96, 576, -21, -128, -17075, 167358⟩,
  ⟨9, 576, -128, -128, -23244, 88790⟩,
  ⟨576, 160, -128, 3, -130801, 140052⟩,
  ⟨160, 960, 3, -128, -17185, 77789⟩,
  ⟨9, 960, -128, -128, -63779, 37232⟩,
  ⟨960, 160, -128, 15, -65383, 72189⟩,
  ⟨160, 960, 3, -128, -26368, 86945⟩,
  ⟨9, 960, -128, -128, -116547, 45287⟩,
  ⟨960, 160, -128, 14, -46666, 63645⟩,
  ⟨160, 960, 9, -128, -18946, 61897⟩,
  ⟨9, 960, -128, -128, -55919, 55531⟩,
  ⟨960, 320, -128, 7, -145286, 112391⟩,
  ⟨320, 1280, 7, -128, -18598, -8562⟩,
  ⟨1280, 1001, -128, -53, -87154, 59982⟩]

def adds : List Residual.Add := [
  ⟨⟨1461228360, 1⟩, ⟨1073741824, 0⟩, ⟨1923320302, 19⟩, -7, -3, -1⟩,
  ⟨⟨1073741824, 0⟩, ⟨2098085103, 1⟩, ⟨1798149737, 19⟩, 2, -14, 6⟩,
  ⟨⟨1073741824, 0⟩, ⟨2058854963, 1⟩, ⟨1694495297, 19⟩, 6, -6, -3⟩,
  ⟨⟨1073741824, 0⟩, ⟨1921681490, 1⟩, ⟨1087021813, 18⟩, -6, -31, -14⟩,
  ⟨⟨1073741824, 0⟩, ⟨1846161672, 1⟩, ⟨2016905347, 19⟩, -14, -8, -9⟩,
  ⟨⟨1073741824, 0⟩, ⟨1669852887, 1⟩, ⟨1925092815, 19⟩, -9, -4, -3⟩,
  ⟨⟨1073741824, 0⟩, ⟨1763176792, 1⟩, ⟨1926931837, 19⟩, -1, -15, -1⟩,
  ⟨⟨1887240289, 1⟩, ⟨1073741824, 0⟩, ⟨1442204854, 19⟩, -1, -1, -21⟩,
  ⟨⟨1073741824, 0⟩, ⟨1588764870, 1⟩, ⟨1978286623, 19⟩, 3, 15, 3⟩,
  ⟨⟨1687769686, 1⟩, ⟨1073741824, 0⟩, ⟨1483911420, 19⟩, 3, 14, 9⟩]

def poolScale : Scale := ⟨864840122, 4⟩

def rgb : List Int := [21, 22, 75, 23, 26, 81, 22, 24, 83, 22, 25, 77, 24, 28, 84, 23, 27, 86, 23, 26, 79, 24, 29, 90, 24, 27, 89]

def filterCodes : List Int := [-84, -124, -45, -78, -127, -39, -7, -3, -11, -50, -59, -22, -43, -68, -23, 8, -6, -7, -5, -1, 1, -4, 3, -2, 6, 0, 4]

def bias : Int := 121025

def q : Scale := ⟨1226284507, 9⟩

def inBits : Nat := 1006665857

def weightBits : Nat := 995837657

def outBits : Nat := 1019265217

def sourceCodes : Row := [
  (401, 24), (430, 1), (433, 1), (434, 1), (440, 6),
  (452, 1), (458, 3), (466, 1), (514, 2), (611, 1),
  (631, 1), (644, 2), (653, 59), (668, 55), (682, 1),
  (684, 1), (716, 1), (744, 1), (753, 1), (820, 1),
  (835, 26), (855, 2), (863, 2), (907, 4), (918, 2),
  (922, 1), (982, 2), (983, 1)]

def probeCodes : Row := [
  (401, 25), (430, 1), (433, 1), (434, 1), (440, 6),
  (452, 1), (458, 3), (466, 1), (514, 2), (611, 1),
  (631, 1), (644, 1), (653, 58), (668, 62), (682, 1),
  (716, 1), (744, 1), (753, 1), (820, 1), (835, 24),
  (855, 2), (863, 2), (907, 4), (918, 2), (922, 1),
  (982, 2), (983, 1)]

def firstCodes : Row := [
  (401, 27), (430, 1), (433, 1), (434, 1), (440, 5),
  (452, 1), (458, 3), (466, 1), (514, 2), (611, 1),
  (644, 2), (653, 52), (668, 71), (682, 1), (716, 1),
  (744, 1), (753, 1), (820, 1), (835, 24), (855, 2),
  (863, 1), (907, 4), (918, 2), (922, 1), (982, 2),
  (983, 1)]

def singleCodes : Row := [
  (401, 28), (430, 1), (433, 1), (434, 1), (440, 5),
  (452, 1), (458, 3), (466, 1), (514, 2), (611, 1),
  (631, 1), (644, 1), (653, 49), (668, 71), (682, 1),
  (716, 1), (744, 1), (753, 1), (835, 26), (855, 2),
  (863, 1), (904, 1), (907, 4), (918, 2), (922, 1),
  (982, 2), (983, 1)]
-- END GENERATED

theorem checked :
    convs.length = 53 ∧ (convs.map Conv.channels).sum = 18057 ∧
    (convs.map fun c => c.k * c.channels).sum = 3471040 ∧
    Conv.accepts convs = true ∧ adds.length = 10 ∧
    (adds.all fun a => decide a.Valid) = true ∧ poolScale.Valid := by decide +kernel

/-- One uniform certificate per layer, independent of pixel values and
    the arrangement of signed weights in each receptive field. -/
theorem every_patch {c : Conv} (hc : c ∈ convs) {xs : List Linear.Lane} {b : Int} {s : Scale}
    (ht : Linear.Typed (c.params b) xs) (hn : xs.length = c.k)
    (hb : c.biasLo ≤ b ∧ b ≤ c.biasHi) (hs : s.Valid) :
    c.Agreement xs b s :=
  ((Conv.accepts_iff convs).mp checked.2.2.2.1 _ hc).correct ht hn hb hs

theorem every_add {a : Residual.Add} (ha : a ∈ adds) (t : Target) {x y : Int}
    (hx : Linear.Code.s8.contains x) (hy : Linear.Code.s8.contains y) :
    a.lower t x y = a.eval x y := by
  have h := List.all_eq_true.mp checked.2.2.2.2.2.1 a ha
  exact (Residual.Add.Valid.correct (of_decide_eq_true h) t hx hy).2

theorem global_mean (t : Target) {xs : List Int} (hx : ∀ x ∈ xs, Linear.Code.s8.contains x)
    (hn : xs.length = 49) :
    poolScale.lower t (Mean.targetSum xs (-128)) (-128) (-128) 127 =
      poolScale.eval (Mean.sourceSum xs (-128)) (-128) (-128) 127 :=
  Mean.correct checked.2.2.2.2.2.2 t _ hx (by decide) (by omega)

-- Positive normal IEEE binary32 values in units of 2^-149.
def units (bits : Nat) : Int :=
  (↑(2 ^ 23 + bits % 2 ^ 23 : Nat) : Int) * 2 ^ (bits / 2 ^ 23 - 1)

theorem scale_checked :
    (∀ b ∈ [inBits, weightBits, outBits], 2 ^ 23 ≤ b ∧ b < 255 * 2 ^ 23) ∧
    q.m = nearestUp (units inBits * units weightBits * 2 ^ (31 + q.r))
      (units outBits * 2 ^ 149) ∧ q.m = 1226284507 ∧ q.r = 9 := by decide +kernel

-- NHWC [0,0,9,24] uses RGB rows 0..2, columns 18..20, in HWC order.
def lanes : List Linear.Lane := (rgb.map (· - 128)).zip filterCodes
def acc : Int := Linear.reference (stem.params bias) lanes

theorem lane_safe : stem.Agreement lanes bias q := by
  apply every_patch (List.mem_cons_self) _ (by decide +kernel) (by decide +kernel) (by decide +kernel)
  unfold Linear.Typed
  decide +kernel

/-- The first rounding creates a tie. The original product is strictly
    below the halfway point. The negative control selects only this lane. -/
theorem lane_changes :
    rgb.length = 27 ∧ filterCodes.length = 27 ∧ acc = 194118 ∧ acc * q.m = 238043895929826 ∧
    acc * q.m < 216 * 2 ^ 40 + 2 ^ 39 ∧
    highMul acc q.m = 216 * 512 + 256 ∧
    stem.eval lanes bias q = 89 ∧
    clip (-128) 127 (applyScale32 acc q.m (31 + q.r) + stem.oz) = 88 ∧
    visible acc q.m stem.oz (-128) 127 q.r = true := by decide +kernel

theorem both_restore (t : Target) : stem.lower t lanes bias q = 89 := by
  rw [lane_safe.same]
  decide +kernel

-- Store only nonzero softmax output codes. The remaining entries are zero.
def scores (row : Row) (i : Fin 1001) : Int := (row.lookup i.val).getD 0

private theorem largest (row : Row) (w : Fin 1001) (hw : 0 < scores row w)
    (hb : ∀ p ∈ row, p.1 ≠ w.val → p.2 < scores row w) :
    ArgMax.first (scores row) = w := by
  let j := ArgMax.first (scores row)
  have h : scores row w ≤ scores row j := (ArgMax.first_spec _ w).1
  apply Decidable.byContradiction
  intro hne
  have hidx : j.val ≠ w.val := fun he => hne (Fin.ext he)
  unfold scores at h
  cases hp : row.lookup j.val with
  | none =>
    rw [hp] at h
    exact (Int.not_lt.mpr h) hw
  | some v =>
    rw [hp] at h
    obtain ⟨pre, post, he, _⟩ := List.lookup_eq_some_iff.mp hp
    have mem : (j.val, v) ∈ row := by rw [he]; simp
    exact (Int.not_lt.mpr h) (hb _ mem hidx)

theorem measured_winners :
    ArgMax.first (scores sourceCodes) = 653 ∧
    ArgMax.first (scores probeCodes) = 668 ∧
    ArgMax.first (scores firstCodes) = 668 ∧
    ArgMax.first (scores singleCodes) = 668 := by
  refine ⟨largest _ _ ?_ ?_, largest _ _ ?_ ?_, largest _ _ ?_ ?_, largest _ _ ?_ ?_⟩ <;>
    decide +kernel

end MobileNet
