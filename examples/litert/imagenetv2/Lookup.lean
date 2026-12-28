import Binary32
import Quantization.LiteGrid

/-!
Pointwise refinement of the two first-layer programs. The source uses
decimal scale literals from the mixed MLIR, the target the exact flat
lookup table and channel offsets from the integer MLIR. Parameters are
checked below after extraction, independently of the MLIR reader.
-/

namespace MobileNet.ImageNetV2.Lookup

open Quantization Quantization.Linear Quantization.Lite
open Threshold

def row (c : Channel) : List Int := (List.range 257).map (target c)

def read (data : List (List Int)) (offset : Nat) : Cuts :=
  fun j => (data.flatten[offset + j]?).getD 0

theorem fetch {cs : List Channel} {c : Channel} {i j : Nat}
    (hc : cs[i]? = some c) (hj : j ≤ 256) :
    read (cs.map row) (257*i) j = target c j := by
  unfold read
  induction cs generalizing i with
  | nil => simp at hc
  | cons a cs ih =>
    rw [List.map_cons, List.flatten_cons]
    have size : (row a).length = 257 := by simp [row]
    cases i with
    | zero =>
      simp only [List.getElem?_cons_zero, Option.some.injEq] at hc
      rw [List.getElem?_append_left (by omega), Nat.mul_zero, Nat.zero_add]
      rw [row, List.getElem?_map, List.getElem?_range]
      simp [hc]
      omega
    | succ i =>
      rw [List.getElem?_append_right (by omega), size,
          show 257 * (i + 1) + j - 257 = 257 * i + j by omega]
      exact ih hc

open Binary32 in
/-- The exact value of a printed decimal scale is a rational a/d.
    Check it lies strictly inside the rounding cell of b. -/
def Cell (a d : Int) (b : Nat) : Prop :=
  0 < d ∧ 0 < b ∧ b < last ∧ 64 * value b ≤ unitScale ∧
  value (b-1) * d + value b * d < 2 * (a * unitScale) ∧
  2 * (a * unitScale) < value b * d + value (b+1) * d

instance (a d : Int) (b : Nat) : Decidable (Cell a d b) := by unfold Cell; infer_instance

open Binary32 in
def decimal (a d : Int) := nearest (fun i => value i * d) last (a * unitScale)

open Binary32 in
theorem decimal_eq {a d : Int} {b : Nat} (h : Cell a d b) : decimal a d = b := by
  obtain ⟨hd, hb, hl, _, left, right⟩ := h
  have lo := crosses (scaled_increasing hd) (a * unitScale) (show b-1 < last by omega)
  rw [Nat.sub_add_cancel hb] at lo
  have hi := crosses (scaled_increasing hd) (a * unitScale) hl
  unfold decimal
  omega

/-- A pair of records read at one output channel. The weights and bias
    are shared by both modules. The two scale encodings are independent. -/
structure Literal where
  weights : List Int
  bias : Int
  a : Int
  d : Int
  m : Int
  s : Nat
  offset : Nat

def layer : Graph.Filter :=
  ⟨⟨109, 224, 3, -1⟩, 110, 3, 2, false, ⟨27, 32, -1, -128, -324204896, 11169961⟩⟩

theorem valid : layer.Valid ∧ layer.leadingPad = 0 ∧ layer.out = ⟨110, 112, 32, -128⟩ := by
  decide +kernel

def Fits (r : Literal) (i : Nat) (c : Channel) (b : Nat) : Prop :=
  r.weights.length = 27 ∧ r.weights.all (fun w => decide (Code.s8.contains w)) = true ∧
  layer.conv.biasLo ≤ r.bias ∧ r.bias ≤ layer.conv.biasHi ∧ Cell r.a r.d b ∧
  r.m = c.m ∧ r.s = c.s ∧ r.offset = 257 * i

instance (r : Literal) (i : Nat) (c : Channel) (b : Nat) : Decidable (Fits r i c b) := by
  unfold Fits; infer_instance

def check (rs : List Literal) (i : Nat) : Bool :=
  match rs[i]?, channels[i]?, Binary32.bits[i]? with
  | some r, some c, some b => decide (Fits r i c b)
  | _, _, _ => false

theorem checked {rs : List Literal} (h : (List.range 32).all (check rs) = true)
    {i : Nat} (hi : i < 32) :
    ∃ r c b, rs[i]? = some r ∧ channels[i]? = some c ∧ Binary32.bits[i]? = some b ∧
      Fits r i c b := by
  have ok := List.all_eq_true.mp h i (List.mem_range.mpr hi)
  unfold check at ok
  split at ok
  · exact ⟨_, _, _, by assumption, by assumption, by assumption, of_decide_eq_true ok⟩
  · contradiction

def weight (r : Literal) (j : Nat) : Graph.Byte := Graph.store ((r.weights[j]?).getD 0)

theorem weight_eq {r : Literal} {i b j : Nat} {c : Channel} (h : Fits r i c b)
    (hj : j < 27) : r.weights[j]? = some (weight r j).val := by
  have len : j < r.weights.length := h.1 ▸ hj
  have typed : Code.s8.contains r.weights[j] :=
    of_decide_eq_true (List.all_eq_true.mp h.2.1 _ (List.getElem_mem len))
  unfold weight Graph.store
  rw [List.getElem?_eq_getElem len]
  exact congrArg some (clip_eq_self typed.1 typed.2).symm

def window (r : Literal) (src : Graph.Tensor) (p : Graph.Point) : List Graph.Sample :=
  (List.range layer.conv.k).map fun j => (layer.load src p j, weight r j)

def params (r : Literal) := layer.conv.params r.bias

theorem bounds {r : Literal} {i b : Nat} {c : Channel} (h : Fits r i c b)
    {xs : List Lane} (ht : Typed (params r) xs) (hn : xs.length ≤ 27) :
    AllPartials (params r) xs ∧ -1073741824 ≤ reference (params r) xs ∧
      reference (params r) xs ≤ 16777216 ∧
      ∀ blocks, blocks.flatten.Perm xs →
        (kernel (params r) blocks (w32 (centeredCol (params r) xs))).toInt = reference (params r) xs := by
  have hb := h.2.2.1
  have he := h.2.2.2.1
  have hc : layer.conv.shape.covers (params r) := ⟨rfl, rfl, ⟨Int.le_refl _, Int.le_refl _⟩,
    ⟨Int.le_refl _, Int.le_refl _⟩, hb, he⟩
  have ha : (dot (params r) xs).natAbs ≤ layer.conv.shape.limit := by
    rw [Shape.limit, Nat.mul_assoc]
    exact sum_bound _ hn fun u hu =>
      mul_bound ((ht u hu).1.span_center hc.2.2.1) ((ht u hu).2.span_center hc.2.2.2.1)
  have safe := valid.1.1.1
  refine ⟨safe.partials hc ht hn, ?_, ?_, fun _ hp => (safe.correct hc ht hn hp).2⟩
  all_goals
    change -324204896 ≤ r.bias at hb
    change r.bias ≤ 11169961 at he
    change (dot (params r) xs).natAbs ≤ 442368 at ha
    rw [reference]
    have : (params r).bias = r.bias := rfl
    omega


open Binary32 in
/-- Ensure the unit rescale after the signed binary32-to-int32 cast also
    satisfies the TOSA helper's shift-dependent bound. -/
theorem scale_bound {a d x : Int} {b : Nat} (h : Cell a d b)
    (lo : -1073741824 ≤ x) (hi : x ≤ 16777216) : roundedMagnitude x b ≤ 16777216 := by
  have exactLimit : value 0x4e800000 = intGrid 1073741824 := by decide
  have input : intGrid x.natAbs ≤ value 0x4e800000 := by
    rw [exactLimit, intGrid, intGrid]
    exact Int.mul_le_mul_of_nonneg_right (by omega) (by decide)
  have hc : convert x.natAbs ≤ 0x4e800000 := nearest_le value_increasing input
  have small := h.2.2.2.1
  have vb : 0 ≤ value b := by unfold value; omega
  have hp : value (convert x.natAbs) * value b ≤ value 0x4b800000 * unitScale := by
    apply Int.le_trans (Int.mul_le_mul_of_nonneg_right (value_le hc) vb)
    rw [show value 0x4e800000 = value 0x4b800000 * 64 by decide, Int.mul_assoc]
    exact Int.mul_le_mul_of_nonneg_left small (by decide)
  have hm : multiply (convert x.natAbs) b ≤ 0x4b800000 :=
    nearest_le (scaled_increasing (by decide : 0 < unitScale)) hp
  exact nearest_le intGrid_increasing (by
    rw [show intGrid 16777216 = value 0x4b800000 by decide]
    exact value_le hm)

def unit (x : Int) : Int := applyScale32 x 1073741824 30

theorem unit_eq (x : Int) : unit x = x := by
  rw [unit, applyScale32, shift_as_ediv]
  omega

theorem unit_valid {x : Int} (lo : -16777216 ≤ x) (hi : x ≤ 16777216) :
    Valid32 x 1073741824 30 := by unfold Valid32; omega

/-- Mixed graph %10 and final %14, respectively. -/
def cast (r : Literal) (x : Int) : Int :=
  let v : Int := Binary32.roundedMagnitude x (decimal r.a r.d)
  if x < 0 then -v else v

def mixed (r : Literal) (x : Int) : Int := clip (-128) 127 (unit (cast r x) - 128)

/-- Integer graph. The signed int8 intermediate is re-centered to form
    the two indices. Both sentinel entries are part of the literal. -/
def base (r : Literal) (x : Int) : Int :=
  unit (clip (-128) 127 (applyScale32 x r.m r.s - 128) + 128)

def select (data : List (List Int)) (r : Literal) (x : Int) : Int :=
  repair (read data r.offset) x (base r x).toNat

def integer (data : List (List Int)) (r : Literal) (x : Int) : Int :=
  clip (-128) 127 (unit (select data r x) - 128)

structure Exact (data : List (List Int)) (r : Literal) (x : Int) : Prop where
  q31 : Valid32 x r.m r.s
  centered : Valid32 (base r x) 1073741824 30
  indices : 0 ≤ base r x ∧ base r x ≤ 255 ∧
    r.offset + (base r x).toNat + 1 < data.flatten.length
  last : Valid32 (select data r x) 1073741824 30
  floating : Valid32 (cast r x) 1073741824 30
  same : integer data r x = mixed r x

theorem table_size (cs : List Channel) : (cs.map row).flatten.length = 257 * cs.length := by
  induction cs with
  | nil => simp
  | cons a cs ih =>
    have size : (row a).length = 257 := by simp [row]
    rw [List.map_cons, List.flatten_cons, List.length_append, ih, size, List.length_cons]
    omega

theorem refine_rescales {data : List (List Int)} (hd : data = channels.map row)
    {r : Literal} {i b : Nat} {c : Channel} (hr : Fits r i c b)
    (hc : channels[i]? = some c) (hb : Binary32.bits[i]? = some b)
    {x : Int} (lo : -1073741824 ≤ x) (hi : x ≤ 16777216) :
    Exact data r x := by
  obtain ⟨_, _, _, _, h, hm, hs, hoff⟩ := hr
  obtain ⟨valid32, bound, _, result⟩ := Binary32.mobileNet hc hb lo hi
  have center : base r x = candidate c x := by
    rw [base, unit_eq, hm, hs, candidate]
    unfold clip
    omega
  have code : (base r x).toNat = candidate c x := by omega
  have correctedCode : select data r x = corrected c x := by
    rw [select, code, hd, hoff, repair, fetch hc (by omega), fetch hc (by omega)]
    rfl
  have bounds := Binary32.corrected_bounds (every_channel (List.mem_of_getElem? hc)) lo (by omega)
  have cell := scale_bound h lo hi
  have before : -16777216 ≤ cast r x ∧ cast r x ≤ 16777216 := by
    rw [cast, decimal_eq h]
    split <;> omega
  have addr := (gather_indices (c := i) (by
    rw [← channel_count]
    obtain ⟨hidx, _⟩ := List.getElem?_eq_some_iff.mp hc
    exact hidx) bound).2
  refine ⟨by rwa [hm, hs], unit_valid (by omega) (by omega),
    ⟨by omega, by omega, ?_⟩, unit_valid (by omega) (by omega), unit_valid before.1 before.2, ?_⟩
  · rw [hd, table_size, channel_count, hoff, code]
    exact addr
  rw [integer, unit_eq, correctedCode, result, mixed, unit_eq, cast,
      decimal_eq h, Binary32.output]
  unfold clip
  omega

/-- Keep the padded, unpadded and tiled execution choices explicit. -/
structure Agreement (data : List (List Int)) (r : Literal) (samples : List Graph.Sample) :
    Prop where
  weights : ∀ j, j < 27 → r.weights[j]? = some (weight r j).val
  partials : AllPartials (params r) (Graph.pad (-1) samples)
  rescale : Exact data r (reference (params r) (Graph.pad (-1) samples))
  same : integer data r (reference (params r) (Graph.pad (-1) samples)) =
    mixed r (reference (params r) (Graph.skip samples))
  tiled : ∀ blocks, blocks.flatten.Perm (Graph.pad (-1) samples) →
    integer data r (kernel (params r) blocks
        (w32 (centeredCol (params r) (Graph.pad (-1) samples)))).toInt =
      mixed r (reference (params r) (Graph.skip samples))

/-- All 112×112×32 positions. Input bytes are arbitrary. The result is
    independent of padding vs skipping and paired reduction tiling. -/
theorem pointwise {data : List (List Int)} {rs : List Literal}
    (hd : data = channels.map row) (ok : (List.range 32).all (check rs) = true)
    (src : Graph.Tensor) (p : Graph.Point) (hp : layer.out.has p) :
    ∃ r, rs[p.channel]? = some r ∧ Agreement data r (window r src p) := by
  obtain ⟨r, c, b, hr, hc, hb, fit⟩ := checked ok (show p.channel < 32 from hp.2.2)
  let xs := window r src p
  have hn : (Graph.pad layer.conv.iz xs).length ≤ 27 := by
    rw [Graph.pad, List.length_map, show xs = window r src p from rfl,
        window, List.length_map, List.length_range]
    exact Nat.le_refl _
  obtain ⟨partials, lo, hi, tiled⟩ :=
    bounds fit (Graph.pad_typed valid.1.1 r.bias xs) hn
  have eq := refine_rescales hd fit hc hb lo hi
  have skip : reference (params r) (Graph.skip xs) =
      reference (params r) (Graph.pad (-1) xs) := Graph.skip_eq_pad (params r) xs
  refine ⟨r, hr, fun _ hj => weight_eq fit hj, partials, eq, ?_, ?_⟩
  · exact eq.same.trans (congrArg (mixed r) skip.symm)
  intro blocks perm
  exact (congrArg (integer data r) (tiled blocks perm)).trans
    (eq.same.trans (congrArg (mixed r) skip.symm))

end MobileNet.ImageNetV2.Lookup
