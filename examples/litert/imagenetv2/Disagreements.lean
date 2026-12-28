import Lookup

/-!
All possible scalar rounding disagreements at this deployment cut.
Tight filter bounds prune crossing intervals, including large gaps on
constant filters. Completeness does not need a reachability assumption.
A packed synthetic input proves attainability for each remaining pair.
-/

namespace MobileNet.ImageNetV2.Disagreements

open Quantization Quantization.Linear Quantization.Lite
open Threshold Lookup

def first (w : Int) := min (-127*w) (128*w)
def last (w : Int) := max (-127*w) (128*w)
def limits (r : Literal) : Int × Int :=
  ((r.weights.map first).sum + r.bias, (r.weights.map last).sum + r.bias)

theorem lane {x : Int} (h : Code.s8.contains x) (w : Int) :
    first w ≤ (x - (-1)) * (w - 0) ∧ (x - (-1)) * (w - 0) ≤ last w := by
  change -128 ≤ x ∧ x ≤ 127 at h
  rw [Int.sub_zero, first, last]
  by_cases hw : 0 ≤ w
  · have lo := Int.mul_le_mul_of_nonneg_right (by omega : -127 ≤ x - (-1)) hw
    have hi := Int.mul_le_mul_of_nonneg_right (by omega : x - (-1) ≤ 128) hw
    omega
  have hw' : w ≤ 0 := by omega
  have lo := Int.mul_le_mul_of_nonpos_right (by omega : -127 ≤ x - (-1)) hw'
  have hi := Int.mul_le_mul_of_nonpos_right (by omega : x - (-1) ≤ 128) hw'
  omega

theorem sum_range {r : Literal} {xs : List Lane} (h : Typed (params r) xs) :
    ((xs.map Prod.snd).map first).sum ≤ dot (params r) xs ∧
    dot (params r) xs ≤ ((xs.map Prod.snd).map last).sum := by
  induction xs with
  | nil => simp [dot]
  | cons x xs ih =>
    have tail := ih (fun y hy => h y (List.mem_cons_of_mem _ hy))
    have head := lane (h x (List.mem_cons_self ..)).1 x.2
    simp only [dot, List.map_cons, List.sum_cons] at tail ⊢
    have az : (params r).az = -1 := rfl
    have bz : (params r).bz = 0 := rfl
    rw [az, bz] at tail ⊢
    omega

def acc (r : Literal) (src : Graph.Tensor) (p : Graph.Point) :=
  reference (params r) (Graph.pad (-1) (window r src p))

theorem band {r : Literal} {i b : Nat} {c : Channel} (h : Fits r i c b)
    (src : Graph.Tensor) (p : Graph.Point) :
    let x := acc r src p
    (-1073741824) ≤ x ∧ x ≤ 16777216 ∧ (limits r).1 ≤ x ∧ x ≤ (limits r).2 := by
  let xs := Graph.pad (-1) (window r src p)
  have n : xs.length = 27 := by simp [xs, Graph.pad, window, layer]
  have order : xs.map Prod.snd = r.weights := by
    apply List.ext_getElem (by rw [List.length_map, n, h.1])
    intro j hj hj'
    have hj27 : j < 27 := by rw [List.length_map, n] at hj; exact hj
    have w := weight_eq h hj27
    rw [List.getElem?_eq_getElem hj', Option.some.injEq] at w
    simp only [xs, Graph.pad, window, List.getElem_map, List.getElem_range, w]
  have ht : Typed (params r) xs :=
    Graph.pad_typed valid.1.1 r.bias (window r src p)
  obtain ⟨_, lo, hi, _⟩ := bounds h ht (Nat.le_of_eq n)
  have span := sum_range ht
  rw [order] at span
  exact ⟨lo, hi, Int.add_le_add_right span.1 _, Int.add_le_add_right span.2 _⟩

/-- Inclusive accumulator band intersected with a half-open gap. -/
def gap (l h a b : Int) : List Int :=
  let start := max l (min a b)
  let stop := min (h+1) (max a b)
  (List.range (stop - start).toNat).map fun k : Nat => start + k

theorem mem_gap (l h a b x : Int) :
    x ∈ gap l h a b ↔
    l ≤ x ∧ x ≤ h ∧ (a ≤ x ∧ ¬ b ≤ x ∨ b ≤ x ∧ ¬ a ≤ x) := by
  simp only [gap, List.mem_map, List.mem_range]
  constructor
  · rintro ⟨k, hk, he⟩
    omega
  intro hx
  exact ⟨(x - max l (min a b)).toNat, by omega, by omega⟩

def gaps (c : Channel) (l h : Int) : List Int :=
  (List.range 255).flatMap fun k => gap l h (fixed c (k+1)) (target c (k+1))

theorem mem_gaps {c : Channel} {x : Int} (hc : calibrated c = true)
    (lo : -1073741824 ≤ x) (hi : x < 1073741824) (l h : Int) :
    x ∈ gaps c l h ↔ l ≤ x ∧ x ≤ h ∧ (candidate c x : Int) ≠ corrected c x := by
  obtain ⟨⟨_, _, hm, _, hs, _⟩, _, _, sorted⟩ := calibration hc
  have f := candidate_level hm (by omega) lo hi
  have t := search_level sorted (show target c 0 ≤ x from lo) (show x < target c 256 from hi)
  let u := candidate c x
  let v := search (target c) x 255
  have fu : u ≤ 255 := f.1
  have tv : v ≤ 255 := t.1
  simp only [gaps, List.mem_flatMap, List.mem_range, mem_gap, corrected_eq hc lo hi]
  constructor
  · rintro ⟨j, hj, hl, hu, cross⟩
    rw [← f.2 (j+1) (by omega), ← t.2 (j+1) (by omega)] at cross
    omega
  rintro ⟨hl, hu, ne⟩
  have m : min u v < 255 := by omega
  refine ⟨min u v, m, hl, hu, ?_⟩
  rw [← f.2 _ (by omega), ← t.2 _ (by omega)]
  omega

abbrev Key := Nat × Int

def perChannel (rs : List Literal) (i : Nat) : List Int :=
  match rs[i]?, channels[i]? with
  | some r, some c => gaps c (limits r).1 (limits r).2
  | _, _ => []

def pairs (rs : List Literal) : List Key :=
  (List.range 32).flatMap fun i => (perChannel rs i).map (fun x => (i, x))

theorem mem_pairs (rs : List Literal) (i : Nat) (x : Int) :
    (i, x) ∈ pairs rs ↔ i < 32 ∧ x ∈ perChannel rs i := by
  simp only [pairs, List.mem_flatMap, List.mem_map, List.mem_range, Prod.mk.injEq]
  constructor
  · rintro ⟨j, h, y, hy, rfl, rfl⟩
    exact ⟨h, hy⟩
  rintro ⟨hi, hx⟩
  exact ⟨i, hi, x, hx, rfl, rfl⟩

/-- The signed int8 immediately after the first single-round RESCALE. -/
def single (r : Literal) (x : Int) := clip (-128) 127 (applyScale32 x r.m r.s - 128)

theorem classified {rs : List Literal} (ok : (List.range 32).all (Lookup.check rs) = true)
    {r : Literal} (src : Graph.Tensor) (p : Graph.Point) (hp : layer.out.has p)
    (hr : rs[p.channel]? = some r) :
    let x := acc r src p
    (p.channel, x) ∈ pairs rs ↔ single r x ≠ mixed r x := by
  have hi : p.channel < 32 := hp.2.2
  obtain ⟨r', c, b, hr', hc, hb, fit⟩ := Lookup.checked ok hi
  rw [hr] at hr'
  cases hr'
  let x := acc r src p
  obtain ⟨lo, high, le, ge⟩ := band fit src p
  have cal := every_channel (List.mem_of_getElem? hc)
  obtain ⟨b', hb', rep⟩ := Binary32.lookup hc
  rw [hb] at hb'
  cases hb'
  obtain ⟨_, _, _, _, cell, hm, hs, _⟩ := fit
  have code : single r x = candidate c x - (128 : Int) := by
    rw [single, hm, hs, candidate]
    unfold clip
    omega
  have fp : mixed r x = corrected c x - 128 := by
    rw [Binary32.corrected_output cal rep lo high, mixed, unit_eq, Lookup.cast,
        decimal_eq cell, Binary32.output]
    dsimp only [x]
    unfold clip
    omega
  have dir : x < 1073741824 := by omega
  dsimp only
  rw [mem_pairs, perChannel, hr, hc]
  dsimp only [x] at code fp
  simp only [mem_gaps cal lo dir, hi, le, ge, true_and, code, fp]
  omega

def Reachable (rs : List Literal) (key : Key) : Prop :=
  ∃ (src : Graph.Tensor) (p : Graph.Point) (r : Literal), layer.out.has p ∧
    rs[p.channel]? = some r ∧ (p.channel, acc r src p) = key ∧
    single r (acc r src p) ≠ mixed r (acc r src p)

theorem complete {rs : List Literal} (ok : (List.range 32).all (Lookup.check rs) = true)
    {key : Key} (h : Reachable rs key) : key ∈ pairs rs := by
  obtain ⟨src, p, r, hp, hr, rfl, diff⟩ := h
  exact (classified ok src p hp hr).mpr diff

/-- A legal 224×224×3 tensor. Embed one HWI patch every fourth row
    in the first three columns, with all other bytes at the zero point. -/
def probe (patches : List (List Int)) : Graph.Tensor := fun p =>
  let offset := 9 * (p.y % 4) + 3 * p.x + p.channel
  let block := patches[p.y / 4]?.getD []
  let byte := if p.x < 3 ∧ p.y % 4 < 3 then block[offset]?.getD (-1) else -1
  Graph.store byte

def atKey (rs : List Literal) (patches : List (List Int)) (kv : Key × Nat) : Bool :=
  let p : Graph.Point := ⟨2 * kv.2, 0, kv.1.1⟩
  match rs[p.channel]? with
  | none => false
  | some r => decide (layer.out.has p ∧ acc r (probe patches) p = kv.1.2)

/-- A single tensor realizes the entire list. -/
theorem witnesses {rs : List Literal} {patches : List (List Int)} {keys : List Key}
    (ok : (List.range 32).all (Lookup.check rs) = true)
    (eq : pairs rs = keys) (h : keys.zipIdx.all (atKey rs patches) = true)
    {key : Key} (hm : key ∈ keys) :
    ∃ (p : Graph.Point) (r : Literal), layer.out.has p ∧ rs[p.channel]? = some r ∧
      (p.channel, acc r (probe patches) p) = key ∧
      single r key.2 ≠ mixed r key.2 := by
  obtain ⟨k, hk⟩ := List.mem_iff_getElem?.mp hm
  have got := List.all_eq_true.mp h (key, k) (List.mem_zipIdx_iff_getElem?.mpr hk)
  let p : Graph.Point := ⟨2*k, 0, key.1⟩
  unfold atKey at got
  dsimp only at got
  cases hr : rs[p.channel]? with
  | none => simp [p] at hr; simp [hr] at got
  | some r =>
    change rs[key.1]? = some r at hr
    simp only [hr, decide_eq_true_eq] at got
    have hp : layer.out.has p := got.1
    have accEq : acc r (probe patches) p = key.2 := got.2
    have zz : (p.channel, acc r (probe patches) p) = key := by rw [accEq]
    refine ⟨p, r, hp, hr, zz, ?_⟩
    rw [← accEq]
    apply (classified ok (probe patches) p hp hr).mp
    rw [eq, zz]
    exact hm

theorem exact_set {rs : List Literal} {patches : List (List Int)} {keys : List Key}
    (ok : (List.range 32).all (Lookup.check rs) = true)
    (eq : pairs rs = keys) (h : keys.zipIdx.all (atKey rs patches) = true)
    (key : Key) : Reachable rs key ↔ key ∈ keys := by
  constructor
  · intro reach; rw [← eq]; exact complete ok reach
  intro hm
  obtain ⟨p, r, hp, hr, he, hd⟩ := witnesses ok eq h hm
  refine ⟨probe patches, p, r, hp, hr, he, ?_⟩
  rw [← he] at hd
  exact hd

end MobileNet.ImageNetV2.Disagreements
