import Disagreements

/-!
PRO-INT specialization of the dense repair at a cut with few reachable
discrepancies per channel. Two broadcast comparators, a disjunction, an
addition and one selection replace both gathers. Test values are literal
int32 accumulators. 2^30, outside the input range, denotes an unused slot.
-/

namespace MobileNet.ImageNetV2.Sparse

open Quantization Quantization.Lite
open Threshold Lookup Disagreements

structure Entry where
  a : Int
  b : Int
  delta : Int

def hit (e : Entry) (x : Int) : Prop := x = e.a ∨ x = e.b

instance (e : Entry) (x : Int) : Decidable (hit e x) := by unfold hit; infer_instance

def codes (e : Entry) (r : Literal) (x : Int) : Int :=
  if hit e x then base r x + e.delta else base r x

def output (e : Entry) (r : Literal) (x : Int) : Int :=
  clip (-128) 127 (unit (codes e r x) - 128)

/-- Check soundness of the slots and completeness for every key, including
    the correction direction. Sentinel slots can never match a legal dot. -/
def agrees (keys : List Key) (i : Nat) (e : Entry) (r : Literal) (c : Channel) : Bool :=
  decide (-1 ≤ e.delta ∧ e.delta ≤ 1 ∧
    (e.a = 1073741824 ∨ (i, e.a) ∈ keys) ∧ (e.b = 1073741824 ∨ (i, e.b) ∈ keys)) &&
  keys.all fun k => decide (k.1 = i → hit e k.2 ∧
    single r k.2 + e.delta = corrected c k.2 - 128)

def check (rs : List Literal) (keys : List Key) (table : List Entry) (i : Nat) : Bool :=
  match table[i]?, rs[i]?, channels[i]? with
  | some e, some r, some c => agrees keys i e r c
  | _, _, _ => false

theorem lookup {table : List Entry} {rs : List Literal} {keys : List Key}
    (h : (List.range 32).all (check rs keys table) = true)
    {i : Nat} (hi : i < 32) {r : Literal} {c : Channel}
    (hr : rs[i]? = some r) (hc : channels[i]? = some c) :
    ∃ e, table[i]? = some e ∧ agrees keys i e r c = true := by
  have ok := List.all_eq_true.mp h i (List.mem_range.mpr hi)
  unfold check at ok
  rw [hr, hc] at ok
  cases he : table[i]? with
  | none => simp [he] at ok
  | some e =>
    rw [he] at ok
    exact ⟨e, rfl, ok⟩

theorem test {keys : List Key} {e : Entry} {r : Literal} {c : Channel}
    {i : Nat} (h : agrees keys i e r c = true) {x : Int} (hi : x < 1073741824) :
    -1 ≤ e.delta ∧ e.delta ≤ 1 ∧
    (hit e x ↔ (i, x) ∈ keys) ∧
    (hit e x → single r x + e.delta = corrected c x - 128) := by
  simp only [agrees, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true] at h
  obtain ⟨⟨dl, dh, okA, okB⟩, complete⟩ := h
  have sound : hit e x → (i, x) ∈ keys := by
    rintro (rfl | rfl)
    · exact okA.resolve_left (by omega)
    · exact okB.resolve_left (by omega)
  exact ⟨dl, dh, ⟨sound, fun hm => (complete (i,x) hm rfl).1⟩,
    fun hh => (complete (i,x) (sound hh) rfl).2⟩

structure Correct (e : Entry) (r : Literal) (x : Int) : Prop where
  addition : -1 ≤ base r x + e.delta ∧ base r x + e.delta ≤ 256
  last : Valid32 (codes e r x) 1073741824 30
  exactHit : hit e x ↔ single r x ≠ mixed r x
  same : output e r x = mixed r x

theorem refine_codes {keys : List Key} {e : Entry} {r : Literal} {c : Channel}
    {i b : Nat} (h : agrees keys i e r c = true) (hr : Fits r i c b)
    (hc : channels[i]? = some c) (hb : Binary32.bits[i]? = some b)
    {x : Int} (lo : -1073741824 ≤ x) (hi : x ≤ 16777216)
    (diff : (i,x) ∈ keys ↔ single r x ≠ mixed r x) :
    Correct e r x := by
  obtain ⟨dl, dh, iff, direction⟩ := test h (show x < 1073741824 by omega)
  have detector := iff.trans diff
  have original : base r x = single r x + 128 := by rw [base, unit_eq, single]
  have bounds : -128 ≤ single r x ∧ single r x ≤ 127 := clip_bounds (by decide) _
  have result : -128 ≤ mixed r x ∧ mixed r x ≤ 127 := clip_bounds (by decide) _
  have add : -1 ≤ base r x + e.delta ∧ base r x + e.delta ≤ 256 := by omega
  have exact : codes e r x = mixed r x + 128 := by
    rw [codes, original]
    split
    · rename_i yes
      obtain ⟨b', he, rep⟩ := Binary32.lookup hc
      rw [hb] at he
      cases he
      have cell := hr.2.2.2.2.1
      have delta := direction yes
      rw [Binary32.corrected_output (every_channel (List.mem_of_getElem? hc)) rep lo hi] at delta
      rw [mixed, unit_eq, Lookup.cast, decimal_eq cell]
      unfold Binary32.output clip at delta
      dsimp only at delta
      unfold clip
      omega
    · rename_i no
      have := mt detector.mpr no
      omega
  refine ⟨add, unit_valid (by omega) (by omega), detector, ?_⟩
  rw [output, unit_eq, exact, Int.add_sub_cancel]
  exact clip_eq_self result.1 result.2

theorem pointwise {rs : List Literal} {keys : List Key} {table : List Entry}
    (ok : (List.range 32).all (Lookup.check rs) = true) (eq : pairs rs = keys)
    (covered : (List.range 32).all (check rs keys table) = true)
    (src : Graph.Tensor) (p : Graph.Point) (hp : layer.out.has p) :
    ∃ e r, table[p.channel]? = some e ∧ rs[p.channel]? = some r ∧
    Correct e r (acc r src p) := by
  have hi : p.channel < 32 := hp.2.2
  obtain ⟨r, c, b, hr, hc, hb, fit⟩ := Lookup.checked ok hi
  obtain ⟨e, he, entry⟩ := lookup covered hi hr hc
  obtain ⟨lo, high, _⟩ := band fit src p
  have label := classified ok src p hp hr
  dsimp only at label
  rw [eq] at label
  exact ⟨e, r, he, hr, refine_codes entry fit hc hb lo high label⟩

/-- Both tensor views use the same default outside the declared port.
    The mixed arithmetic skips invalid taps. The sparse graph pads them. -/
def tensor (rs : List Literal) (table : Option (List Entry)) (src : Graph.Tensor) :
    Graph.Tensor := fun p =>
  if layer.out.has p then
    match rs[p.channel]? with
    | none => Graph.store 0
    | some r =>
      match table with
      | none => Graph.store (mixed r
          (Linear.reference (params r) (Graph.skip (window r src p))))
      | some entries =>
        match entries[p.channel]? with
        | none => Graph.store 0
        | some e => Graph.store (output e r (acc r src p))
  else Graph.store 0

theorem activation {rs : List Literal} {keys : List Key} {table : List Entry}
    (ok : (List.range 32).all (Lookup.check rs) = true) (eq : pairs rs = keys)
    (covered : (List.range 32).all (check rs keys table) = true)
    (src : Graph.Tensor) : tensor rs (some table) src = tensor rs none src := by
  funext p
  by_cases hp : layer.out.has p
  · obtain ⟨e, r, he, hr, proof⟩ := pointwise ok eq covered src p hp
    simp only [tensor, hp, ite_true, hr, he, proof.same, Graph.skip_eq_pad]
    rfl
  simp only [tensor, hp, ite_false]

end MobileNet.ImageNetV2.Sparse
