import Quantization.QAxis.Layout
import Quantization.QAxis.Quantizer

/-!
A bounded ONNX per-axis signed INT8 Q → DQ rewrite. Inputs, scales and DQ
outputs use units of 1/16. Each side has its own quantizer and its own
measured bytes and DQ values. We check each side against its own graph,
then derive equality from the axis permutation and parameter lists.
-/
namespace Quantization.QAxis

structure Plan where
  layout : Layout
  source : Quantizer
  target : Quantizer

namespace Plan

def sourceDim (p : Plan) := p.source.dim p.layout.shape.length
def targetDim (p : Plan) := p.target.dim p.layout.output.length

def sourceLane (p : Plan) (j : Nat) :=
  unpack p.layout.shape (p.layout.read j) p.sourceDim

def targetLane (p : Plan) (j : Nat) := unpack p.layout.output j p.targetDim

/-- Index the original QDQ output in input order, then transpose. -/
def before (p : Plan) (x : Nat → Int) (j : Nat) : Word :=
  p.source.apply (p.sourceLane j) (x (p.layout.read j))

/-- Transpose the data, then index the destination per-axis coefficients. -/
def after (p : Plan) (x : Nat → Int) (j : Nat) : Word :=
  p.target.apply (p.targetLane j) (x (p.layout.read j))

def legal (p : Plan) : Bool :=
  let ds := p.layout.shape
  decide (2 ≤ ds.length ∧ ds.length ≤ 6 ∧ 0 < ds.prod ∧ ds.prod ≤ 64) &&
  decide p.layout.Valid && p.source.legal ds && p.target.legal p.layout.output

/-- Neither tensor outputs nor their equality are inputs to this check. -/
def aligned (p : Plan) : Bool :=
  decide (p.layout.perm[p.targetDim]? = some p.sourceDim) &&
  decide (p.source.steps = p.target.steps) && decide (p.source.zeros = p.target.zeros)

variable {p : Plan} {j : Nat}

theorem valid_layout (h : p.legal = true) : p.layout.Valid := by
  simp only [legal, Bool.and_eq_true, decide_eq_true_eq] at h
  exact h.1.1.2

theorem same_lane (h : p.legal = true) (ha : p.aligned = true)
    (hj : j < p.layout.output.prod) : p.sourceLane j = p.targetLane j := by
  simp only [aligned, Bool.and_eq_true, decide_eq_true_eq] at ha
  exact (valid_layout h).channel hj ha.1.1

/-- No input-dependent test is needed for this commutation result. -/
theorem commute (h : p.legal = true) (ha : p.aligned = true)
    (x : Nat → Int) (hj : j < p.layout.output.prod) : p.before x j = p.after x j := by
  have lane := same_lane h ha hj
  simp only [aligned, Bool.and_eq_true, decide_eq_true_eq] at ha
  simp only [before, after, Quantizer.apply, lane, ha.1.2, ha.2]

/-- Count addresses that would use a different per-axis slot. -/
def misrouted (p : Plan) : Nat :=
  (List.range p.layout.output.prod).countP fun j => p.sourceLane j != p.targetLane j

private theorem vector_eq {xs ys : List Int} (d : Int) (h : xs.length = ys.length)
    (eq : ∀ k, k < xs.length → xs.getD k d = ys.getD k d) : xs = ys := by
  apply List.ext_getElem h
  intro i hi hj
  simpa only [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hi,
    List.getElem?_eq_getElem hj, Option.getD_some] using eq i hi

/-- The metadata test is necessary as well as sufficient when channel
    identity and *both* Q and DQ must be preserved on arbitrary inputs. -/
theorem aligned_iff (h : p.legal = true) :
    p.aligned = true ↔
      (∀ j, j < p.layout.output.prod → p.sourceLane j = p.targetLane j) ∧
      (∀ x j, j < p.layout.output.prod → p.before x j = p.after x j) := by
  refine ⟨fun ha => ⟨fun _ hj => same_lane h ha hj, fun x _ hj => commute h ha x hj⟩, ?_⟩
  rintro ⟨lanes, words⟩
  simp only [legal, Bool.and_eq_true, decide_eq_true_eq] at h
  obtain ⟨⟨⟨⟨_, _, hp, _⟩, hl⟩, hs⟩, ht⟩ := h
  have s := Quantizer.metadata hs
  have t := Quantizer.metadata ht
  have multi : 1 < p.layout.shape.getD p.sourceDim 0 := s.size.symm ▸ s.multi
  have hb : p.targetDim < p.layout.perm.length := by
    simpa [Layout.output] using (show p.targetDim < p.layout.output.length from t.inRange)
  have axis : p.layout.perm[p.targetDim]? = some p.sourceDim :=
    (hl.channel_iff hp s.inRange multi hb).mp lanes
  have counts : p.source.steps.length = p.target.steps.length := by
    rw [← s.size, ← t.size]
    change _ = p.layout.output.getD p.targetDim 0
    rw [List.getD_eq_getElem?_getD (l := p.layout.output), Layout.output,
      List.getElem?_map, axis, Option.map_some, Option.getD_some]
    rfl
  have channels (k : Nat) (hk : k < p.source.steps.length) :
      p.source.steps.getD k 1 = p.target.steps.getD k 1 ∧
      p.source.zeros.getD k 0 = p.target.zeros.getD k 0 := by
    have hk' : k < p.target.steps.length := counts ▸ hk
    obtain ⟨j, hj, he⟩ := hl.reaches hp s.inRange (s.size.symm ▸ hk)
    have src : p.sourceLane j = k := he
    have dst : p.targetLane j = k := (lanes j hj).symm.trans src
    apply Quantizer.identifiable (s.positive k hk) (t.positive k hk') (s.byte k hk) (t.byte k hk')
    intro x
    simpa only [before, after, src, dst, Quantizer.apply] using words (fun _ => x) j hj
  simp only [aligned, Bool.and_eq_true, decide_eq_true_eq]
  exact ⟨⟨axis, vector_eq 1 counts fun i hi => (channels i hi).1⟩,
    vector_eq 0 (s.counts.symm.trans (counts.trans t.counts)) fun i hi =>
      (channels i (s.counts.symm ▸ hi)).2⟩

end Plan

/-- Keep each observation independent, even if all three were identical. -/
structure Readings where
  reference : Frame
  disabled : Frame
  enabled : Frame

def Readings.check (ys : Readings) (expected : Frame) : Bool :=
  decide (ys.reference = expected) && decide (ys.disabled = ys.reference) &&
  decide (ys.enabled = ys.reference)

def Readings.Match (ys : Readings) (expected : Frame) : Prop :=
  ys.reference = expected ∧ ys.disabled = expected ∧ ys.enabled = expected

theorem Readings.check_iff {ys : Readings} {expected : Frame} :
    ys.check expected = true ↔ ys.Match expected := by
  simp only [check, Bool.and_eq_true, decide_eq_true_eq]
  constructor
  · exact fun h => ⟨h.1.1, h.1.2.trans h.1.1, h.2.trans h.1.1⟩
  · exact fun h => ⟨⟨h.1, h.2.1.trans h.1.symm⟩, h.2.2.trans h.1.symm⟩

structure Run where
  input : List Int
  source : Readings
  target : Readings

def Run.read (r : Run) (i : Nat) : Int := r.input.getD i 0

/-- Compare one projection (the Q code or DQ value) of the recorded reference frames. -/
def Run.changes (r : Run) (field : Word → Int) : Nat :=
  (r.source.reference.zip r.target.reference).countP fun pair => field pair.1 != field pair.2

def Run.check (r : Run) (p : Plan) : Bool :=
  decide (r.input.length = p.layout.shape.prod) &&
  r.input.all (fun x => decide (-32768 ≤ x ∧ x ≤ 32767)) &&
  r.source.check ((List.range p.layout.output.prod).map (p.before r.read)) &&
  r.target.check ((List.range p.layout.output.prod).map (p.after r.read))

def Run.MatchesSource (r : Run) (p : Plan) : Prop :=
  let expected := (List.range p.layout.output.prod).map (p.before r.read)
  r.input.length = p.layout.shape.prod ∧ (∀ x ∈ r.input, -32768 ≤ x ∧ x ≤ 32767) ∧
    r.source.Match expected ∧ r.target.Match expected

theorem Run.check_iff {r : Run} {p : Plan} (hl : p.legal = true) (ha : p.aligned = true) :
    r.check p = true ↔ r.MatchesSource p := by
  have eq : (List.range p.layout.output.prod).map (p.before r.read) =
      (List.range p.layout.output.prod).map (p.after r.read) := by
    apply List.map_congr_left
    intro j hj
    exact Plan.commute hl ha _ (List.mem_range.mp hj)
  simp only [check, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true, Readings.check_iff,
    MatchesSource, ← eq, and_assoc]

structure Trace where
  plan : Plan
  calibration : Run
  probe : Run

namespace Trace

def measured (t : Trace) : Bool := t.calibration.check t.plan && t.probe.check t.plan

def check (t : Trace) : Bool := t.plan.legal && t.plan.aligned && t.measured

/-- A bijection, channel correspondence, total per-channel accesses and
    equivalence on *any* input in the exact integer model. Separately, all
    six runtime frames for each of the two inputs equal the original model. -/
structure Preserves (t : Trace) : Prop where
  coverage : ∀ i, i < t.plan.layout.shape.prod →
    ∃ j, j < t.plan.layout.output.prod ∧ t.plan.layout.read j = i ∧
      ∀ k, k < t.plan.layout.output.prod → t.plan.layout.read k = i → k = j
  channel : ∀ j, j < t.plan.layout.output.prod →
    t.plan.layout.read j < t.plan.layout.shape.prod ∧ t.plan.sourceLane j = t.plan.targetLane j ∧
    (t.plan.sourceLane j < t.plan.source.steps.length ∧
     t.plan.sourceLane j < t.plan.source.zeros.length) ∧
    (t.plan.targetLane j < t.plan.target.steps.length ∧
     t.plan.targetLane j < t.plan.target.zeros.length)
  commute : ∀ (x : Nat → Int) (j : Nat), j < t.plan.layout.output.prod →
    t.plan.before x j = t.plan.after x j
  observations : t.calibration.MatchesSource t.plan ∧ t.probe.MatchesSource t.plan

theorem sound {t : Trace} (h : t.check = true) : Preserves t := by
  simp only [check, measured, Bool.and_eq_true] at h
  obtain ⟨⟨hl, ha⟩, hm, hp⟩ := h
  have hv := Plan.valid_layout hl
  refine ⟨fun _ hi => hv.coverage hi, ?_, fun x _ hj => Plan.commute hl ha x hj,
    (Run.check_iff hl ha).mp hm, (Run.check_iff hl ha).mp hp⟩
  intro j hj
  have hr := hv.read_lt hj
  have lane := Plan.same_lane hl ha hj
  simp only [Plan.legal, Bool.and_eq_true] at hl
  exact ⟨hr, lane, Quantizer.in_bounds hl.1.2 hr, Quantizer.in_bounds hl.2 hj⟩

/-- For a well-formed graph pair, a refusal rules out precisely this contract.
    Plain output equality on one dataset can still hold. -/
theorem check_iff {t : Trace} (hl : t.plan.legal = true) :
    t.check = true ↔ t.Preserves := by
  refine ⟨sound, fun h => ?_⟩
  have ha := (Plan.aligned_iff hl).mpr ⟨fun j hj => (h.channel j hj).2.1, h.commute⟩
  simp only [check, measured, Bool.and_eq_true]
  exact ⟨⟨hl, ha⟩, (Run.check_iff hl ha).mpr h.observations.1,
    (Run.check_iff hl ha).mpr h.observations.2⟩

end Trace
end Quantization.QAxis
