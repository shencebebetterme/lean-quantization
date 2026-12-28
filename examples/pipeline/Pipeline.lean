import Arrow.View
import SafeTensors.File
import StableHLO.Check
import Quantization.RvvPipeline

/-!
A cross-library proof for an int8 deployment path.

Start with an accepted Safetensors inspection and the corresponding payload.
An Arrow view exposes the tensor as a flat column, then a chain of slices
selects the input to a static tensor program. Show that a verified layout
rewrite followed by corrected requantization gives the same result as
materializing, applying the original layout and rounding to nearest even.
-/

namespace Deployment

/-- We use the payload buffer after the prefix and padded JSON header.
    The caller is responsible for supplying bytes from the same file. -/
structure Source where
  inspection : SafeTensors.Inspection
  payload : ByteArray
  length : payload.size = inspection.dataBytes
  tensor : SafeTensors.Tensor
  member : tensor ∈ inspection.tensors
  int8 : tensor.dtype = .I8

namespace Source

def extent (f : Source) : Arrow.Window :=
  ⟨f.tensor.lo, f.tensor.shape.prod⟩

theorem extent_end (f : Source) : f.extent.stop = f.tensor.hi := by
  have ex := f.inspection.layout.sized f.tensor f.member
  have sz := ex.size
  have ord := ex.ordered
  simp only [SafeTensors.Tensor.byteCount, SafeTensors.Tensor.bitCount,
    f.int8, SafeTensors.DType.bits] at sz
  simp only [extent, Arrow.Window.stop]
  omega

theorem bounded (f : Source) : f.extent.stop ≤ f.payload.size := by
  rw [f.extent_end, f.length]
  exact (f.inspection.layout.bounds f.tensor f.member).2

def view (f : Source) : Arrow.View :=
  ⟨.integer none .w8 true f.payload, f.extent⟩

/-- No copy, alignment adjustment or second scan of the payload is needed
    for the flat column. Every stored byte corresponds to one signed slot. -/
theorem accepted (f : Source) : ∃ c, f.view.check = .ok c := by
  apply (Arrow.View.accepted_iff _).mpr
  simp [view, Arrow.Column.WellFormed, Arrow.Bitmap.Covers, Arrow.WordWidth.bytes, f.bounded]

def selected (f : Source) (plan : Arrow.Plan) := plan.window f.extent

/-- The reference starts from a full list of bytes. -/
def materialized (f : Source) (plan : Arrow.Plan) : List UInt8 :=
  plan.logical ((f.payload.data.toList.drop f.tensor.lo).take f.tensor.shape.prod)

theorem selected_eq (f : Source) (plan : Arrow.Plan) :
    (f.selected plan).collect (Arrow.Window.byte f.payload) = f.materialized plan := by
  rw [selected, Arrow.Plan.collect, Arrow.Window.collect_bytes _ _ f.bounded]
  rfl

/-- The signed Arrow reader agrees with the two's-complement byte used
    by the vector lane model. -/
theorem signed_value (a : ByteArray) (i : Nat) :
    Arrow.WordWidth.w8.value true a i = (Arrow.Window.byte a i).toBitVec.toInt := by
  simp only [Arrow.WordWidth.value, Arrow.WordWidth.signBit, Arrow.WordWidth.bytes,
    Nat.mul_one, Arrow.loadLE, Nat.mul_zero, Nat.add_zero, Bool.true_and,
    decide_eq_true_eq, BitVec.toInt_eq_toNat_cond, UInt8.toNat_toBitVec]
  split <;> split <;> omega

theorem decode_eq (f : Source) {c : Arrow.Checked} (ok : f.view.check = .ok c)
    (plan : Arrow.Plan) :
    (c.slice plan).decode =
      (f.materialized plan).map (fun b => Arrow.Cell.integer b.toBitVec.toInt) := by
  rw [(Arrow.View.check_slice_decode ok plan).2.2, ← f.selected_eq]
  rw [selected]
  simp only [view, Arrow.Column.logical, Arrow.Bitmap.valid, ite_true, signed_value]
  rw [← Arrow.Plan.collect]
  simp only [Arrow.Window.collect, List.map_map, Function.comp_def]

open StableHLO
variable {s t : Shape}

def fromList (f : Source) (plan : Arrow.Plan) (s : Shape) : Tensor s (BitVec 8) :=
  fun i => ((f.materialized plan)[i.encode.val]?.getD 0).toBitVec

def fromView (f : Source) (plan : Arrow.Plan) (s : Shape) : Tensor s (BitVec 8) :=
  fun i => BitVec.ofInt 8 (Arrow.WordWidth.w8.value true f.payload
    ((f.selected plan).offset + i.encode.val))

/-- A shape mismatch is a failed precondition. For a valid input shape
    every coordinate denotes an in-bounds byte in the original payload. -/
theorem address (f : Source) (plan : Arrow.Plan) (fit : s.prod = (f.selected plan).length)
    (i : Index s) :
    f.tensor.lo ≤ (f.selected plan).offset + i.encode.val ∧
    (f.selected plan).offset + i.encode.val < f.tensor.hi ∧
    (f.selected plan).offset + i.encode.val < f.payload.size := by
  have hi := i.encode.isLt
  have hl : f.tensor.lo ≤ (f.selected plan).offset := (Arrow.Plan.inside plan f.extent).1
  have hu : (f.selected plan).stop ≤ f.extent.stop := (Arrow.Plan.inside plan f.extent).2
  rw [f.extent_end, Arrow.Window.stop] at hu
  have hb := f.bounded
  rw [f.extent_end] at hb
  omega

theorem input_eq (f : Source) (plan : Arrow.Plan) (fit : s.prod = (f.selected plan).length) :
    f.fromView plan s = f.fromList plan s := by
  funext i
  have hi : i.encode.val < ((f.selected plan).collect (Arrow.Window.byte f.payload)).length := by
    rw [Arrow.Window.length_collect, ← fit]
    exact i.encode.isLt
  rw [fromView, fromList, ← f.selected_eq, List.getElem?_eq_getElem hi,
    Arrow.Window.getElem_collect, signed_value]
  exact BitVec.ofInt_toInt

open Quantization

/-- Baseline semantics, including a materialized logical slice. -/
def baseline (f : Source) (plan : Arrow.Plan) (before : Path s t)
    (params : Index t → Params) : Tensor t Int :=
  fun j => (params j).onnx ((before.run (f.fromList plan s)) j).toInt

/-- A direct buffer view, a different index program and a fixed-width lane. -/
def optimized (f : Source) (plan : Arrow.Plan) (after : Path s t)
    (params : Index t → Params) : Tensor t Int :=
  fun j => (RvvPipeline.lane (params j) .repaired ((after.run (f.fromView plan s)) j)).1.toInt

private theorem lane_value {p : Params} (h : p.Legal) (b : BitVec 8) :
    (RvvPipeline.lane p .repaired b).1.toInt = p.onnx b.toInt := by
  rw [RvvPipeline.lane_eq h]
  have bound := clip_bounds (by decide : (-128 : Int) ≤ 127)
    (RvvPipeline.target .repaired (p.product b.toInt) p.s + p.oz)
  change (BitVec.ofInt 8 (p.onnx b.toInt)).toInt = p.onnx b.toInt
  apply BitVec.toInt_ofInt_eq_self (by decide) bound.1
  exact Int.lt_of_le_of_lt bound.2 (by decide)

/-- For all accepted I8 tensor layouts, in-bounds input shapes, successful
    layout decisions, and legal output-position parameters, skipping slice
    materialization and using the repaired path preserves every output byte. -/
theorem deployment (f : Source) (plan : Arrow.Plan)
    (fit : s.prod = (f.selected plan).length)
    (before after : Path s t) (limit : Nat) (method : Method)
    (ok : before.check after limit = .equivalent method)
    (params : Index t → Params) (legal : ∀ j, (params j).Legal) :
    f.optimized plan after params = f.baseline plan before params := by
  funext j
  rw [optimized, baseline, lane_value (legal j), f.input_eq plan fit,
      Path.check_equivalent _ _ _ _ ok]


def direct (f : Source) (plan : Arrow.Plan) (after : Path s t)
    (params : Index t → Params) : Tensor t Int :=
  fun j => (params j).tosa ((after.run (f.fromView plan s)) j).toInt

/-- If the correction is omitted, report the exact original payload address
    and test its signed value against the corresponding channel's witnesses.
    This works even when a broadcast reuses one address for many outputs. -/
theorem trace_mismatch (f : Source) (plan : Arrow.Plan)
    (fit : s.prod = (f.selected plan).length)
    (before after : Path s t) (limit : Nat) (method : Method)
    (ok : before.check after limit = .equivalent method)
    (params : Index t → Params) (j : Index t) :
    let i := after.pull j
    let a := (f.selected plan).offset + i.encode.val
    ∃ h : a < f.payload.size, f.tensor.owns a ∧
      (f.baseline plan before params j ≠ f.direct plan after params j ↔
        (f.payload[a]'h).toBitVec.toInt ∈ (params j).mismatches) := by
  have ⟨lo, hi, bound⟩ := f.address plan fit (after.pull j)
  refine ⟨bound, ⟨lo, hi⟩, ?_⟩
  rw [baseline, direct, ← f.input_eq plan fit, Path.check_equivalent _ _ _ _ ok]
  simp only [Path.run, fromView, signed_value, Arrow.Window.byte_in_bounds _ _ bound,
    BitVec.ofInt_toInt, Params.mem_mismatches]
  apply (and_iff_right _).symm
  suffices ∀ b : BitVec 8, Int8Value b.toInt from this _
  intro b
  have h₁ := BitVec.le_toInt b
  have h₂ := BitVec.toInt_lt (x := b)
  unfold Int8Value
  omega

end Source
end Deployment

#print axioms Deployment.Source.accepted
#print axioms Deployment.Source.decode_eq
#print axioms Deployment.Source.address
#print axioms Deployment.Source.deployment
#print axioms Deployment.Source.trace_mismatch
