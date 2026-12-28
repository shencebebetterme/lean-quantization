import Quantization.LiteConv

/-!
# Signed square NHWC feature maps at batch size one

Extract the actual receptive field at any output coordinate for regular and
depthwise (multiplier one) convolutions. The source skips out-of-bounds
multiplications. TOSA pads with the input zero point. The optional blocked
implementation can repartition and reorder the paired inputs and weights.
-/

namespace Quantization.Lite.Graph

open Linear

abbrev Byte := {x : Int // Code.s8.contains x}

def store (x : Int) : Byte := ⟨clip (-128) 127 x, clip_bounds (by decide) x⟩

theorem store_exact (b : Byte) : store b.val = b :=
  Subtype.ext (clip_eq_self b.property.1 b.property.2)

/-- Shapes exclude the implicit batch dimension. The slot is the original
    tensor ID. The zero point travels with the shape across graph edges. -/
structure Port where
  slot : Nat
  side : Nat
  channels : Nat
  zero : Int
  deriving Repr, DecidableEq

def Port.Valid (p : Port) : Prop :=
  0 < p.side ∧ 0 < p.channels ∧ Code.s8.contains p.zero

instance (p : Port) : Decidable p.Valid := by unfold Port.Valid; infer_instance

structure Point where
  y : Nat
  x : Nat
  channel : Nat
  deriving Repr, DecidableEq

def Port.has (p : Port) (i : Point) : Prop :=
  i.y < p.side ∧ i.x < p.side ∧ i.channel < p.channels

instance (p : Port) (i : Point) : Decidable (p.has i) := by unfold Port.has; infer_instance

abbrev Tensor := Point → Byte
abbrev Memory := Nat → Tensor

/-- SAME padding, square kernels, unit dilation, equal strides on both axes. -/
structure Filter where
  input : Port
  dst : Nat
  side : Nat
  stride : Nat
  depthwise : Bool
  conv : Conv
  deriving Repr

def Filter.out (f : Filter) : Port :=
  ⟨f.dst, (f.input.side + f.stride - 1) / f.stride, f.conv.channels, f.conv.oz⟩

def Filter.Valid (f : Filter) : Prop :=
  f.conv.Safe ∧ f.input.Valid ∧ f.input.zero = f.conv.iz ∧
  0 < f.side ∧ 0 < f.stride ∧
  f.conv.k = f.side * f.side * (if f.depthwise then 1 else f.input.channels) ∧
  (f.depthwise = true → f.conv.channels = f.input.channels)

instance (f : Filter) : Decidable f.Valid := by unfold Filter.Valid; infer_instance

/-- Top and left padding. An odd extra pixel goes on the bottom and right. -/
def Filter.leadingPad (f : Filter) : Nat :=
  ((f.out.side - 1) * f.stride + f.side - f.input.side) / 2

/-- HWI within one output filter, or just HW for depthwise with multiplier one. -/
def Filter.load (f : Filter) (src : Tensor) (i : Point) (lane : Nat) : Option Byte :=
  let k := if f.depthwise then lane else lane / f.input.channels
  let c := if f.depthwise then i.channel else lane % f.input.channels
  let y := i.y * f.stride + k / f.side
  let x := i.x * f.stride + k % f.side
  let p : Point := ⟨y - f.leadingPad, x - f.leadingPad, c⟩
  if f.leadingPad ≤ y ∧ f.leadingPad ≤ x ∧ f.input.has p then some (src p) else none

structure Channel where
  weight : Nat → Byte
  bias : Int
  scale : Scale

def Channel.Fits (ch : Channel) (c : Conv) : Prop :=
  c.biasLo ≤ ch.bias ∧ ch.bias ≤ c.biasHi ∧ ch.scale.Valid

/-- The same learned parameters are used by every implementation. The
    output tensor ID distinguishes filters with identical geometry. -/
abbrev Parameters := Filter → Nat → Channel

abbrev Sample := Option Byte × Byte

def Filter.window (f : Filter) (ch : Channel) (src : Tensor) (i : Point) : List Sample :=
  (List.range f.conv.k).map fun j => (f.load src i j, ch.weight j)

def skip (xs : List Sample) : List Lane :=
  xs.filterMap fun (p, w) => p.map fun b => (b.val, w.val)

def pad (z : Int) (xs : List Sample) : List Lane :=
  xs.map fun (p, w) => ((p.map Subtype.val).getD z, w.val)

/-- Inserting zero-point codes has no effect even with asymmetric inputs. -/
theorem skip_eq_pad (p : Params) (xs : List Sample) :
    reference p (skip xs) = reference p (pad p.az xs) := by
  suffices dot p (skip xs) = dot p (pad p.az xs) by rw [reference, reference, this]
  induction xs with
  | nil => rfl
  | cons a xs ih =>
    obtain ⟨v, w⟩ := a
    cases v <;> simp [skip, pad, dot] at ih ⊢ <;> exact ih

theorem pad_typed {c : Conv} (h : c.Safe) (bias : Int) (xs : List Sample) :
    Typed (c.params bias) (pad c.iz xs) := by
  have hz : Code.s8.contains c.iz := ⟨h.1.2.2.1.1, h.1.2.2.1.2.2⟩
  intro u hu
  obtain ⟨⟨v,w⟩, _, rfl⟩ := List.mem_map.mp hu
  refine ⟨?_, w.property⟩
  cases v with
  | none => exact hz
  | some b => exact b.property

/-- Tiling can vary by operator and output coordinate. -/
structure Schedule where
  arrange : Filter → Point → List Lane → List (List Lane)
  paired : ∀ f i xs, (arrange f i xs).flatten.Perm xs

inductive Backend
  | source
  | tosa (target : Target) (schedule : Option Schedule := none)

def Filter.eval (f : Filter) (model : Parameters) (backend : Backend)
    (mem : Memory) (i : Point) : Int :=
  let ch := model f i.channel
  let xs := f.window ch (mem f.input.slot) i
  match backend with
  | .source => f.conv.eval (skip xs) ch.bias ch.scale
  | .tosa t none => f.conv.lower t (pad f.conv.iz xs) ch.bias ch.scale
  | .tosa t (some s) =>
    f.conv.blocked t (s.arrange f i (pad f.conv.iz xs)) ch.bias ch.scale

theorem Filter.correct {f : Filter} (h : f.Valid) {model : Parameters} {i : Point}
    (hc : (model f i.channel).Fits f.conv) (mem : Memory) (t : Target) (s : Option Schedule) :
    f.eval model (.tosa t s) mem i = f.eval model .source mem i := by
  let ch := model f i.channel
  let xs := f.window ch (mem f.input.slot) i
  have hn : (pad f.conv.iz xs).length = f.conv.k := by
    simp only [pad, xs, window, List.length_map, List.length_range]
  have agree := h.1.correct (pad_typed h.1 ch.bias xs) hn ⟨hc.1, hc.2.1⟩ hc.2.2
  have hp : f.conv.eval (skip xs) ch.bias ch.scale =
      f.conv.eval (pad f.conv.iz xs) ch.bias ch.scale := by
    unfold Conv.eval
    rw [skip_eq_pad]
    rfl
  cases s with
  | none => exact (agree.same t).trans hp.symm
  | some sched => exact (agree.tiled t _ (sched.paired f i _)).trans hp.symm

end Quantization.Lite.Graph
