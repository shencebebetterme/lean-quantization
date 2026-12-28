import Quantization.LiteOps

/-!
Pointwise translation of signed, per-channel LiteRT convolutions to
TOSA. Specialize the linear kernel to a receptive field paired with the
weights of one output channel. A single bias interval covers a layer.
-/

namespace Quantization.Lite

open Linear

/-- A regular or depthwise convolution with symmetric signed weights.
    `k` is the reduction size *per output*, including padding lanes. -/
structure Conv where
  k : Nat
  channels : Nat
  iz : Int
  oz : Int
  biasLo : Int
  biasHi : Int
  deriving Repr

namespace Conv

def shape (c : Conv) : Shape :=
  ⟨.s8, .s8, c.k, c.channels, ⟨c.iz, c.iz⟩, ⟨0, 0⟩, ⟨c.biasLo, c.biasHi⟩⟩

def params (c : Conv) (bias : Int) : Linear.Params := ⟨.s8, .s8, c.iz, 0, bias⟩

/-- Alongside the i32 checks, reserve one headroom bit at the
    accumulation boundary for the portable pair of rescales. -/
def Safe (c : Conv) : Prop :=
  c.shape.Safe ∧ Code.s8.contains c.oz ∧
  -1073741824 ≤ c.biasLo - c.shape.limit ∧ c.biasHi + c.shape.limit < 1073741824

instance (c : Conv) : Decidable c.Safe := by unfold Safe; infer_instance

def accepts (cs : List Conv) : Bool := cs.all fun c => decide c.Safe

theorem accepts_iff (cs : List Conv) : accepts cs = true ↔ ∀ c ∈ cs, c.Safe := by
  simp only [accepts, List.all_eq_true, decide_eq_true_eq]

/-- The source lane. Padded activations are encoded with `iz`. -/
def eval (c : Conv) (xs : List Lane) (bias : Int) (q : Scale) : Int :=
  q.eval (reference (c.params bias) xs) c.oz (-128) 127

/-- Both TOSA variants start at the signed int32 convolution result. -/
def lower (c : Conv) (t : Target) (xs : List Lane) (bias : Int) (q : Scale) : Int :=
  q.lower t (reference (c.params bias) xs) c.oz (-128) 127

/-- The same result after a blocked i32 implementation of the convolution.
    The linear kernel folds the input zero point into a prepacked bias. -/
def blocked (c : Conv) (t : Target) (blocks : List (List Lane)) (bias : Int)
    (q : Scale) : Int :=
  let p := c.params bias
  let v := (kernel p blocks (w32 (centeredCol p blocks.flatten))).toInt
  q.lower t v c.oz (-128) 127

structure Agreement (c : Conv) (xs : List Lane) (bias : Int) (q : Scale) : Prop where
  partials : AllPartials (c.params bias) xs
  legal : Legal (reference (c.params bias) xs) q
  same : ∀ t, c.lower t xs bias q = c.eval xs bias q
  tiled : ∀ t blocks, blocks.flatten.Perm xs → c.blocked t blocks bias q = c.eval xs bias q

/-- Data-independent. Every paired reordering and tiling preserves the
    activated int8 result on either profile. Neither sampling nor the
    sign distribution of this particular receptive field is required. -/
theorem Safe.correct {c : Conv} (h : c.Safe) {xs : List Lane} {bias : Int} {q : Scale}
    (ht : Typed (c.params bias) xs) (hn : xs.length = c.k)
    (hb : c.biasLo ≤ bias ∧ bias ≤ c.biasHi) (hq : q.Valid) :
    c.Agreement xs bias q := by
  let p := c.params bias
  have hc : c.shape.covers p := ⟨rfl, rfl, ⟨Int.le_refl _, Int.le_refl _⟩,
    ⟨Int.le_refl _, Int.le_refl _⟩, hb⟩
  have length : xs.length ≤ c.shape.k := Nat.le_of_eq hn
  have ha : (dot p xs).natAbs ≤ c.shape.limit := by
    rw [Shape.limit, Nat.mul_assoc]
    exact sum_bound _ length fun u hu =>
      mul_bound ((ht u hu).1.span_center hc.2.2.1) ((ht u hu).2.span_center hc.2.2.2.1)
  have hr : InRange (reference p xs) := by
    obtain ⟨_, _, hl, hh⟩ := h
    change -1073741824 ≤ dot p xs + bias ∧ dot p xs + bias < 1073741824
    omega
  have legal := hq.legal hr
  refine ⟨h.1.partials hc ht length, legal, fun t => legal.correct t _ _ _, ?_⟩
  intro t blocks hp
  have colEq : centeredCol p blocks.flatten = centeredCol p xs := by
    rw [centeredCol_eq, centeredCol_eq]
    exact sum_perm (hp.map _)
  have exactKernel := (h.1.correct hc ht length hp).2
  unfold blocked eval
  dsimp only
  rw [colEq, exactKernel]
  exact legal.correct t _ _ _

end Conv
end Quantization.Lite
