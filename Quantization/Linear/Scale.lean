import Quantization.Linear.Matrix
import Quantization.Rvv

/-!
# Exact integer output scaling after a matrix product

The caller supplies an exact ratio num/den. There is no premise about
a floating-point implementation returning this mathematical quotient.
-/

namespace Quantization.Linear

structure Scale where
  output : Code
  zero : Int
  num : Int
  den : Int
  multiplier : Int
  shift : Nat

namespace Scale

variable (q : Scale)

def exact (x : Int) : Int :=
  clip q.output.lo q.output.hi (nearestEven (x * q.num) q.den + q.zero)

/-- Match the low shift+1 bits of the actual 64-bit product. -/
def correction (x : Int) : Int :=
  let product := BitVec.ofInt 64 x * BitVec.ofInt 64 q.multiplier
  if maskedLow product (q.shift + 1) = 2^(q.shift-1) then 1 else 0

/-- Wide multiply, positive bias and signed shift. Optional RNE correction
    in the i32 lane, followed by output zero-point addition and saturation. -/
def lane (x : Word) (repair : Bool) : BitVec 8 :=
  let y := (wordScale32 x.toInt q.multiplier q.shift).toInt
  let c := if repair then q.correction x.toInt else 0
  let shifted := w32 y - w32 c + w32 q.zero
  BitVec.ofInt 8 (clip q.output.lo q.output.hi shifted.toInt)

def visible (x : Int) : Prop :=
  let d : Int := 2^q.shift
  let low := x * q.multiplier / d + q.zero
  evenTie (x*q.multiplier) d ∧ q.output.lo ≤ low ∧ low < q.output.hi

def Valid (s : Shape) : Prop :=
  q.output.contains q.zero ∧ 0 < q.num ∧ 0 < q.den ∧ 0 < q.multiplier ∧
  q.den * q.multiplier = (2 : Int)^q.shift * q.num ∧
  Valid32 (s.bias.lo - s.limit) q.multiplier q.shift ∧
  Valid32 (s.bias.hi + s.limit) q.multiplier q.shift

instance (s : Shape) : Decidable (q.Valid s) := by
  unfold Valid
  infer_instance

variable {q : Scale} {s : Shape}

theorem Valid.at_value (h : q.Valid s) {x : Int}
    (hx : s.bias.lo - s.limit ≤ x ∧ x ≤ s.bias.hi + s.limit) :
    Valid32 x q.multiplier q.shift := by
  obtain ⟨_, _, _, _, _, hl, hu⟩ := h
  unfold Valid32 at *
  omega

theorem Valid.ratio (h : q.Valid s) (x : Int) :
    nearestEven (x * q.multiplier) (2^q.shift) = nearestEven (x * q.num) q.den := by
  obtain ⟨_, _, hd, _, he, _⟩ := h
  rw [← nearestEven_scale _ _ hd,
      ← nearestEven_scale (x * q.num) q.den (pow2_pos q.shift),
      Int.mul_left_comm q.den x, he, Int.mul_left_comm _ x q.num, Int.mul_comm q.den]

theorem observe {x : Word} (hz : q.output.contains q.zero)
    (hx : Valid32 x.toInt q.multiplier q.shift) (repair : Bool) :
    q.output.decode (q.lane x repair) =
      clip q.output.lo q.output.hi
        (applyScale32 x.toInt q.multiplier q.shift - (if repair then q.correction x.toInt else 0) +
          q.zero) := by
  have hc : 0 ≤ q.correction x.toInt ∧ q.correction x.toInt ≤ 1 := by
    unfold correction
    dsimp only
    split <;> omega
  have hq : -128 ≤ q.zero ∧ q.zero ≤ 255 := by
    unfold Code.contains at hz
    cases h : q.output <;> rw [h] at hz <;> simp only [Code.lo, Code.hi] at hz <;> omega
  have fits : Fits32 (applyScale32 x.toInt q.multiplier q.shift -
      (if repair then q.correction x.toInt else 0) + q.zero) := by
    have := result_bounds hx
    unfold Fits32
    split <;> omega
  have order : q.output.lo ≤ q.output.hi := by cases q.output <;> decide
  unfold lane
  dsimp only
  rw [wordScale32_exact hx, ← w32_sub, ← BitVec.ofInt_add]
  rw [fits.exact]
  exact q.output.decode_encode (clip_bounds order _)

theorem Valid.result {x : Word} (h : q.Valid s) (hx : Valid32 x.toInt q.multiplier q.shift) :
    q.output.decode (q.lane x true) = q.exact x.toInt ∧
    (q.output.decode (q.lane x false) ≠ q.exact x.toInt ↔ q.visible x.toInt) := by
  have h₁ : 0 < q.shift := by unfold Valid32 at hx; omega
  have h₂ : q.shift ≤ 62 := hx.2.2.2.2.2.1
  rw [observe h.1 hx, observe h.1 hx, applyScale32_eq _ _ h₁, exact, ← h.ratio]
  simp only [ite_true, Bool.false_eq_true, ite_false, Int.sub_zero]
  constructor
  · simp only [correction, ← BitVec.ofInt_mul, ← evenTie_mask _ h₁ h₂]
    rw [← corrected_eq (x.toInt * q.multiplier) (pow2_pos q.shift)]
    rfl
  · rw [ne_comm]
    exact clipped_mismatch_iff _ _ _ _ (pow2_pos q.shift)

/-- End-to-end conditional theorem for one output scale. This holds for
    every column, so different valid scales may be used per column. -/
def Correct (shape : Shape) (profile : Scale) : Prop :=
  ∀ {m : Nat} (A : Matrix m shape.k) (B : Matrix shape.k shape.n)
    (az : Fin m → Int) (bz bias : Fin shape.n → Int),
    (∀ i, shape.az.has (az i)) → (∀ j, shape.bz.has (bz j)) → (∀ j, shape.bias.has (bias j)) →
    ∀ tiles : List (List (Fin shape.k)), tiles.flatten.Perm (List.finRange shape.k) →
    ∀ i j, let y := shape.deploy A B az bz bias tiles i j
           let v := shape.matmul A B az bz bias i j
           profile.output.decode (profile.lane y true) = profile.exact v ∧
           (profile.output.decode (profile.lane y false) ≠ profile.exact v ↔ profile.visible v)

theorem Valid.correct (hs : s.Safe) (h : q.Valid s) : Correct s q := by
  intro m A B az bz bias ha hb hc tiles hp i j
  have hw := (hs.verified A B az bz bias ha hb hc tiles hp i j).2
  have hv := Shape.output_bounds (s := s) ⟨rfl, rfl, ha i, hb j, hc j⟩
    (s.lanes_typed A B az bz bias i j) (by simp [Shape.lanes])
  have hr := h.result (x := s.deploy A B az bz bias tiles i j) (h.at_value (by rw [hw]; exact hv))
  rw [hw] at hr
  exact hr

def Certified (shape : Shape) (profiles : List Scale) : Prop :=
  (profiles.length = 1 ∨ profiles.length = shape.n) ∧
  ∀ profile ∈ profiles, profile.Valid shape ∧ Correct shape profile

theorem certify {qs : List Scale} (hs : s.Safe)
    (hn : qs.length = 1 ∨ qs.length = s.n) (h : qs.all (fun r => decide (r.Valid s)) = true) : Certified s qs := by
  refine ⟨hn, ?_⟩
  intro r hr
  have ok := of_decide_eq_true (List.all_eq_true.mp h r hr)
  exact ⟨ok, ok.correct hs⟩

end Scale
end Quantization.Linear
