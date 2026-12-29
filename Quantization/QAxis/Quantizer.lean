import Quantization.QAxis.Layout
import Quantization.Rounding

/-!
Exact signed per-axis QDQ. Observing both the code and its dequantized
value on all inputs identifies the channel parameters. A zero input and
one representable neighboring code suffice, even at either zero-point limit.
-/
namespace Quantization.QAxis

abbrev Word := Int × Int
abbrev Frame := List Word

structure Quantizer where
  axis : Option Int
  steps : List Int
  zeros : List Int

namespace Quantizer

/-- Omission uses the ONNX default of 1. Negative axes count from the end. -/
def dim (q : Quantizer) (rank : Nat) : Nat :=
  let a := q.axis.getD 1
  (if a < 0 then a + rank else a).toNat

def legal (q : Quantizer) (ds : List Nat) : Bool :=
  let a := q.axis.getD 1
  decide (-Int.ofNat ds.length ≤ a ∧ a < Int.ofNat ds.length) &&
  decide (ds[q.dim ds.length]? = some q.steps.length) &&
  decide (2 ≤ q.steps.length ∧ q.steps.length = q.zeros.length) &&
  q.steps.all (fun s => [1, 2, 4, 8, 16, 32, 64, 128, 256].contains s) &&
  q.zeros.all (fun z => decide (-128 ≤ z ∧ z ≤ 127))

/-- The quotient is rounded to nearest even before adding the signed zero point. -/
def encode (s z x : Int) : Word :=
  let y := clip (-128) 127 (nearestEven x s + z)
  (y, (y - z) * s)

def apply (q : Quantizer) (lane : Nat) (x : Int) : Word :=
  encode (q.steps.getD lane 1) (q.zeros.getD lane 0) x

private theorem at_multiple {s z n : Int} (hs : 0 < s)
    (hlo : -128 ≤ n + z) (hhi : n + z ≤ 127) :
    encode s z (n * s) = (n + z, n * s) := by
  have hn : nearestEven (n * s) s = n := by
    unfold nearestEven
    rw [Int.mul_ediv_cancel n (by omega : s ≠ 0), Int.mul_emod_left]
    dsimp
    split <;> omega
  simp [encode, hn, clip_eq_self hlo hhi]

private theorem at_zero {s z : Int} (hs : 0 < s) (hz : -128 ≤ z ∧ z ≤ 127) :
    encode s z 0 = (z, 0) := by
  simpa using at_multiple (z := z) (n := 0) hs (by omega) (by omega)

/-- Any difference in scale or zero point changes the pair (code, DQ)
    somewhere. The second test moves away from the top clipping boundary. -/
theorem identifiable {s t z w : Int} (hs : 0 < s) (ht : 0 < t)
    (hz : -128 ≤ z ∧ z ≤ 127) (hw : -128 ≤ w ∧ w ≤ 127)
    (eq : ∀ x, encode s z x = encode t w x) : s = t ∧ z = w := by
  have zero := eq 0
  rw [at_zero hs hz, at_zero ht hw] at zero
  have he : z = w := congrArg Prod.fst zero
  subst w
  let n : Int := if z = 127 then -1 else 1
  have fits : -128 ≤ n + z ∧ n + z ≤ 127 := by unfold n; split <;> omega
  have value : (encode t z (n * s)).2 = ((encode t z (n * s)).1 - z) * t := rfl
  rw [← eq (n * s), at_multiple hs fits.1 fits.2] at value
  simp only [Int.add_sub_cancel] at value
  exact ⟨by by_cases h : z = 127 <;> simpa [n, h] using value, rfl⟩

structure Metadata (q : Quantizer) (ds : List Nat) : Prop where
  inRange : q.dim ds.length < ds.length
  size : ds.getD (q.dim ds.length) 0 = q.steps.length
  multi : 2 ≤ q.steps.length
  counts : q.steps.length = q.zeros.length
  positive : ∀ k, k < q.steps.length → 0 < q.steps.getD k 1
  byte : ∀ k, k < q.steps.length → -128 ≤ q.zeros.getD k 0 ∧ q.zeros.getD k 0 ≤ 127

theorem metadata {q : Quantizer} {ds : List Nat} (h : q.legal ds = true) : Metadata q ds := by
  simp only [legal, Bool.and_eq_true, decide_eq_true_eq] at h
  obtain ⟨⟨⟨⟨_, he⟩, hm, hz⟩, hs⟩, hb⟩ := h
  obtain ⟨ha, _⟩ := List.getElem?_eq_some_iff.mp he
  refine ⟨ha, ?_, hm, hz, ?_, ?_⟩
  · rw [List.getD_eq_getElem?_getD, he, Option.getD_some]
  · intro k hk
    have hp := List.contains_iff_mem.mp (List.all_eq_true.mp hs _ (List.getElem_mem hk))
    rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hk, Option.getD_some]
    simp at hp
    omega
  · intro k hk
    have hl : k < q.zeros.length := hz ▸ hk
    rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hl, Option.getD_some]
    exact of_decide_eq_true (List.all_eq_true.mp hb _ (List.getElem_mem hl))

theorem in_bounds {q : Quantizer} {ds : List Nat} {i : Nat}
    (h : q.legal ds = true) (hi : i < ds.prod) :
    let k := unpack ds i (q.dim ds.length)
    k < q.steps.length ∧ k < q.zeros.length := by
  have info := metadata h
  have hb := unpack_fits hi _ info.inRange
  rw [info.size] at hb
  exact ⟨hb, info.counts ▸ hb⟩

end Quantizer
end Quantization.QAxis
