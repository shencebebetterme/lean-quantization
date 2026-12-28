import Compiled
import Disagreements

/-! The 52 packed rescale inputs cover every possible accumulator of every real filter.
The bands also include some sums that no tile need attain. A repeated upper endpoint in
a padding lane is excluded by the strict width test. -/

namespace MobileNet.ImageNetV2.Sweep

open Quantization.Lite Lookup Compiled Disagreements

def width (r : Literal) := ((limits r).2 - (limits r).1 + 1).toNat

set_option maxRecDepth 8192 in
set_option maxHeartbeats 8000000 in
theorem size : literals.length = 32 ∧ (literals.map width).sum = 6747332 ∧
    (literals.map width).all (fun n => decide (n ≤ 640306)) = true ∧
    640306 ∈ literals.map width := by decide +kernel

/-- One active int32 slot, indexed by the batch and the flattened NHWC pixel. -/
def Located (r : Literal) (x : Int) (batch pixel : Nat) : Prop :=
  batch < 52 ∧ pixel < 12544 ∧ batch * 12544 + pixel < width r ∧
    (limits r).1 + (↑(batch * 12544 + pixel) : Int) = x

theorem unique {r : Literal} {x : Int} {b p b' p' : Nat}
    (ha : Located r x b p) (hb : Located r x b' p') : b = b' ∧ p = p' := by
  unfold Located at *
  omega

theorem interval {r : Literal} (hr : r ∈ literals) {x : Int}
    (lo : (limits r).1 ≤ x) (hi : x ≤ (limits r).2) :
    ∃ batch pixel, Located r x batch pixel := by
  have limit : width r ≤ 640306 :=
    of_decide_eq_true (List.all_eq_true.mp size.2.2.1 _ (List.mem_map.mpr ⟨r, hr, rfl⟩))
  let offset := (x - (limits r).1).toNat
  refine ⟨offset / 12544, offset % 12544, ?_⟩
  unfold Located
  unfold width at limit ⊢
  omega

theorem exact_range {r : Literal} (hr : r ∈ literals) (x : Int) :
    (∃ b k, Located r x b k) ↔ (limits r).1 ≤ x ∧ x ≤ (limits r).2 := by
  constructor
  · rintro ⟨b, k, h⟩
    unfold Located width at h
    omega
  · exact fun ⟨lo, hi⟩ => interval hr lo hi

theorem covered (src : Graph.Tensor) (p : Graph.Point) (hp : layer.out.has p) :
    ∃ r batch pixel, literals[p.channel]? = some r ∧
      Located r (acc r src p) batch pixel := by
  obtain ⟨r, _, _, hr, _, _, h⟩ := Lookup.checked parameters (show p.channel < 32 from hp.2.2)
  obtain ⟨_, _, lo, hi⟩ := band h src p
  obtain ⟨b, k, hk⟩ := interval (List.mem_of_getElem? hr) lo hi
  exact ⟨r, b, k, hr, hk⟩

end MobileNet.ImageNetV2.Sweep
