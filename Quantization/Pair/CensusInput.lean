import Quantization.Pair.Census
import Quantization.Rounding

/-!
# A reachable dynamic-quantization probe

On the integer grid {-255, 0}, the batch minimum and maximum give
scale exactly one. The batch includes an anchor at -255. All integer
quantities and the exact quotient 255 / 255 are representable by
binary32. The theorems below are about the exact integer equations.
-/

namespace Quantization.Pair.Census

def supported (x : Int) : Prop := x = -255 ∨ x = 0

def lo (xs : List Int) := xs.foldr min 0
def hi (xs : List Int) := xs.foldr max 0

theorem span (xs : List Int) (h : ∀ x ∈ xs, supported x) :
    -255 ≤ lo xs ∧ hi xs = 0 ∧ (-255 ∈ xs → lo xs = -255) := by
  induction xs with
  | nil => simp [lo, hi]
  | cons x xs ih =>
    have hx : x = -255 ∨ x = 0 := h x (by simp)
    have ht := ih (fun y hy => h y (by simp [hy]))
    simp only [lo, hi, List.foldr_cons, List.mem_cons] at *
    refine ⟨by omega, by omega, ?_⟩
    rintro (e | hm)
    · omega
    · have := ht.2.2 hm
      omega

/-- Restricted to batches with an exactly integral scale. -/
def scale (batch : List Int) := (hi batch - lo batch) / 255
def zp (batch : List Int) := clip 0 255 (nearestEven (-(lo batch)) (scale batch))
def quantize (batch : List Int) (x : Int) :=
  clip 0 255 (nearestEven x (scale batch) + zp batch)

theorem dynamic (batch : List Int) (hp : ∀ x ∈ batch, supported x) (ha : -255 ∈ batch) :
    scale batch = 1 ∧ zp batch = 255 ∧ ∀ x, supported x → quantize batch x = x + 255 := by
  have hs := span batch hp
  have unit : scale batch = 1 := by rw [scale, hs.2.1, hs.2.2 ha]; decide
  have zero : zp batch = 255 := by rw [zp, hs.2.2 ha, unit]; decide
  refine ⟨unit, zero, fun x hx => ?_⟩
  rw [quantize, zero, unit]
  cases hx with
  | inl h => rw [h]; decide
  | inr h => rw [h]; decide

def probe (batch : List Int) (x : Int) (w : Weights) : Block :=
  ⟨quantize batch x, quantize batch x, w.1, w.2⟩

def issued (batch : List Int) (f t b : List Weights) :=
  f.map (probe batch (-255)) ++ t.map (probe batch 0) ++ b.map (probe batch (-255))

theorem issued_eq {batch : List Int} (hp : ∀ x ∈ batch, supported x) (ha : -255 ∈ batch)
    (f t b : List Weights) : issued batch f t b = window f t b := by
  have h := (dynamic batch hp ha).2.2
  have low : probe batch (-255) = silent := by
    funext w
    rw [probe, h _ (Or.inl rfl)]
    rfl
  have high : probe batch 0 = active := by
    funext w
    rw [probe, h _ (Or.inr rfl)]
    rfl
  rw [issued, low, high]
  rfl

theorem measurement {batch : List Int} (hp : ∀ x ∈ batch, supported x) (ha : -255 ∈ batch)
    {f t b : List Weights} (hs : Signed (f ++ t ++ b))
    (hk : (f ++ t ++ b).length ≤ 8192) (ht : t.length ≤ 254)
    {ys : List Int} (hy : ys.Perm (pieces rawPass (issued batch f t b))) :
    decode (execute (zp batch) (issued batch f t b) ys).toInt = count t := by
  rw [issued_eq hp ha] at hy ⊢
  rw [(dynamic batch hp ha).2.1]
  exact machine hs hk (by have := count_le t; omega) hy

end Quantization.Pair.Census
