import Quantization.Pair.Scalar
import Quantization.Pair.Head

/-!
# A tight signed-mass bound for unsigned rows

A single source zero point is shared by the whole dot. Separate positive and
negative weight mass then give a tighter uniform bound than the L1 norm.
The binary32 statement is about representability in the project's bit decoder.
-/

namespace OneDNN.Accumulator
open Quantization.Linear Quantization.Pair Quantization.Head

def positive (ws : List Int) := (ws.map (max 0)).sum
def negative (ws : List Int) := (ws.map (min 0)).sum
def limit (ws : List Int) := 255 * max (positive ws) (-negative ws)
def Span (ws : List Int) (p : Int) : Prop := 255*negative ws ≤ p ∧ p ≤ 255*positive ws
def Inputs (xs : List Lane) : Prop := ∀ t ∈ xs, U8 t.1

theorem split_sum (ws : List Int) : ws.sum = positive ws + negative ws := by
  induction ws with
  | nil => rfl
  | cons w ws ih =>
    simp only [positive, negative, List.map_cons, List.sum_cons] at *
    omega

theorem centered {ws : List Int} {z p : Int} (hz : U8 z) (hp : Span ws p) :
    -limit ws ≤ p-z*ws.sum ∧ p-z*ws.sum ≤ limit ws := by
  have h := envelope (b := ws.sum) (m := 255) hz
  have := split_sum ws
  unfold Span at hp
  unfold limit
  omega

theorem dot_span {xs : List Lane} (hx : Inputs xs) : Span (xs.map Prod.snd) (raw xs) := by
  induction xs with
  | nil => unfold Span; decide
  | cons t xs ih =>
    have h := envelope (b := t.2) (m := 255) (hx t (by simp))
    have r := ih fun l hl => hx l (by simp [hl])
    simp only [Span, raw, positive, negative, List.map_cons, List.sum_cons] at r ⊢
    omega

def clipped : List Lane → Int
  | [] => 0
  | [t] => t.1 * t.2
  | t :: u :: xs => madd t.1 u.1 t.2 u.2 + clipped xs

theorem clipped_span : ∀ {xs : List Lane}, Inputs xs → Span (xs.map Prod.snd) (clipped xs)
  | [], _ => by unfold Span; decide
  | [t], h => by simpa [raw, clipped] using dot_span h
  | t :: u :: xs, h => by
    have a := envelope (b := t.2) (m := 255) (h t (by simp))
    have b := envelope (b := u.2) (m := 255) (h u (by simp))
    have r := clipped_span (xs := xs) fun l hl => h l (by simp [hl])
    simp only [Span, clipped, positive, negative, List.map_cons, List.sum_cons, madd, saturate] at r ⊢
    omega

theorem tiles_span {tiles : List (List Lane)} (hx : Inputs tiles.flatten) :
    Span (tiles.flatten.map Prod.snd) (tiles.map clipped).sum := by
  induction tiles with
  | nil => unfold Span; decide
  | cons t ts ih =>
    rw [List.flatten_cons] at hx
    have a := clipped_span (xs := t) fun v hv => hx v (List.mem_append_left _ hv)
    have b := ih fun v hv => hx v (List.mem_append_right _ hv)
    simp only [Span, positive, negative, List.flatten_cons, List.map_cons, List.sum_cons,
      List.map_append, List.sum_append] at a b ⊢
    omega

/-- For a fixed weight column both extrema are attainable, already at z=0. -/
theorem endpoints (ws : List Int) :
    ∃ xs ys : List Lane, xs.map Prod.snd = ws ∧ ys.map Prod.snd = ws ∧
      Inputs xs ∧ Inputs ys ∧ raw xs = 255*positive ws ∧ raw ys = 255*negative ws := by
  induction ws with
  | nil => exact ⟨[], [], rfl, rfl, by simp [Inputs], by simp [Inputs], rfl, rfl⟩
  | cons w ws ih =>
    obtain ⟨xs, ys, ex, ey, hx, hy, px, py⟩ := ih
    refine ⟨((if 0 ≤ w then 255 else 0), w) :: xs,
            ((if w ≤ 0 then 255 else 0), w) :: ys, by simp [ex], by simp [ey], ?_, ?_, ?_, ?_⟩
    · intro t ht
      rcases List.mem_cons.mp ht with rfl | h
      · simp [U8]; split <;> decide
      · exact hx _ h
    · intro t ht
      rcases List.mem_cons.mp ht with rfl | h
      · simp [U8]; split <;> decide
      · exact hy _ h
    · simp only [raw, positive, List.map_cons, List.sum_cons] at px ⊢
      split <;> omega
    · simp only [raw, negative, List.map_cons, List.sum_cons] at py ⊢
      split <;> omega

theorem tight (ws : List Int) (bound : Int) :
    (∀ xs : List Lane, xs.map Prod.snd = ws → Inputs xs → ∀ z, U8 z →
      -bound ≤ raw xs - z*ws.sum ∧ raw xs - z*ws.sum ≤ bound) ↔ limit ws ≤ bound := by
  constructor
  · intro h
    obtain ⟨xs, ys, ex, ey, hx, hy, px, py⟩ := endpoints ws
    have a := h xs ex hx 0 (by decide)
    have b := h ys ey hy 0 (by decide)
    simp only [Int.zero_mul] at a b
    unfold limit
    omega
  · intro h xs ex hx z hz
    subst ws
    have := centered hz (dot_span hx)
    omega

theorem normalize {n d : Nat} (lo : 2^23 ≤ n * 2^d) (hi : n < 2^24) :
    ∃ r ≤ d, 2^23 ≤ n * 2^r ∧ n * 2^r < 2^24 := by
  induction d generalizing n with
  | zero => exact ⟨0, Nat.le_refl _, lo, by simpa⟩
  | succ d ih =>
    by_cases h : 2^23 ≤ n
    · exact ⟨0, by omega, by simpa, by simpa⟩
    have step (i : Nat) : n * 2^(i+1) = (n*2) * 2^i := by
      rw [Nat.pow_succ, Nat.mul_assoc, Nat.mul_comm (2^i)]
    rw [step] at lo
    obtain ⟨r, le, a, b⟩ := ih lo (by omega)
    exact ⟨r+1, by omega, by rwa [step], by rwa [step]⟩

theorem encode_mag {n : Nat} (hi : n ≤ 2^24) :
    ∃ u : Nat, u < 2^31 ∧ finite32 u ∧ decode32 u = ↑(n * 2^149 : Nat) := by
  by_cases h : n = 0
  · subst n; exact ⟨0, by decide +kernel⟩
  by_cases top : n = 2^24
  · subst n; exact ⟨151 * 2^23, by decide +kernel⟩
  obtain ⟨r, hr, a, b⟩ := normalize (n := n) (d := 23) (by omega) (by omega)
  let e := 150 - r
  let f := n * 2^r - 2^23
  let u := e * 2^23 + f
  have he : 127 ≤ e ∧ e ≤ 150 := by unfold e; omega
  have hf : f < 2^23 := by unfold f; omega
  have hu : u < 2^31 := by unfold u; omega
  have hd : u / 2^23 = e := by unfold u; omega
  have hm : u % 2^23 = f := by unfold u; omega
  refine ⟨u, hu, ?_, ?_⟩
  · unfold finite32
    rw [Nat.mod_eq_of_lt hu, hd]
    omega
  · unfold decode32
    simp only [Nat.mod_eq_of_lt hu, hd, hm, ite_eq_right (show e ≠ 0 by omega),
      ite_eq_left hu, Nat.shiftLeft_eq]
    have fr : 2^23 + f = n * 2^r := by unfold f; omega
    have er : r + (e-1) = 149 := by unfold e; omega
    rw [fr, Nat.mul_assoc, ← Nat.pow_add, er]

/-- Every integer in the contiguous binary32 integer range has an exact
finite word, in units of the least positive binary32 subnormal. -/
theorem representable {x : Int} (h : -2^24 ≤ x ∧ x ≤ 2^24) :
    ∃ u, finite32 u ∧ decode32 u = x * 2^149 := by
  obtain ⟨u, hu, hf, hval⟩ := encode_mag (n := x.natAbs) (by omega)
  have eq : decode32 (u + 2^31) = -decode32 u := by
    unfold decode32
    simp only [Nat.mod_eq_of_lt hu, show (u+2^31)%2^31 = u by omega,
      ite_eq_right (show ¬u+2^31 < 2^31 by omega), ite_eq_left hu]
  simp only [Int.natCast_mul, Int.natCast_pow, Int.cast_ofNat_Int] at hval
  by_cases hx : 0 ≤ x
  · exact ⟨u, hf, by omega⟩
  · refine ⟨u+2^31, ?_, by omega⟩
    unfold finite32 at *
    omega

theorem fits {ws : List Int} {p z : Int} (h : limit ws ≤ 2^24) (hp : Span ws p) (hz : U8 z) :
    ∃ u, finite32 u ∧ decode32 u = (p-z*ws.sum)*2^149 := by
  have := centered hz hp
  exact representable (by omega)

end OneDNN.Accumulator
