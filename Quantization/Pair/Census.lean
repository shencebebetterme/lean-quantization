import Quantization.Pair.Order

/-!
# Counting saturated pairs with an integer output alone

Both signed i16 endpoints are congruent to 127 modulo 255. Every
unsaturated endpoint product is divisible by 255. Multiplying the
observed i32 output by -2 in widened arithmetic recovers the number
of clipped pairs modulo 255, without a reference GEMM.
-/

namespace Quantization.Pair.Census

open Linear

def mark (w : Weights) : Nat := if Safe w.1 w.2 then 0 else 1
def count (ws : List Weights) : Nat := (ws.map mark).sum
def active (w : Weights) : Block := ⟨255,255,w.1,w.2⟩
def silent (w : Weights) : Block := ⟨0,0,w.1,w.2⟩
def decode (y : Int) := (-2*y) % 255

theorem one (w : Weights) : decode (rawPair (active w)) = (mark w : Int) := by
  unfold decode rawPair active madd saturate mark
  dsimp only
  unfold Safe
  split <;> omega

theorem count_le (ws : List Weights) : count ws ≤ ws.length := by
  induction ws with
  | nil => simp [count]
  | cons w ws ih =>
    simp only [count, List.map_cons, List.sum_cons, List.length_cons] at *
    unfold mark at *
    split <;> omega

theorem count_zero (ws : List Weights) :
    count ws = 0 ↔ ∀ w ∈ ws, Safe w.1 w.2 := by
  induction ws with
  | nil => simp [count]
  | cons w ws ih =>
    rw [List.forall_mem_cons, ← ih]
    simp [count, mark]

theorem recover (ws : List Weights) :
    decode ((ws.map active).map rawPair).sum = (count ws : Int) % 255 := by
  induction ws with
  | nil => rfl
  | cons w ws ih =>
    have h := one w
    simp only [decode, count, List.map_cons, List.sum_cons] at *
    omega

def window (front test back : List Weights) :=
  front.map silent ++ test.map active ++ back.map silent

def readout (front test back : List Weights) :=
  corrected 255 0 rawPair (window front test back)

theorem silent_sum (ws : List Weights) : ((ws.map silent).map rawPair).sum = 0 := by
  induction ws with
  | nil => rfl
  | cons w ws ih =>
    have h : rawPair (silent w) = 0 := by simp [rawPair, silent, madd, saturate]; decide
    rw [List.map_cons, List.map_cons, List.sum_cons, h, ih, Int.zero_add]

theorem readout_mod (front test back : List Weights) :
    decode (readout front test back) = (count test : Int) % 255 := by
  have h := recover test
  unfold decode at *
  rw [readout, corrected, window, List.map_append, List.map_append, List.sum_append,
      List.sum_append, silent_sum, silent_sum]
  omega

theorem window_valid {f t b : List Weights} (hs : Signed (f ++ t ++ b)) :
    Valid (window f t b) := by
  intro x hx
  simp only [window, List.mem_append, List.mem_map] at hx
  rcases hx with ((⟨w, hw, rfl⟩ | ⟨w, hw, rfl⟩) | ⟨w, hw, rfl⟩)
  all_goals
    obtain ⟨hb, hc⟩ := hs w (by simp [hw])
    exact ⟨by simp [silent, active, U8], by simp [silent, active, U8], hb, hc⟩

theorem window_weights (f t b : List Weights) :
    (window f t b).map Block.weights = f ++ t ++ b := by
  simp [window, List.map_append, Function.comp_def, Block.weights, silent, active]

/-- This result reads one i32. Only the selected pairs need a count
    below 255. Pairs outside the selected window may all be unsafe. -/
theorem machine {f t b : List Weights} (hs : Signed (f ++ t ++ b))
    (hk : (f ++ t ++ b).length ≤ 8192) (ht : count t < 255)
    {ys : List Int} (hp : ys.Perm (pieces rawPass (window f t b))) :
    decode (execute 255 (window f t b) ys).toInt = count t := by
  have hlen : (window f t b).length ≤ 8192 := by
    simpa only [window, List.length_append, List.length_map] using hk
  rw [execute_corr (window_valid hs) hlen (by decide) (Order.raw_small _) hp]
  have step : rawPass.value = rawPair := by
    funext x
    simp [Pass.value, rawPass]
  rw [step, ← readout, readout_mod]
  omega

theorem zero_ideal (ws : List Weights) :
    ideal 255 0 (window [] ws []) = 0 := by
  simp [window, ideal, reference, dot, params]
  induction ws with
  | nil => rfl
  | cons w ws ih =>
    simp [active, Block.lanes, ih] at *

theorem zero_test {ws : List Weights} (hs : Signed ws) (h : count ws < 255) :
    readout [] ws [] = 0 ↔ ∀ w ∈ ws, Safe w.1 w.2 := by
  constructor
  · intro eq
    have hr := readout_mod [] ws []
    rw [eq, show decode 0 = 0 by rfl] at hr
    exact (count_zero ws).mp (by omega)
  · intro clean
    have good := (column_iff 255 0 hs).mpr clean
    have hw : (window [] ws []).map Block.weights = ws := by simp [window_weights]
    exact (good _ (window_valid (by simpa)) hw).trans (zero_ideal ws)

/-- One all-zero real activation row with zero point 255 tests every
    byte row at every zero point when the multiplicity bound holds. -/
theorem zero_complete {ws : List Weights} (hs : Signed ws) (h : count ws < 255)
    (z bias : Int) :
    readout [] ws [] = 0 ↔
      ∀ ts, Valid ts → ts.map Block.weights = ws →
        corrected z bias rawPair ts = ideal z bias ts :=
  (zero_test hs h).trans (column_iff z bias hs).symm

/-- The blind spot is attainable. Positive and negative clips can cancel
    exactly at 255 pairs, even when every pair is unsafe. -/
def cancellation : List Weights :=
  List.replicate 127 (64,65) ++ List.replicate 128 (-64,-65)

set_option maxRecDepth 4000 in
set_option maxHeartbeats 3000000 in
theorem sharp :
    Signed cancellation ∧ cancellation.length = 255 ∧ count cancellation = 255 ∧
    readout [] cancellation [] = 0 := by
  refine ⟨?_, by decide +kernel, by decide +kernel, by decide +kernel⟩
  intro w hw
  simp [cancellation] at hw
  rcases hw with rfl | rfl <;> decide

/-- The entries are observations of a single batched invocation.
    Exactly one contiguous block of pairs is active per row. -/
def sweep (front : List Weights) : List (List Weights) → List Int
  | [] => []
  | t :: rest => readout front t rest.flatten :: sweep (front ++ t) rest

theorem add_count (a b : List Weights) : count (a ++ b) = count a + count b := by
  simp [count]

theorem sweep_exact (front : List Weights) (chunks : List (List Weights))
    (small : ∀ t ∈ chunks, t.length ≤ 254) :
    ((sweep front chunks).map decode).sum = count chunks.flatten := by
  induction chunks generalizing front with
  | nil => rfl
  | cons t rest ih =>
    have ht := small t (by simp)
    have bound := count_le t
    rw [sweep, List.map_cons, List.sum_cons, readout_mod,
        ih _ (fun x hx => small x (by simp [hx])), List.flatten_cons, add_count]
    omega

end Quantization.Pair.Census
