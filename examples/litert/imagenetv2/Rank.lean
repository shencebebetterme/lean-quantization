import Quantization.ArgMax

/-!
Stable top-k over unsigned scores, including ties at the quantized cutoff.
Each base-1024 digit holds one byte and two guard bits. Check all output
positions in parallel with integer arithmetic that the kernel can reduce.
-/

namespace MobileNet.ImageNetV2

/-- Number of competitors ahead of a threshold. An equal code counts
    exactly when its output index is smaller than the candidate's. -/
def above (n : Nat) (f : Nat → Nat) (t p : Nat) :=
  (List.range n).countP fun j => decide (t < f j ∨ t = f j ∧ j < p)

def rank (n : Nat) (f : Nat → Nat) (i : Nat) := above n f (f i) i

theorem above_le (n : Nat) (f : Nat → Nat) (t p : Nat) : above n f t p ≤ n := by
  unfold above
  exact Nat.le_trans List.countP_le_length (Nat.le_of_eq List.length_range)

theorem above_succ (n : Nat) (f : Nat → Nat) (t p : Nat) :
    above (n + 1) f t p = above n (fun j => f (j + 1)) t (p - 1) +
      (if t < f 0 ∨ t = f 0 ∧ 0 < p then 1 else 0) := by
  unfold above
  rw [List.range_succ_eq_map, List.countP_cons, List.countP_map]
  simp only [decide_eq_true_eq]
  congr 1
  apply List.countP_congr
  intro i _
  simp only [Function.comp_apply, Nat.succ_eq_add_one, decide_eq_true_eq]
  omega

/-- Lane j is stored at bit offset 10j, least significant first. -/
def lane (x i : Nat) := x / 1024 ^ i % 256

theorem lane_next (x i : Nat) : lane x (i + 1) = lane (x / 1024) i := by
  simp only [lane, Nat.pow_succ, Nat.div_div_eq_div_mul, Nat.mul_comm]

def ones (n : Nat) := (1024 ^ n - 1) / 1023

theorem ones_eq (n : Nat) : 1024 ^ n = 1 + 1023 * ones n := by
  induction n with
  | zero => rfl
  | succ n ih =>
    rw [Nat.pow_succ, ih]
    unfold ones at *
    rw [Nat.pow_succ, ih]
    omega

theorem ones_succ (n : Nat) : ones (n+1) = 1 + 1024 * ones n := by
  have a := ones_eq n
  have b := ones_eq (n+1)
  rw [Nat.pow_succ] at b
  omega

private theorem select_byte (x : Nat) : (x % 1024 &&& 255) = x % 256 := by
  rw [show 255 = 2 ^ 8 - 1 from rfl, Nat.and_two_pow_sub_one_eq_mod]
  exact Nat.mod_mod_of_dvd _ (by decide)

/-- Discard guard bits in the input encoding. -/
def bytes (n x : Nat) := x &&& (255 * ones n)

theorem bytes_step (n x : Nat) :
    bytes (n+1) x = x % 256 + 1024 * bytes n (x / 1024) := by
  have h := Nat.mod_add_div (bytes (n+1) x) 1024
  unfold bytes at *
  rw [Nat.and_mod_two_pow (n := 10), Nat.and_div_two_pow (n := 10)] at h
  rw [ones_succ] at *
  rw [show 2 ^ 10 = 1024 from rfl,
    show (255 * (1 + 1024 * ones n)) % 1024 = 255 by omega,
    show (255 * (1 + 1024 * ones n)) / 1024 = 255 * ones n by omega,
    select_byte] at h
  exact h.symm

private theorem bit8 (x : Nat) (hx : x < 512) :
    (x &&& 256) = if 256 ≤ x then 256 else 0 := by
  have h := Nat.mod_add_div (x &&& 256) (2 ^ 8)
  rw [Nat.and_mod_two_pow, Nat.and_div_two_pow,
      show 2 ^ 8 = 256 from rfl, show 256 % 256 = 0 from rfl,
      show 256 / 256 = 1 from rfl, Nat.and_zero, Nat.and_one_is_mod] at h
  split <;> omega

private theorem mask_step (x y z : Nat) (hx : x < 512) :
    ((x + 1024 * y) &&& (256 * ones (z+1))) =
      (if 256 ≤ x then 256 else 0) + 1024 * (y &&& (256 * ones z)) := by
  have h := Nat.mod_add_div ((x + 1024 * y) &&& (256 * ones (z+1))) (2 ^ 10)
  rw [Nat.and_mod_two_pow, Nat.and_div_two_pow, show 2 ^ 10 = 1024 from rfl,
    show (x + 1024 * y) % 1024 = x by omega,
    show (x + 1024 * y) / 1024 = y by omega,
    show (256 * ones (z+1)) % 1024 = 256 by rw [ones_succ]; omega,
    show (256 * ones (z+1)) / 1024 = 256 * ones z by rw [ones_succ]; omega,
    bit8 _ hx] at h
  exact h.symm

/-- Thresholding all lanes together. For a tie, the first p lanes receive
    one extra unit. At most 255 + 255 + 1 = 511 fits in each 10-bit lane. -/
def flags (n x t p : Nat) :=
  (bytes n x + (255 - t) * ones n + ones p) &&& (256 * ones n)

theorem flags_succ (n x t p : Nat) (ht : t < 256) :
    flags (n+1) x t p =
      (if t < x % 256 ∨ t = x % 256 ∧ 0 < p then 256 else 0) +
      1024 * flags n (x / 1024) t (p - 1) := by
  let a := x % 256 + (255 - t) + (if 0 < p then 1 else 0)
  have hp : ones p = (if 0 < p then 1 else 0) + 1024 * ones (p - 1) := by
    cases p with
    | zero => rfl
    | succ p => exact ones_succ p
  have hd : bytes (n+1) x + (255 - t) * ones (n+1) + ones p =
      a + 1024 * (bytes n (x / 1024) + (255 - t) * ones n + ones (p - 1)) := by
    rw [bytes_step, ones_succ, hp, Nat.mul_add (255 - t), Nat.mul_one,
        Nat.mul_left_comm (255 - t) 1024]
    unfold a
    omega
  have ha : a < 512 := by unfold a; split <;> omega
  rw [flags, hd, mask_step _ _ _ ha, flags]
  congr 1
  unfold a
  split <;> split <;> split <;> omega

/-- The powers of 1024 are all 1 modulo 1023 and 4 × 256 is 1024.
    The remainder therefore recovers the count when n < 1023. -/
def count (n x t p : Nat) := 4 * flags n x t p % 1023

private theorem carry (a b : Nat) (h : 4 * a % 1023 + b < 1023) :
    4 * (256 * b + 1024 * a) % 1023 = 4 * a % 1023 + b := by
  rw [show 4 * (256 * b + 1024 * a) = (4 * a + b) + 1023 * (4 * a + b) by omega,
      Nat.add_mul_mod_self_left, Nat.add_mod, Nat.mod_eq_of_lt (show b < 1023 by omega),
      Nat.mod_eq_of_lt h]

theorem count_eq (n x t p : Nat) (hn : n < 1023) (ht : t < 256) :
    count n x t p = above n (lane x) t p := by
  induction n generalizing x p with
  | zero => simp [count, flags, ones, above]
  | succ n ih =>
    have h := ih (x / 1024) (p - 1) (by omega)
    have hle := above_le n (lane (x / 1024)) t (p - 1)
    unfold count at h ⊢
    rw [flags_succ _ _ _ _ ht, above_succ, show lane x 0 = x % 256 by simp [lane]]
    simp only [lane_next]
    rw [show (fun j => lane (x/1024) j) = lane (x/1024) from rfl, ← h]
    split
    · apply carry _ 1
      omega
    · apply carry _ 0
      omega

def position (n x i : Nat) := count n x (lane x i) i

theorem position_eq (n x i : Nat) (hn : n < 1023) :
    position n x i = rank n (lane x) i :=
  count_eq _ _ _ _ hn (Nat.mod_lt _ (by decide))

open Quantization.ArgMax

/-- The zero-based rank agrees with the library's first-index maximum. -/
theorem rank_zero_iff {n : Nat} (f : Nat → Nat) (i : Fin (n+1)) :
    rank (n+1) f i.val = 0 ↔ i = first (fun j : Fin (n+1) => Int.ofNat (f j.val)) := by
  let g := fun j : Fin (n+1) => Int.ofNat (f j.val)
  simp only [rank, above, List.countP_eq_zero, List.mem_range, decide_eq_true_eq]
  change _ ↔ i = first g
  constructor
  · intro h
    have bound := h _ (first g).isLt
    have other := first_spec g i
    change Int.ofNat (f i.val) ≤ Int.ofNat (f (first g).val) ∧
      (i.val < (first g).val → Int.ofNat (f i.val) < Int.ofNat (f (first g).val)) at other
    replace other := And.intro (Int.ofNat_le.mp other.1) (fun h => Int.ofNat_lt.mp (other.2 h))
    apply Fin.ext
    omega
  · rintro rfl j hj
    have other := first_spec g ⟨j, hj⟩
    change Int.ofNat (f j) ≤ Int.ofNat (f (first g).val) ∧
      (j < (first g).val → Int.ofNat (f j) < Int.ofNat (f (first g).val)) at other
    replace other := And.intro (Int.ofNat_le.mp other.1) (fun h => Int.ofNat_lt.mp (other.2 h))
    omega

theorem position_zero_iff {n : Nat} (hn : n + 1 < 1023) (x : Nat) (i : Fin (n+1)) :
    position (n+1) x i.val = 0 ↔ i = first (fun j : Fin (n+1) => Int.ofNat (lane x j.val)) := by
  rw [position_eq _ _ _ hn, rank_zero_iff]

/-- Exact rank for an arbitrary placement of rivals tied with the label.
    The set described by `before` can be realized by listing those rivals
    first within the tie, then the label, then all remaining rivals. -/
def tiedRank (n : Nat) (f : Nat → Nat) (i : Nat) (before : Nat → Bool) :=
  (List.range n).countP fun j =>
    decide (f i < f j ∨ f i = f j ∧ j ≠ i ∧ before j = true)

theorem tiedRank_stable (n : Nat) (f : Nat → Nat) (i : Nat) :
    tiedRank n f i (fun j => decide (j < i)) = rank n f i := by
  apply List.countP_congr
  intro j _
  simp only [decide_eq_true_eq]
  omega

theorem tiedRank_bounds (n : Nat) (f : Nat → Nat) (i : Nat) (before : Nat → Bool) :
    tiedRank n f i (fun _ => false) ≤ tiedRank n f i before ∧
    tiedRank n f i before ≤ tiedRank n f i (fun _ => true) := by
  constructor <;> apply List.countP_mono_left <;> intro j _ <;> simp
  · exact Or.inl
  · exact Or.imp id fun h => ⟨h.1, h.2.1⟩

theorem possible (n : Nat) (f : Nat → Nat) (i k : Nat) :
    (∃ before, tiedRank n f i before < k) ↔ tiedRank n f i (fun _ => false) < k := by
  constructor
  · rintro ⟨before, h⟩
    exact Nat.lt_of_le_of_lt (tiedRank_bounds n f i before).1 h
  · exact fun h => ⟨_, h⟩

theorem guaranteed (n : Nat) (f : Nat → Nat) (i k : Nat) :
    (∀ before, tiedRank n f i before < k) ↔ tiedRank n f i (fun _ => true) < k := by
  exact ⟨fun h => h _, fun h before => Nat.lt_of_le_of_lt (tiedRank_bounds n f i before).2 h⟩

private theorem bytes_le (n x : Nat) : bytes n x ≤ 255 * ones n := by
  induction n generalizing x with
  | zero => simp [bytes, ones]
  | succ n ih =>
    have h := ih (x / 1024)
    rw [bytes_step, ones_succ]
    omega

/-- Set bit eight in the lanes where x is greater than y. -/
def larger (n x y : Nat) :=
  (bytes n x + (255 * ones n - bytes n y)) &&& (256 * ones n)

theorem larger_succ (n x y : Nat) :
    larger (n+1) x y =
      (if y % 256 < x % 256 then 256 else 0) +
      1024 * larger n (x / 1024) (y / 1024) := by
  let a := x % 256 + (255 - y % 256)
  have h := bytes_le n (y / 1024)
  have hd : bytes (n+1) x + (255 * ones (n+1) - bytes (n+1) y) =
      a + 1024 * (bytes n (x / 1024) + (255 * ones n - bytes n (y / 1024))) := by
    rw [bytes_step, bytes_step, ones_succ]
    unfold a
    omega
  rw [larger, hd, mask_step _ _ _ (by unfold a; omega), larger]
  congr 1
  unfold a
  split <;> split <;> omega

def differenceFlags (n x y : Nat) := larger n x y + larger n y x

theorem differenceFlags_succ (n x y : Nat) :
    differenceFlags (n+1) x y =
      (if x % 256 = y % 256 then 0 else 256) +
      1024 * differenceFlags n (x / 1024) (y / 1024) := by
  rw [differenceFlags, larger_succ, larger_succ, differenceFlags]
  split <;> split <;> split <;> omega

def hamming (n x y : Nat) := 4 * differenceFlags n x y % 1023

theorem hamming_eq (n x y : Nat) (hn : n < 1023) :
    hamming n x y = (List.range n).countP fun j => decide (lane x j ≠ lane y j) := by
  induction n generalizing x y with
  | zero => simp [hamming, differenceFlags, larger, ones]
  | succ n ih =>
    have h := ih (x / 1024) (y / 1024) (by omega)
    have hle : hamming n (x / 1024) (y / 1024) ≤ n := by
      rw [h]
      exact Nat.le_trans List.countP_le_length (Nat.le_of_eq List.length_range)
    rw [List.range_succ_eq_map, List.countP_cons, List.countP_map]
    rw [show ((fun j => decide (lane x j ≠ lane y j)) ∘ Nat.succ) =
        (fun j => decide (lane (x/1024) j ≠ lane (y/1024) j)) by
          funext j; simp only [Function.comp_apply, Nat.succ_eq_add_one, lane_next]]
    simp only [decide_eq_true_eq]
    rw [← h, show lane x 0 = x % 256 by simp [lane], show lane y 0 = y % 256 by simp [lane]]
    unfold hamming at hle ⊢
    rw [differenceFlags_succ]
    by_cases eq : x % 256 = y % 256
    · rw [ite_eq_left eq, ite_eq_right (fun h => h eq)]
      apply carry _ 0
      omega
    · rw [ite_eq_right eq, ite_eq_left eq]
      apply carry _ 1
      omega

example : position 1001 0 1000 = 1000 := by decide +kernel
example : position 1001 (255 * ones 1001) 4 = 4 := by decide +kernel
example : hamming 1001 0 (255 * ones 1001) = 1001 := by decide +kernel
example : hamming 1001 (255 * ones 1001) (255 * ones 1001) = 0 := by decide +kernel

end MobileNet.ImageNetV2
