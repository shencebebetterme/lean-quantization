import Std

/-!
# Check many column sums with one modular reduction

Use base R = 2^32. For n columns of nonnegative digits the row stride
is R^n, congruent to 1 modulo R^n - 1. When each column sum is below
R - 1 there is neither carry into the next column nor a wrap of the
entire answer. The executable side uses primitive natural operations.
The inductive polynomial is only used in the proof.
-/

namespace Quantization.Linear.Radix

abbrev R : Nat := 2^32
abbrev half : Nat := 2^31

def stride (n : Nat) := 1 <<< (32*n)
def rep (n : Nat) := (stride n - 1) / (R-1)
def digit (x i : Nat) := (x >>> (32*i)) % R
def byte (x i : Nat) := (x >>> (8*i)) % 256

def poly : Nat → (Nat → Nat) → Nat
  | 0, _ => 0
  | n+1, d => d 0 + R * poly n (fun i => d (i+1))

theorem stride_pos (n : Nat) : 0 < stride n := by
  rw [stride, Nat.shiftLeft_eq, Nat.one_mul]
  exact Nat.pow_pos (by decide)

theorem stride_add (a b : Nat) : stride (a+b) = stride a * stride b := by
  simp only [stride, Nat.shiftLeft_eq, Nat.one_mul, Nat.mul_add, Nat.pow_add]

theorem stride_succ (n : Nat) : stride (n+1) = R * stride n := by
  rw [stride_add, Nat.mul_comm]
  rfl

theorem rep_poly (n : Nat) : rep n = poly n (fun _ => 1) := by
  apply Nat.div_eq_of_eq_mul_left (by decide : 0 < R-1)
  induction n with
  | zero => rfl
  | succ n ih =>
    rw [poly, Nat.add_mul, Nat.one_mul, Nat.mul_assoc, ← ih, stride_succ]
    have := stride_pos n
    unfold R
    omega

theorem poly_congr {n : Nat} {f g : Nat → Nat} (h : ∀ i < n, f i = g i) :
    poly n f = poly n g := by
  induction n generalizing f g with
  | zero => rfl
  | succ n ih =>
    rw [poly, poly, h 0 (by omega), ih (f := fun i => f (i+1))
      (g := fun i => g (i+1)) (fun i hi => h _ (by omega))]

theorem poly_add (n : Nat) (f g : Nat → Nat) :
    poly n (fun i => f i + g i) = poly n f + poly n g := by
  induction n generalizing f g with
  | zero => rfl
  | succ n ih =>
    rw [poly, poly, poly, ih (fun i => f (i+1)) (fun i => g (i+1)), Nat.mul_add]
    omega

theorem poly_scale (n c : Nat) (f : Nat → Nat) :
    poly n (fun i => c * f i) = c * poly n f := by
  induction n generalizing f with
  | zero => simp [poly]
  | succ n ih =>
    rw [poly, poly, ih (fun i => f (i+1)), Nat.mul_left_comm R c, ← Nat.mul_add]

theorem rep_mul (n c : Nat) : rep n * c = poly n (fun _ => c) := by
  rw [Nat.mul_comm, rep_poly, ← poly_scale]
  simp

theorem poly_append (a b : Nat) (d : Nat → Nat) :
    poly (a+b) d = poly a d + stride a * poly b (fun i => d (a+i)) := by
  induction a generalizing d with
  | zero => simp [poly, show stride 0 = 1 by rfl]
  | succ a ih =>
    rw [Nat.succ_add, poly, poly, ih, stride_succ, Nat.mul_add, Nat.mul_assoc, Nat.add_assoc]
    simp only [Nat.succ_add, Nat.add_succ]

theorem poly_lt {n : Nat} {d : Nat → Nat} (h : ∀ i < n, d i < R) : poly n d < stride n := by
  induction n generalizing d with
  | zero => rw [poly]; exact stride_pos _
  | succ n ih =>
    have head := h 0 (by omega)
    have tail := ih (d := fun i => d (i+1)) fun i hi => h (i+1) (by omega)
    rw [poly, stride_succ]
    unfold R at *
    omega

theorem poly_strict {n : Nat} {d : Nat → Nat} (hn : 0 < n) (h : ∀ i < n, d i < R-1) :
    poly n d < stride n - 1 := by
  cases n with
  | zero => omega
  | succ n =>
    have head := h 0 (by omega)
    have tail := poly_lt (n := n) (d := fun i => d (i+1))
      fun i hi => Nat.lt_trans (h (i+1) (by omega)) (by decide)
    rw [poly, stride_succ]
    unfold R at *
    omega

theorem digit_succ (x i : Nat) : digit x (i+1) = digit (x/R) i := by
  rw [digit, Nat.mul_succ, Nat.add_comm, Nat.shiftRight_add, Nat.shiftRight_eq_div_pow x]
  rfl

theorem digit_poly {n : Nat} {d : Nat → Nat} (h : ∀ i < n, d i < R) {i : Nat} (hi : i < n) :
    digit (poly n d) i = d i := by
  induction n generalizing d i with
  | zero => omega
  | succ n ih =>
    rw [poly]
    have head := h 0 (by omega)
    cases i with
    | zero =>
      simp only [digit, Nat.mul_zero, Nat.shiftRight_zero, Nat.add_mul_mod_self_left,
        Nat.mod_eq_of_lt head]
    | succ j =>
      rw [digit_succ, Nat.add_mul_div_left _ _ (by decide : 0 < R), Nat.div_eq_of_lt head, Nat.zero_add]
      exact ih (d := fun i => d (i+1)) (fun i hi => h _ (by omega)) (by omega)

theorem poly_of_digit {n x : Nat} {d : Nat → Nat} (hx : x < stride n)
    (h : ∀ i < n, digit x i = d i) : x = poly n d := by
  induction n generalizing x d with
  | zero =>
    rw [show stride 0 = 1 by rfl] at hx
    rw [poly]
    omega
  | succ n ih =>
    have small : x / R < stride n := by rw [stride_succ] at hx; unfold R at *; omega
    have tail := ih (d := fun i => d (i+1)) small fun i hi =>
      (digit_succ _ _).symm.trans (h (i+1) (by omega))
    rw [poly, ← tail, ← h 0 (by omega)]
    exact (Nat.mod_add_div x R).symm

def sumRows (k n : Nat) (d : Nat → Nat) (j : Nat) :=
  ((List.finRange k).map fun i => d (i.val * n + j)).sum

theorem sumRows_succ (k n : Nat) (d : Nat → Nat) :
    sumRows (k+1) n d = fun j => sumRows k n d j + d (k*n+j) := by
  funext j
  simp only [sumRows, List.finRange_succ_last, List.map_append, List.sum_append, List.map_map,
    List.map_cons, List.map_nil, List.sum_singleton]
  rfl

theorem reduce_stride (k n x y : Nat) :
    (x + stride (k*n) * y) % (stride n-1) = (x+y) % (stride n-1) := by
  induction k with
  | zero => simp [show stride 0 = 1 by rfl]
  | succ k ih =>
    rw [Nat.succ_mul, stride_add, Nat.mul_comm (stride (k*n)), Nat.mul_assoc]
    have key (v : Nat) : x + stride n * v = x + v + (stride n - 1) * v := by
      have he : stride n - 1 + 1 = stride n := Nat.sub_add_cancel (stride_pos n)
      conv => lhs; rw [← he, Nat.add_mul, Nat.one_mul]
      omega
    rw [key, Nat.add_mul_mod_self_left, ih]

theorem fold_rows (k n : Nat) (d : Nat → Nat) :
    poly (k*n) d % (stride n - 1) = poly n (sumRows k n d) % (stride n - 1) := by
  induction k with
  | zero =>
    have hz : poly n (fun _ => 0) = 0 := (rep_mul n 0).symm.trans (Nat.mul_zero _)
    have hm : sumRows 0 n d = fun _ => 0 := by funext i; simp [sumRows]
    simp [poly, hm, hz]
  | succ k ih =>
    rw [Nat.succ_mul, poly_append, reduce_stride, sumRows_succ, poly_add,
      ← Nat.mod_add_mod, ih, Nat.mod_add_mod]

theorem sumRows_le {d : Nat → Nat} {k n : Nat} (h : ∀ i, d i ≤ 255) (j : Nat) :
    sumRows k n d j ≤ k * 255 := by
  induction k with
  | zero => simp [sumRows]
  | succ k ih =>
    rw [sumRows_succ, Nat.succ_mul]
    exact Nat.add_le_add ih (h _)

theorem digit_xor (x y i : Nat) : digit (x ^^^ y) i = digit x i ^^^ digit y i := by
  simp only [digit, Nat.shiftRight_xor_distrib, R, Nat.xor_mod_two_pow]

theorem digit_and (x y i : Nat) : digit (x &&& y) i = digit x i &&& digit y i := by
  simp only [digit, Nat.shiftRight_and_distrib, R, Nat.and_mod_two_pow]

theorem digit_rep {n value i : Nat} (h : value < R) (hi : i < n) :
    digit (rep n * value) i = value := by
  rw [rep_mul]
  exact digit_poly (d := fun _ => value) (fun _ _ => h) hi

/-- Compare byte-sized digits in parallel. A fresh bit in every digit
    absorbs any borrow. Its presence after subtraction certifies x ≤ y. -/
def lanesLE (n x y : Nat) : Bool :=
  decide (((rep n * 256 + y - x) &&& (rep n * 256)) = rep n * 256)

theorem lanesLE_sound {n : Nat} {f g : Nat → Nat}
    (hf : ∀ j, f j ≤ 255) (hg : ∀ j, g j ≤ 255)
    (h : lanesLE n (poly n f) (poly n g) = true) {i : Nat} (hi : i < n) : f i ≤ g i := by
  have packed : rep n * 256 + poly n g - poly n f = poly n (fun j => 256 + g j - f j) := by
    have he : rep n * 256 + poly n g = poly n (fun j => 256 + g j - f j) + poly n f := by
      rw [rep_mul, ← poly_add, ← poly_add]
      exact poly_congr fun j _ => (Nat.sub_add_cancel (by have := hf j; omega)).symm
    rw [he, Nat.add_sub_cancel]
  have key := congrArg (fun x => digit x i) (of_decide_eq_true h)
  have he : ∀ j < n, 256 + g j - f j < R := by
    intro j _
    have := hg j
    unfold R
    omega
  rw [digit_and, packed, digit_poly he hi, digit_rep (by decide : 256 < R) hi] at key
  have := Nat.and_le_left (n := 256 + g i - f i) (m := 256)
  omega

end Quantization.Linear.Radix
