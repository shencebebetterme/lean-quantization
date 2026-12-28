import Quantization.Linear.Radix
import Quantization.Linear.Kernel

/-!
# Check signed column compensation directly on packed bytes

A stride of n words gives 4*n byte columns. Four residue classes of
column indices are reduced separately, with a 32-bit digit per byte.
Flip the sign bit for s8 to work with nonnegative base-R coefficients.
The common offset cancels between weights and weight zero points.
-/

namespace Quantization.Linear.Radix

def offset : Code → Nat
  | .u8 => 0
  | .s8 => 128

def rebased (c : Code) (raw j : Nat) := byte raw j ^^^ offset c

theorem rebased_le (c : Code) (raw j : Nat) : rebased c raw j ≤ 255 := by
  have h : byte raw j < 2^8 := Nat.mod_lt _ (by decide)
  have hz : offset c < 2^8 := by cases c <;> decide
  exact Nat.le_of_lt_succ (Nat.xor_lt_two_pow h hz)

private theorem byte_rebase (c : Code) :
    ∀ x : BitVec 8, ((x.toNat ^^^ offset c : Nat) : Int) = c.decode x + offset c := by
  cases c <;> decide +kernel

theorem rebased_eq (c : Code) (raw j : Nat) :
    (rebased c raw j : Int) = c.decode (BitVec.ofNat 8 (byte raw j)) + offset c := by
  have h := byte_rebase c (BitVec.ofNat 8 (byte raw j))
  rw [BitVec.toNat_ofNat, Nat.mod_eq_of_lt (show byte raw j < 2^8 from Nat.mod_lt _ (by decide))] at h
  exact h

/-- Keep every fourth byte, starting at residue r, then convert to offset binary. -/
def splitBytes (c : Code) (count raw r : Nat) :=
  ((raw >>> (8*r)) &&& (rep count * 255)) ^^^ (rep count * offset c)

def selected (c : Code) (raw r i : Nat) := rebased c raw (4*i+r)

theorem splitBytes_eq (c : Code) (n raw r : Nat) :
    splitBytes c n raw r = poly n (selected c raw r) := by
  have hz : offset c < R := by cases c <;> decide
  apply poly_of_digit
  · have bound {v : Nat} (h : v < R) : rep n * v < 2^(32*n) := by
      rw [rep_mul, ← Nat.one_mul (2 ^ _), ← Nat.shiftLeft_eq]
      exact poly_lt (d := fun _ => v) (fun _ _ => h)
    rw [splitBytes, stride, Nat.shiftLeft_eq, Nat.one_mul]
    exact Nat.xor_lt_two_pow (Nat.lt_of_le_of_lt Nat.and_le_right (bound (by decide))) (bound hz)
  · intro i hi
    rw [splitBytes, digit_xor, digit_and, digit_rep (by decide : 255 < R) hi, digit_rep hz hi]
    have mask (x : Nat) : (x % R &&& 255) = x % 256 := by
      rw [show 255 = 2^8-1 by rfl, Nat.and_two_pow_sub_one_eq_mod,
          show R = 2^8 * 2^24 by rfl, Nat.mod_mul_right_mod]
    rw [digit, mask, ← Nat.shiftRight_add, show 8*r+32*i = 8*(4*i+r) by omega]
    rfl

/-- Expected offset-binary i32 result for a group of output columns. -/
def fixedGroup (c : Code) (k n weights zeros r : Nat) :=
  splitBytes c (k*n) weights r % (stride n - 1) + rep n * half -
    k * splitBytes c n zeros r

def fixedDigit (c : Code) (k n weights zeros r j : Nat) :=
  sumRows k n (selected c weights r) j + half - k * selected c zeros r j

theorem fixedGroup_eq (c : Code) {k n : Nat} (hk : k*255 < half) (hn : 0 < n)
    (weights zeros r : Nat) :
    fixedGroup c k n weights zeros r = poly n (fixedDigit c k n weights zeros r) := by
  have bound := sumRows_le (d := selected c weights r) (k := k) (n := n)
    (fun _ => rebased_le _ _ _)
  have strict : poly n (sumRows k n (selected c weights r)) < stride n - 1 :=
    poly_strict hn fun i _ => Nat.lt_trans (Nat.lt_of_le_of_lt (bound i) hk) (by decide)
  rw [fixedGroup, splitBytes_eq, fold_rows, Nat.mod_eq_of_lt strict, splitBytes_eq, rep_mul,
      ← poly_scale, ← poly_add]
  have eq : poly n (fun i => sumRows k n (selected c weights r) i + half) =
      poly n (fixedDigit c k n weights zeros r) + poly n (fun i => k * selected c zeros r i) := by
    rw [← poly_add]
    apply poly_congr
    intro i _
    have := Nat.mul_le_mul_left k (show selected c zeros r i ≤ 255 from rebased_le _ _ _)
    unfold fixedDigit
    omega
  rw [eq, Nat.add_sub_cancel]

theorem read_fixed (c : Code) {k n : Nat} (hk : k*255 < half) {j : Nat} (hj : j < n)
    (weights zeros r : Nat) :
    digit (fixedGroup c k n weights zeros r) j = fixedDigit c k n weights zeros r j := by
  rw [fixedGroup_eq c hk (by omega)]
  apply digit_poly _ hj
  intro i _
  have := sumRows_le (d := selected c weights r) (k := k) (n := n)
    (fun _ => rebased_le _ _ _) i
  unfold fixedDigit R
  unfold half at *
  omega

/-- Extract the supplied group of signed i32s from an r-major table. -/
def group (n table r : Nat) := (table >>> (32*n*r)) % stride n

def checkGroup (c : Code) (k n weights zeros table r : Nat) : Bool :=
  decide (group n table r ^^^ (rep n * half) = fixedGroup c k n weights zeros r)

theorem toInt_xor {x : Nat} (hx : x < R) :
    (BitVec.ofNat 32 x).toInt = ((x ^^^ half : Nat) : Int) - half := by
  have low : (x ^^^ half) % half = x % half := by
    unfold half
    rw [Nat.xor_mod_two_pow, Nat.mod_self, Nat.xor_zero]
  have high : (x ^^^ half) / half = x / half ^^^ 1 := by
    unfold half
    rw [Nat.xor_div_two_pow, Nat.div_self (by decide)]
  rw [BitVec.toInt_eq_toNat_cond, BitVec.toNat_ofNat, Nat.mod_eq_of_lt hx]
  unfold R at hx
  have h : x / half = 0 ∨ x / half = 1 := by unfold half; omega
  cases h with
  | inl h =>
    rw [h, show (0 ^^^ 1 : Nat) = 1 by rfl] at high
    unfold half at *
    split <;> omega
  | inr h =>
    rw [h, Nat.xor_self] at high
    unfold half at *
    split <;> omega

theorem checkGroup_sound {c : Code} {k n weights zeros table r : Nat}
    (h : checkGroup c k n weights zeros table r = true)
    (hk : k*255 < half) {j : Nat} (hj : j < n) :
    (BitVec.ofNat 32 (digit (group n table r) j)).toInt =
      (sumRows k n (selected c weights r) j : Int) - k * (selected c zeros r j : Int) := by
  have key := congrArg (fun word => digit word j) (of_decide_eq_true h)
  rw [digit_xor, digit_rep (by decide : half < R) hj, read_fixed c hk hj] at key
  have bound := Nat.mul_le_mul_left k (show selected c zeros r j ≤ 255 from rebased_le _ _ _)
  rw [toInt_xor (show digit _ _ < R from Nat.mod_lt _ (by decide)), key, fixedDigit,
      Int.natCast_sub (by omega), Int.natCast_add, Int.natCast_mul]
  omega

end Quantization.Linear.Radix
