import Quantization.Pair.OrderPacked

/-!
# Kernel-friendly gather dictionaries

The mathematical order defaults to identity and looks up exceptions
by slot. Pack a temporary 15-bit table for fast kernel reduction. A
round-trip check proves bijectivity without repeated list erasure.
-/

namespace Quantization.Order.SIMD
open Assignment

def gather (updates : List (Nat × Nat)) (i : Nat) := (updates.lookup i).getD i

namespace Table

/-- Zero denotes a missing entry. All row indices are below 16384. -/
def packed : List (Nat × Nat) → Nat
  | [] => 0
  | (i,j) :: xs => ((j+1) <<< (15*i)) ||| packed xs

def digit (t i : Nat) := (t >>> (15*i)) % (2^15)

def lookup (xs : List (Nat × Nat)) (i : Nat) : Nat :=
  let entry := digit (packed xs) i
  if entry = 0 then i else entry-1

private theorem digit_or (x y i : Nat) :
    digit (x ||| y) i = digit x i ||| digit y i := by
  simp only [digit, Nat.shiftRight_eq_div_pow, Nat.or_div_two_pow, Nat.or_mod_two_pow]

private theorem digit_single (i k v : Nat) (hv : v < 2^15) :
    digit (v <<< (15*k)) i = if i = k then v else 0 := by
  unfold digit
  split
  · rename_i h
    rw [h, Nat.shiftLeft_shiftRight, Nat.mod_eq_of_lt hv]
  · rename_i ne
    by_cases lt : i < k
    · rw [show 15*k = (15*k-15*i-15)+15+15*i by omega, Nat.shiftLeft_add,
        Nat.shiftLeft_shiftRight, Nat.shiftLeft_add, Nat.shiftLeft_eq _ 15, Nat.mul_mod_left]
    · rw [show 15*i = 15*k+(15*i-15*k) by omega, Nat.shiftRight_add, Nat.shiftLeft_shiftRight,
        Nat.shiftRight_eq_div_pow, Nat.div_eq_of_lt
          (Nat.lt_of_lt_of_le hv (Nat.pow_le_pow_right (by decide) (by omega)))]

variable {xs : List (Nat × Nat)} {k : Nat}

private theorem digit_eq (nd : (xs.map Prod.fst).Nodup) (bound : ∀ e ∈ xs, e.2 < 16384)
    (i : Nat) : digit (packed xs) i = ((xs.lookup i).map (· + 1)).getD 0 := by
  induction xs with
  | nil => simp [packed, digit]
  | cons a xs ih =>
    obtain ⟨k, v⟩ := a
    obtain ⟨fresh, nd⟩ := List.nodup_cons.mp nd
    have small : v < 16384 := bound (k, v) (by simp)
    rw [packed, digit_or, digit_single _ _ _ (by omega), ih nd
      (fun e he => bound e (List.mem_cons_of_mem _ he)), List.lookup_cons]
    by_cases eq : i = k
    · have none : xs.lookup k = none := by
        apply List.lookup_eq_none_iff.mpr
        intro e he
        exact bne_iff_ne.mpr (fun h => fresh (List.mem_map.mpr ⟨e, he, h.symm⟩))
      simp [eq, none]
    · simp [eq, beq_eq_false_iff_ne.mpr eq]

theorem lookup_eq (nd : (xs.map Prod.fst).Nodup) (bound : ∀ e ∈ xs, e.2 < 16384) :
    lookup xs = gather xs := by
  funext i
  simp only [lookup, digit_eq nd bound, gather]
  cases xs.lookup i <;> simp

theorem permutation {p q : Nat → Nat} (h : ∀ i < k, p i < k ∧ q i < k ∧
    q (p i) = i ∧ p (q i) = i) : Permutation k p := by
  have nd : ((List.range k).map p).Nodup := by
    apply List.pairwise_map.mpr
    apply List.nodup_range.imp_of_mem
    intro i j hi hj ne eq
    apply ne
    rw [← (h i (List.mem_range.mp hi)).2.2.1, eq, (h j (List.mem_range.mp hj)).2.2.1]
  apply (List.perm_ext_iff_of_nodup nd List.nodup_range).mpr
  intro i
  simp only [List.mem_map, List.mem_range]
  constructor
  · rintro ⟨j, hj, rfl⟩
    exact (h j hj).1
  · intro hi
    exact ⟨q i, (h i hi).2.1, (h i hi).2.2.2⟩

/-- Archives emitted in increasing slot order need only adjacent
comparisons. A shuffled list can fall back to a full duplicate check. -/
def ordered : List Nat → Bool
  | i :: j :: xs => decide (i < j) && ordered (j :: xs)
  | _ => true

private theorem ordered_lt {xs : List Nat} (h : ordered xs = true) :
    xs.Pairwise (· < ·) := by
  induction xs with
  | nil => exact .nil
  | cons a xs ih =>
    cases xs with
    | nil => simp
    | cons b tail =>
      rw [ordered, Bool.and_eq_true, decide_eq_true_eq] at h
      have rest := ih h.2
      refine .cons (fun v hv => ?_) rest
      rcases List.mem_cons.mp hv with rfl | later
      · exact h.1
      · exact Nat.lt_trans h.1 ((List.pairwise_cons.mp rest).1 v later)

def unique (xs : List Nat) := ordered xs || decide xs.Nodup

theorem unique_iff {xs : List Nat} : unique xs = true ↔ xs.Nodup := by
  rw [unique, Bool.or_eq_true, decide_eq_true_eq]
  exact ⟨fun h => h.elim (fun inc => (ordered_lt inc).imp Nat.ne_of_lt) id, Or.inr⟩

end Table
end Quantization.Order.SIMD
