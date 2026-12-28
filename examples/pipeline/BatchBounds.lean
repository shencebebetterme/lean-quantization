import Batch

/-!
# Exact i32 accumulation for the fixed-point classifier

An activation is at most 16. A weight is at most 8192 and each bias is
between -2^22 and 0. Bound a sum over any list of at most 64 products.
Every subtree of a reduction over the 64 features has at most 64 leaves.
-/

namespace DigitAudit.Batch

def valid (rows : List Row) : Bool :=
  rows.all fun r => r.1.toList.all (fun x => decide (x ≤ 16))

theorem valid_append (xs ys : List Row) :
    valid (xs ++ ys) = (valid xs && valid ys) :=
  List.all_append

abbrev Bounded (p : Parameters) : Prop :=
  ∀ j : Fin 10, (-4194304 ≤ (p.get j).2 ∧ (p.get j).2 ≤ 0) ∧
    ∀ k : Fin 64, (p.get j).1.get k ≤ 8192

theorem reads (data : List Row) (h : data.length = 1797) (ok : valid data = true)
    (r : Fin 1797) (k : Fin 64) :
    0 ≤ (images data h r).get k ∧ (images data h r).get k ≤ 16 := by
  have good := List.all_eq_true.mp ok _ (List.getElem_mem (l := data) (n := r.val) (by omega))
  have bound := of_decide_eq_true (List.all_eq_true.mp good _ (Vector.mem_toList_iff.mpr
    (Vector.getElem_mem k.isLt)))
  unfold images
  rw [pixel_get]
  constructor
  · exact Int.natCast_nonneg _
  · exact Int.ofNat_le.mpr bound

theorem sum_bound (f : Fin 64 → Int) (hf : ∀ k, 0 ≤ f k ∧ f k ≤ 131072)
    (xs : List (Fin 64)) (z : Int) :
    z ≤ xs.foldl (fun s k => s + f k) z ∧
    xs.foldl (fun s k => s + f k) z ≤ z + xs.length * 131072 := by
  induction xs generalizing z with
  | nil => simp
  | cons k rest ih =>
    rw [List.length_cons, List.foldl_cons]
    have step := ih (z + f k)
    have one := hf k
    omega

def partialSum (x : Image) (w : Weights) (j : Fin 10) (xs : List (Fin 64)) : Int :=
  xs.foldl (fun z k => z + x.get k * i32 (w j) k.val) 0

theorem partial_all (x : Image) (w : Weights) (j : Fin 10) :
    partialSum x w j (List.finRange 64) = dot x (w j) := by
  rw [dot, Fin.foldl_eq_finRange_foldl]
  rfl

variable {p : Parameters} {w : Weights} {b : ByteArray}

theorem product_bound (data : List Row) (h : data.length = 1797) (ok : valid data = true)
    (hp : Matches p w b) (hc : Bounded p) (r : Fin 1797) (j : Fin 10) (k : Fin 64) :
    0 ≤ (images data h r).get k * i32 (w j) k.val ∧
    (images data h r).get k * i32 (w j) k.val ≤ 131072 := by
  rw [← (hp j).2]
  obtain ⟨lo, hi⟩ := reads _ h ok r k
  have hw : ((p.get j).1.get k : Int) ≤ 8192 := Int.ofNat_le.mpr ((hc j).2 k)
  exact ⟨Int.mul_nonneg lo (Int.natCast_nonneg _),
    Int.le_trans (Int.mul_le_mul_of_nonneg_left hw lo)
      (Int.mul_le_mul_of_nonneg_right hi (by decide : (0 : Int) ≤ 8192))⟩

def Fits (s : Int) : Prop := (BitVec.ofInt 32 s).toInt = s

theorem fits_of_bound (s : Int) (lo : -4194304 ≤ s) (hi : s ≤ 8388608) : Fits s := by
  apply BitVec.toInt_ofInt_eq_self (by decide) <;> omega

theorem partial_bound (data : List Row) (h : data.length = 1797) (ok : valid data = true)
    (hp : Matches p w b) (hc : Bounded p) (r : Fin 1797) (j : Fin 10)
    (ks : List (Fin 64)) (hk : ks.length ≤ 64) :
    let s := partialSum (images data h r) w j ks
    0 ≤ s ∧ s ≤ 8388608 ∧ Fits s ∧ Fits (s + i32 b j.val) := by
  let s := partialSum (images data h r) w j ks
  obtain ⟨lo, hi⟩ : 0 ≤ s ∧ s ≤ 0 + (ks.length : Int) * 131072 :=
    sum_bound (fun k => (images data h r).get k * i32 (w j) k.val)
      (product_bound data h ok hp hc r j) ks 0
  have small : s ≤ 8388608 := by omega
  refine ⟨lo, small, fits_of_bound s (by omega) small, ?_⟩
  rw [← (hp j).1]
  have bias := (hc j).1
  apply fits_of_bound (s + (p.get j).2) <;> omega

end DigitAudit.Batch
