import Quantization.Pair.Repair

/-! # Checking an S8 to U8 rewrite on large weight files -/

namespace Quantization.ByteShift

def prefixOK (a b : ByteArray) : Nat → Bool
  | 0 => true
  | n + 1 =>
    if ha : n < a.size then
      if hb : n < b.size then ((a[n] ^^^ 128) == b[n]) && prefixOK a b n
      else false
    else false

def check (a b : ByteArray) : Bool := (a.size == b.size) && prefixOK a b a.size

theorem code (x : UInt8) : ((x ^^^ 128).toNat : Int) = x.toInt8.toInt + 128 := by
  obtain ⟨⟨i⟩⟩ := x
  revert i
  decide +kernel

variable {a b z t : ByteArray} {n i j : Nat}

theorem bytes (h : prefixOK a b n = true) (hi : i < n)
    (ha : i < a.size) (hb : i < b.size) : a[i] ^^^ 128 = b[i] := by
  induction n with
  | zero => omega
  | succ n ih =>
    rw [prefixOK] at h
    split at h
    · split at h
      · rw [Bool.and_eq_true, beq_iff_eq] at h
        rcases Nat.lt_or_eq_of_le (Nat.le_of_lt_succ hi) with lt | rfl
        · exact ih h.2 lt
        · exact h.1
      · contradiction
    · contradiction

theorem size (h : check a b = true) : a.size = b.size := by
  simp only [check, Bool.and_eq_true, beq_iff_eq] at h
  exact h.1

theorem shifted (h : check a b = true) (hi : i < a.size) :
    ((b[i]'(by rw [← size h]; exact hi)).toNat : Int) = a[i].toInt8.toInt + 128 := by
  have hi' := hi
  rw [size h] at hi'
  simp only [check, Bool.and_eq_true] at h
  rw [← bytes h.2 hi hi hi', code]

/-- Independent offsets model a broadcast or per-channel zero point. -/
theorem centered (hw : check a b = true) (hz : check z t = true)
    (hi : i < a.size) (hj : j < z.size) :
    ((b[i]'(by rw [← size hw]; exact hi)).toNat : Int) -
    ((t[j]'(by rw [← size hz]; exact hj)).toNat : Int) =
      a[i].toInt8.toInt - z[j].toInt8.toInt := by
  rw [shifted hw hi, shifted hz hj]
  omega

/-- Every dot, including partial reductions, has the same exact value. -/
theorem dot (hw : check a b = true) (hz : check z t = true)
    (xs : List (Int × Fin a.size × Fin z.size)) :
    (xs.map fun ⟨x, i, j⟩ =>
      x * (((b[i.val]'(by rw [← size hw]; exact i.isLt)).toNat : Int) -
           ((t[j.val]'(by rw [← size hz]; exact j.isLt)).toNat : Int))).sum =
    (xs.map fun ⟨x, i, j⟩ =>
      x * (a[i.val].toInt8.toInt - z[j.val].toInt8.toInt)).sum := by
  congr 1
  apply List.map_congr_left
  rintro ⟨x,i,j⟩ _
  exact congrArg (x * ·) (centered hw hz i.isLt j.isLt)

end Quantization.ByteShift
