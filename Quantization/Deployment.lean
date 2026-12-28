import Quantization.Pair.Order
import Quantization.Pair.ByteShift
import Quantization.Linear.Bounds

/-!
# Checking a mixed signed / unsigned decoder export

One site describes a static row-major signed matrix in the source and the
actual replacement operand, including both zero-point arrays. An activation
and zero point can change on every invocation. The certificate does not
assume that calibration data or prompts cover the possible activations.
-/

namespace Quantization.Deployment

open Linear Pair

inductive Route
  | signed (order : Array Nat)
  | unsigned

structure Site where
  index : Nat
  m : Nat
  n : Nat
  w : ByteArray
  v : ByteArray
  oldZ : ByteArray
  newZ : ByteArray
  route : Route

structure Request where
  row : ByteArray
  zero : UInt8
  column : Nat

/-- A reduction scheduler may reorder the widened i16 results or tile
    the U8 kernel. Neither choice may drop, add or duplicate operands. -/
structure Schedule where
  signed : List Int → List Int
  unsigned : List Lane → List (List Lane)
  products : ∀ xs, (signed xs).Perm xs
  tiles : ∀ xs, (unsigned xs).flatten.Perm xs

def sequential : Schedule :=
  ⟨id, (fun xs => [xs]), fun _ => .refl _, fun xs => by simp⟩

namespace Site

variable (s : Site) (r : Request)

def shape : Prop :=
  0 < s.m ∧ s.m ≤ 8192 ∧ 0 < s.n ∧ s.w.size = 2*s.m*s.n ∧
    (s.oldZ.size = 1 ∨ s.oldZ.size = s.n)

instance : Decidable s.shape := by unfold shape; infer_instance

def emptyOffsets : Bool :=
  (List.range s.oldZ.size).all fun i => s.oldZ[i]? == some 0

def gate (w v : ByteArray) (m n : Nat) (oldZ newZ : ByteArray) : Route → Bool
  | .signed p =>
    p.size == 2*m && oldZ.data == newZ.data && Order.verifyClean w v m n (p.getD · 0)
  | .unsigned => ByteShift.check oldZ newZ && ByteShift.check w v

def check : Bool :=
  decide s.shape && s.emptyOffsets && gate s.w s.v s.m s.n s.oldZ s.newZ s.route

def legal : Prop := r.row.size = 2*s.m ∧ r.column < s.n

instance : Decidable (s.legal r) := by unfold legal; infer_instance

def offset (j : Nat) : Nat := if s.oldZ.size = 1 then 0 else j

def original : Int :=
  let b := (s.oldZ[s.offset r.column]?.getD 0).toInt8.toInt
  reference ⟨.u8,.s8,r.zero.toNat,b,0⟩
    ((List.range r.row.size).map (lanesAt r.row s.w s.n r.column))

def recoded : Params :=
  let j := if s.newZ.size = 1 then 0 else r.column
  ⟨.u8, .u8, r.zero.toNat, (s.newZ[j]?.getD 0).toNat, 0⟩

def lane (i : Nat) : Lane :=
  ((r.row[i]?.getD 0).toNat, (s.v[i*s.n + r.column]?.getD 0).toNat)

def data : List Lane := (List.range r.row.size).map (s.lane r)

/-- Observable value of the actual signed operands or the U8 word kernel. -/
def compiled (sched : Schedule) : Word :=
  match s.route with
  | .signed p =>
    let blocks := Order.rewritten r.row s.v s.m s.n r.column (p.getD · 0)
    execute r.zero.toNat blocks (sched.signed (pieces rawPass blocks))
  | .unsigned =>
    kernel (s.recoded r) (sched.unsigned (s.data r))
      (w32 (centeredCol (s.recoded r) (s.data r)))

private theorem octet (b : UInt8) : U8 b.toNat := by
  have := b.toNat_lt
  unfold U8
  omega

theorem offset_lt (h : s.shape) (hr : s.legal r) :
    s.offset r.column < s.oldZ.size := by
  unfold shape at h
  unfold legal at hr
  unfold offset
  split <;> omega

theorem original_eq (h : s.shape) (hz : s.emptyOffsets = true) (hr : s.legal r) :
    s.original r = reference (params r.zero.toNat 0)
      ((List.range r.row.size).map (lanesAt r.row s.w s.n r.column)) := by
  simp only [emptyOffsets, List.all_eq_true, List.mem_range, beq_iff_eq] at hz
  unfold original
  rw [hz _ (s.offset_lt r h hr)]
  rfl

theorem recoded_exact (h : s.shape) (hr : s.legal r)
    (hw : ByteShift.check s.w s.v = true) (hz : ByteShift.check s.oldZ s.newZ = true) :
    reference (s.recoded r) (s.data r) = s.original r := by
  have hj := s.offset_lt r h hr
  have hj' := hj
  rw [ByteShift.size hz] at hj'
  have hj'' : (if s.newZ.size = 1 then 0 else r.column) = s.offset r.column := by
    rw [← ByteShift.size hz]
    rfl
  simp only [original, recoded, hj'', data, reference, dot, List.map_map, Function.comp_def]
  congr 2
  apply List.map_congr_left
  intro i hi
  have hi' := List.mem_range.mp hi
  rw [hr.1] at hi'
  have he := Assignment.offset_lt h.2.2.2.1 hi' hr.2
  have he' := he
  rw [ByteShift.size hw] at he'
  unfold lane lanesAt
  simp only [getElem?_pos s.oldZ (s.offset r.column) hj,
    getElem?_pos s.newZ (s.offset r.column) hj', getElem?_pos s.v (i*s.n + r.column) he',
    Assignment.weight_eq h.2.2.2.1 hi' hr.2, Option.getD_some]
  rw [ByteShift.centered hw hz he hj]

def envelope32 : Shape := ⟨.u8, .u8, 16384, 1, ⟨0,255⟩, ⟨0,255⟩, ⟨0,0⟩⟩

theorem unsigned_safe (h : s.shape) (hr : s.legal r) (sched : Schedule) :
    AllPartials (s.recoded r) (s.data r) ∧
    (kernel (s.recoded r) (sched.unsigned (s.data r))
      (w32 (centeredCol (s.recoded r) (s.data r)))).toInt =
        reference (s.recoded r) (s.data r) := by
  have hs : envelope32.Safe := by decide +kernel
  apply hs.correct _ _ _ (sched.tiles _)
  · exact ⟨rfl, rfl, octet _, octet _, Int.le_refl 0, Int.le_refl 0⟩
  · intro t ht
    obtain ⟨i, _, rfl⟩ := List.mem_map.mp ht
    exact ⟨octet _, octet _⟩
  · rw [data, List.length_map, List.length_range, hr.1]
    change 2*s.m ≤ 16384
    have := h.2.1
    omega

theorem correct (h : s.check = true) (hr : s.legal r) (sched : Schedule) :
    (s.compiled r sched).toInt = s.original r := by
  simp only [check, Bool.and_eq_true, decide_eq_true_eq] at h
  obtain ⟨⟨hs, hz⟩, ok⟩ := h
  unfold compiled
  cases route : s.route with
  | signed p =>
    simp only [route, gate, Bool.and_eq_true] at ok
    rw [s.original_eq r hs hz hr]
    exact Order.from_clean_bytes ok.2 r.row hr.1 hr.2 (octet _) (sched.products _)
  | unsigned =>
    simp only [route, gate, Bool.and_eq_true] at ok
    exact (s.unsigned_safe r hs hr sched).2.trans (s.recoded_exact r hs hr ok.2 ok.1)

end Site
end Quantization.Deployment
