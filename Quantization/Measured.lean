import Quantization.Fit

/-!
Certificates about literal observations. A table stores the 256 output codes
in increasing signed-input order. Its provenance and the behavior of a
floating-point runtime are outside the statements below.
-/

namespace Quantization.Measured

/-- Position zero corresponds to input -128, position 255 to input 127.
    Outside the byte domain the fallback value is unobservable. -/
def lookup (ys : Vector Int 256) (x : Int) : Int :=
  ys.toList.getD (x + 128).toNat 0

theorem lookup_at (ys : Vector Int 256) {x : Int} (hx : Int8Value x) :
    lookup ys x = ys[(x + 128).toNat]'(by unfold Int8Value at hx; omega) := by
  have hl : (x + 128).toNat < ys.toList.length := by
    rw [Vector.length_toList]
    unfold Int8Value at hx
    omega
  rw [lookup, List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hl, Vector.getElem_toList]
  rfl

/-- Align the observations by position for linear-time replay of all
    disagreements with a mathematical comparator, such as Fit.ratio. -/
def differences (ys : Vector Int 256) (f : Int → Int) : List Int :=
  (bytes.zip ys.toList).filterMap fun (x, y) => if y = f x then none else some x

theorem mem_differences (ys : Vector Int 256) (f : Int → Int) (x : Int) :
    x ∈ differences ys f ↔ Int8Value x ∧ lookup ys x ≠ f x := by
  have hz : bytes.zip ys.toList = bytes.map fun i => (i, lookup ys i) := by
    apply List.ext_getElem (by simp [bytes_length])
    intro i h₁ h₂
    have hi : i < ys.toList.length := by simpa [bytes_length] using h₁
    have hn : i < bytes.length := by simpa only [List.length_map] using h₂
    have he : (bytes[i] + 128).toNat = i := by simp [bytes]
    rw [List.getElem_zip, List.getElem_map, lookup, he,
        List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hi]
    rfl
  simp only [differences, hz, List.mem_filterMap, List.mem_map]
  constructor
  · rintro ⟨_, ⟨i, hi, rfl⟩, h⟩
    split at h
    · contradiction
    · cases h
      exact ⟨mem_bytes.mp hi, by assumption⟩
  · rintro ⟨hx, h⟩
    exact ⟨_, ⟨x, mem_bytes.mpr hx, rfl⟩, ite_eq_right h⟩

/-- Replaying a single ordered output list avoids trusting the search
    procedure and avoids quadratic table indexing during kernel reduction. -/
theorem solution_of_table {ys : Vector Int 256} {p : Params} (hp : p.valid = true)
    (h : bytes.map p.tosa = ys.toList) :
    Fit.Solution (lookup ys) p.iz p.oz p.m p.s := by
  refine ⟨p.valid_iff.mp hp, ?_⟩
  intro x hx
  change p.tosa x = _
  have hl : (x + 128).toNat < 256 := by unfold Int8Value at hx; omega
  rw [lookup, ← h, List.getD_eq_getElem?_getD, bytes, List.getElem?_map,
      List.getElem?_map, List.getElem?_range hl]
  have he : ((x + 128).toNat : Int) - 128 = x := by unfold Int8Value at hx; omega
  exact congrArg p.tosa he.symm

/-- One can replace the arithmetic multiply-add-shift by its 64-bit
    counterpart under the same legality evidence. -/
theorem word_matches {ys : Vector Int 256} {iz oz m : Int} {s : Nat}
    (h : Fit.Solution (lookup ys) iz oz m s) {x : Int} (hx : Int8Value x) :
    clip (-128) 127 ((wordScale32 (x - iz) m s).toInt + oz) = lookup ys x := by
  rw [wordScale32_exact (h.1.2.2.2 x hx)]
  exact h.2 x hx

/-- Restrict the interval check to a proposed list of conflicting inputs.
    The endpoints in Params.valid still refer to the *whole* byte domain. -/
def conflict (want : Int → Int) (iz oz : Int) (xs : List Int) : Bool :=
  xs.all (fun x => decide (Int8Value x)) &&
  Fit.shifts.all fun s =>
    !(Params.mk 1 s iz oz).valid ||
    let i := Fit.constraints want iz oz s xs
    decide (i.hi < i.lo)

/-- No legal positive signed-int32 multiplier and shift at these zero points
    can match the full table if even a subset rules out all legal shifts. -/
theorem conflict_sound {want : Int → Int} {iz oz : Int} {xs : List Int}
    (h : conflict want iz oz xs = true) : ¬∃ s m, Fit.Solution want iz oz m s := by
  rintro ⟨s, m, hp, hfit⟩
  have hs := hp.2.2.2 0 (by decide)
  have hm := (Fit.multiplier_legal _ _ _ _).mp hp
  have hmem := (Fit.mem_shifts s).mpr ⟨hs.2.2.2.2.1, hs.2.2.2.2.2.1⟩
  simp only [conflict, Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq] at h
  have empty := h.2 s hmem
  simp only [hm.2, Bool.not_true, Bool.false_or, decide_eq_true_eq] at empty
  have covers := (Fit.constraints_iff want iz oz m s xs).mpr
    ⟨hm.1, fun x hx => hfit x (h.1 x hx)⟩
  unfold Fit.Interval.contains at covers
  omega

end Quantization.Measured
