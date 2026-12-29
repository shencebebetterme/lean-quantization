import Quantization.Measured

/-!
Recorded runtime sweeps for one signed-byte DQ → Q edge. Each backend
runs a cyclic ramp covering every code and its reversal. All positions,
including repeated occurrences of the same code, are part of the evidence.
-/
namespace Quantization.Measured

/-- Positive normal binary32 scale, in units of 2^(-150). -/
def scaleUnits (bits : Nat) : Nat :=
  (2^23 + bits % 2^23) * 2^(bits / 2^23)

/-- Literal byte buffers in the certificate use little-endian packing and
signed two's-complement interpretation. The length retains leading zeros. -/
def signedCode (packed i : Nat) : Int :=
  let b := (packed >>> (8*i)) % 256
  if b < 128 then Int.ofNat b else Int.ofNat b - 256

def decodeCodes (n packed : Nat) := (List.range n).map (signedCode packed)

theorem decode_at {i n : Nat} (packed : Nat) (hi : i < n) :
    (decodeCodes n packed)[i]? = some (signedCode packed i) := by
  simp [decodeCodes, hi]

def sweep (lanes : Nat) (xs : List Int) : List Int :=
  let count := lanes * ((255 + lanes) / lanes)
  let tail := count - 256
  let ramp := xs ++ ((List.replicate ((tail + 255) / 256) xs).flatten.take tail)
  ramp ++ ramp.reverse

theorem sweep_map (n : Nat) (xs : List Int) (f : Int → Int) :
    sweep n (xs.map f) = (sweep n xs).map f := by
  simp [sweep]

theorem sweep_mem {n : Nat} {xs : List Int} {x : Int} (h : x ∈ sweep n xs) : x ∈ xs := by
  simp only [sweep, List.mem_append, List.mem_reverse] at h
  rcases h.elim id id with hx | tail
  · exact hx
  obtain ⟨ys, hy, hx⟩ := List.mem_flatten.mp (List.mem_of_mem_take tail)
  exact (List.mem_replicate.mp hy).2 ▸ hx

set_option maxRecDepth 4096 in
theorem table_lookup (ys : Vector Int 256) : bytes.map (lookup ys) = ys.toList := by
  apply List.ext_getElem (by simp [bytes_length])
  intro i hi hy
  rw [List.getElem_map, lookup, List.getD_eq_getElem?_getD,
    show (bytes[i] + 128).toNat = i by simp [bytes], List.getElem?_eq_getElem hy]
  rfl

structure Trace where
  shape : List Nat
  inputScale : Nat
  outputScale : Nat
  iz : Int
  oz : Int
  inputs : List Int
  reference : List Int
  disabled : List Int
  enabled : List Int
  target : Option (List Int)

namespace Trace

def sourceOK (t : Trace) (ys : Vector Int 256) : Bool :=
  t.shape.all (· > 0) &&
  [t.inputScale, t.outputScale].all (fun b => 0x00800000 ≤ b && b < 0x7f800000) &&
  decide (Int8Value t.iz ∧ Int8Value t.oz) && ys.toList.all (fun y => decide (Int8Value y)) &&
  decide (t.inputs = sweep t.shape.prod bytes) &&
  decide (t.reference = sweep t.shape.prod ys.toList) &&
  decide (t.disabled = t.reference) && decide (t.enabled = t.reference)

/-- The recorded data check covers the entire code domain. -/
theorem coverage {t : Trace} {ys : Vector Int 256} (h : t.sourceOK ys = true) :
    ∀ x, Int8Value x → x ∈ t.inputs := by
  simp only [sourceOK, Bool.and_eq_true, decide_eq_true_eq] at h
  intro x hx
  rw [h.1.1.1.2]
  exact List.mem_append_left _ (List.mem_append_left _ (mem_bytes.mpr hx))

theorem source_rows {t : Trace} {ys : Vector Int 256} (h : t.sourceOK ys = true) :
    t.reference = t.inputs.map (lookup ys) ∧
    t.disabled = t.inputs.map (lookup ys) ∧ t.enabled = t.inputs.map (lookup ys) := by
  simp only [sourceOK, Bool.and_eq_true, decide_eq_true_eq] at h
  rw [h.1.2, h.2, h.1.1.2, h.1.1.1.2, ← sweep_map, table_lookup]
  exact ⟨rfl, rfl, rfl⟩

/-- Validate a proposed multiplier by interval bounds on every code, then
check the separately measured TOSA trace against the ONNX observations. -/
def accept (t : Trace) (ys : Vector Int 256) (m : Int) (s : Nat) : Bool :=
  t.sourceOK ys && Fit.verifies (lookup ys) t.iz t.oz m s &&
  decide (t.target = some t.reference)

theorem solution {t : Trace} {ys : Vector Int 256} {m : Int} {s : Nat}
    (h : t.accept ys m s = true) : Fit.Solution (lookup ys) t.iz t.oz m s := by
  simp only [accept, Bool.and_eq_true] at h
  exact (Fit.verifies_iff ..).mp h.1.2

/-- Every recorded backend position agrees with 64-bit arithmetic under
the validated profile. The checker never takes a word result as input. -/
theorem word_at {t : Trace} {ys : Vector Int 256} {m : Int} {s i : Nat} {x : Int}
    (h : t.accept ys m s = true) (hi : t.inputs[i]? = some x) :
    let y := clip (-128) 127 ((wordScale32 (x - t.iz) m s).toInt + t.oz)
    t.reference[i]? = some y ∧ t.disabled[i]? = some y ∧ t.enabled[i]? = some y ∧
    t.target.bind (·[i]?) = some y := by
  have hx : Int8Value x := by
    have mem := List.mem_of_getElem? hi
    simp only [accept, sourceOK, Bool.and_eq_true, decide_eq_true_eq] at h
    rw [h.1.1.1.1.1.2] at mem
    exact mem_bytes.mp (sweep_mem mem)
  have word := word_matches (solution h) hx
  simp only [accept, Bool.and_eq_true, decide_eq_true_eq] at h
  obtain ⟨ref, off, on⟩ := source_rows h.1.1
  simp [word, h.2, ref, off, on, hi]

/-- Independently check a small obstruction across all legal shifts. -/
def reject (t : Trace) (ys : Vector Int 256) (xs : List Int) : Bool :=
  t.sourceOK ys && t.target.isNone && conflict (lookup ys) t.iz t.oz xs

theorem impossible {t : Trace} {ys : Vector Int 256} {xs : List Int}
    (h : t.reject ys xs = true) :
    ¬∃ s m, Fit.Solution (lookup ys) t.iz t.oz m s := by
  simp only [reject, Bool.and_eq_true] at h
  exact conflict_sound h.2

end Trace
end Quantization.Measured
