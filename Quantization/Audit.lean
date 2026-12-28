import Quantization.Rescale

/-! The exhaustive signed-byte decision procedure used by the command line. -/

namespace Quantization

def bytes : List Int := (List.range 256).map (fun (i : Nat) => (i : Int) - 128)

theorem mem_bytes {x : Int} : x ∈ bytes ↔ Int8Value x := by
  simp only [bytes, List.mem_map, List.mem_range, Int8Value]
  constructor
  · rintro ⟨i, hi, he⟩
    omega
  · intro h
    exact ⟨(x + 128).toNat, by omega, by omega⟩

theorem bytes_length : bytes.length = 256 := by simp [bytes]

theorem bytes_nodup : bytes.Nodup := by
  unfold bytes List.Nodup
  rw [List.pairwise_map]
  exact List.nodup_range.imp (by intro a b h; omega)

namespace Params

def mismatches (p : Params) : List Int :=
  bytes.filter fun x => decide (p.onnx x ≠ p.tosa x)

def accept (p : Params) : Bool := p.valid && p.mismatches.isEmpty

theorem mem_mismatches (p : Params) (x : Int) :
    x ∈ p.mismatches ↔ Int8Value x ∧ p.onnx x ≠ p.tosa x := by
  simp only [mismatches, List.mem_filter, mem_bytes, decide_eq_true_eq]

theorem mismatches_nodup (p : Params) : p.mismatches.Nodup :=
  bytes_nodup.filter _

theorem first_witness {p : Params} {x : Int} (h : p.mismatches.head? = some x) :
    Int8Value x ∧ p.onnx x ≠ p.tosa x :=
  (mem_mismatches p x).mp (List.mem_of_mem_head? (Option.mem_def.mpr h))

theorem mismatches_empty (p : Params) :
    p.mismatches = [] ↔ ∀ x, Int8Value x → p.onnx x = p.tosa x := by
  simp [mismatches, List.filter_eq_nil_iff, mem_bytes]

/-- The executable gate is both sound and complete for arithmetic legality
    on the full input domain and equality of *observable signed-byte values*. -/
theorem accept_iff (p : Params) :
    p.accept = true ↔ p.Legal ∧ ∀ x, Int8Value x → p.onnx x = p.tosa x := by
  rw [accept, Bool.and_eq_true, valid_iff, List.isEmpty_iff, mismatches_empty]

/-- An optimizer may also use a narrower proven set of inputs. -/
theorem map_eq_iff (p : Params) (xs : List Int) (hx : ∀ x ∈ xs, Int8Value x) :
    xs.map p.onnx = xs.map p.tosa ↔ ∀ x ∈ xs, x ∉ p.mismatches := by
  rw [List.map_eq_map_iff]
  constructor
  · intro h x hmem
    rw [mem_mismatches]
    exact fun e => e.2 (h x hmem)
  · intro h x hmem
    exact Decidable.byContradiction fun hn =>
      h x hmem ((p.mem_mismatches x).mpr ⟨hx x hmem, hn⟩)

end Params

/-- Tensor data equivalence, assuming the same channel assignment on both
    sides. The caller supplies the layout/axis mapping and legal parameters. -/
theorem channels_safe {I : Type} (params : I → Params)
    (accepted : ∀ i, (params i).accept = true) (xs : I → Int)
    (hx : ∀ i, Int8Value (xs i)) :
    (fun i => (params i).onnx (xs i)) = (fun i => (params i).tosa (xs i)) := by
  funext i
  exact ((Params.accept_iff _).mp (accepted i)).2 _ (hx i)

end Quantization
