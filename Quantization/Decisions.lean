import Quantization.ArgMax

/-!
An executable first-index ArgMax gate on a nonempty row. The scan has
linear cost in the class count. The robustness flag quantifies over every
independent 0/+1 perturbation, even if the actual graph has fewer choices.
-/

namespace Quantization.ArgMax

variable {n : Nat}

private def prefer (f : Fin (n+1) → Int) (i j : Fin (n+1)) : Fin (n+1) :=
  if f i > f j ∨ (f i = f j ∧ i < j) then i else j

def scan (f : Fin (n+1) → Int) : Fin (n+1) :=
  Fin.foldl (n+1) (prefer f) 0

theorem scan_eq (f : Fin (n+1) → Int) : scan f = first f := by
  have left (i) : prefer f (first f) i = first f := by
    have h := first_spec f i
    unfold prefer
    split <;> omega
  have right (i) : prefer f i (first f) = first f := by
    have h := first_spec f i
    unfold prefer
    split <;> omega
  have keep (xs : List (Fin (n+1))) : xs.foldl (prefer f) (first f) = first f := by
    induction xs with
    | nil => rfl
    | cons i xs ih => rw [List.foldl_cons, left, ih]
  obtain ⟨pre, post, h⟩ := List.append_of_mem (List.mem_finRange (first f))
  rw [scan, Fin.foldl_eq_finRange_foldl, h, List.foldl_append, List.foldl_cons, right, keep]

def protectedByMargin (f : Fin (n+1) → Int) (w : Fin (n+1)) : Bool :=
  (List.finRange (n+1)).all fun i =>
    decide ((i < w → f i + 2 ≤ f w) ∧ (w < i → f i + 1 ≤ f w))

theorem margin_iff (f : Fin (n+1) → Int) :
    protectedByMargin f (scan f) = true ↔ ∀ g, OneSided f g → first g = first f := by
  rw [robust_iff, scan_eq, protectedByMargin, List.all_eq_true]
  simp only [List.mem_finRange, forall_const, decide_eq_true_eq]

structure Decision (k : Nat) where
  reference : Fin k
  direct : Fin k
  corrected : Fin k
  robust : Bool
  deriving Repr

def audit (p : Params) (x : Fin (n+1) → Int) : Decision (n+1) :=
  let f := fun i => p.onnx (x i)
  let winner := scan f
  ⟨winner, scan (fun i => p.tosa (x i)), scan (fun i => p.repaired (x i)),
    protectedByMargin f winner⟩

theorem audit_spec {p : Params} (hp : p.Legal) (x : Fin (n+1) → Int) :
    let f := fun i => p.onnx (x i)
    let g := fun i => p.tosa (x i)
    let row := audit p x
    row.reference = first f ∧ row.direct = first g ∧ row.corrected = row.reference ∧
    (row.direct ≠ row.reference ↔ Threat f g row.reference) ∧
    (row.robust = true ↔ ∀ scores, OneSided f scores → first scores = first f) := by
  dsimp only [audit]
  rw [margin_iff, scan_eq, scan_eq, scan_eq]
  exact ⟨rfl, rfl, repair_preserves (fun _ => p) (fun _ => hp) x,
    rescale_changes_iff (fun _ => p) (fun _ => hp) x, Iff.rfl⟩

theorem robust_same {p : Params} (hp : p.Legal) (x : Fin (n+1) → Int)
    (h : (audit p x).robust = true) : (audit p x).direct = (audit p x).reference := by
  obtain ⟨href, hdir, _, _, hr⟩ := audit_spec hp x
  rw [href, hdir]
  exact hr.mp h _ (fun i => Params.error hp (x i))

end Quantization.ArgMax
