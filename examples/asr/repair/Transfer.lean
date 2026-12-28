import Std

/-!
# What happens to utterances that originally matched?

Each aligned observation is a fixed target, the direct signed result and
the selective repair. Equality refers to the entire observed sequence.
Count mutually exclusive outcomes and relate them to the paired differences.
-/

namespace WhisperTransfer

structure Counts where
  kept : Nat
  restored : Nat
  lost : Nat
  stuck : Nat
  redirected : Nat
  deriving DecidableEq

def Counts.size (c : Counts) := c.kept + c.restored + c.lost + c.stuck + c.redirected
def Counts.before (c : Counts) := c.restored + c.stuck + c.redirected
def Counts.after (c : Counts) := c.lost + c.stuck + c.redirected
def Counts.changed (c : Counts) := c.restored + c.lost + c.redirected

variable {α : Type} [DecidableEq α]

abbrev Observation (α : Type) := α × α × α

def add (target direct repaired : α) (n : Counts) : Counts :=
  if direct = target then
    if repaired = target then {n with kept := n.kept+1} else {n with lost := n.lost+1}
  else if repaired = target then {n with restored := n.restored+1}
  else if repaired = direct then {n with stuck := n.stuck+1}
  else {n with redirected := n.redirected+1}

def measure : List (Observation α) → Counts
  | [] => ⟨0,0,0,0,0⟩
  | (target, direct, repaired) :: rest => add target direct repaired (measure rest)

/-- These comparisons use the same rows throughout. Lost matches count
    against the gain even if other utterances have a larger WER benefit. -/
def Accounted (xs : List (Observation α)) (n : Counts) : Prop :=
  measure xs = n ∧ n.size = xs.length ∧
  n.before = xs.countP (fun (u,d,_) => decide (d ≠ u)) ∧
  n.after = xs.countP (fun (u,_,p) => decide (p ≠ u)) ∧
  n.changed = xs.countP (fun (_,d,p) => decide (p ≠ d)) ∧
  n.before + n.lost = n.after + n.restored

theorem account (xs : List (Observation α)) (n : Counts) (h : measure xs = n) :
    Accounted xs n := by
  subst n
  induction xs with
  | nil => simp [Accounted, measure, Counts.size, Counts.before, Counts.after, Counts.changed]
  | cons x xs ih =>
    obtain ⟨u,d,p⟩ := x
    simp [Accounted, measure, Counts.size, Counts.before, Counts.after, Counts.changed,
      List.length_cons, List.countP_cons] at ih ⊢
    by_cases du : d = u
    · subst d
      by_cases pu : p = u <;> simp [add, pu] <;> omega
    by_cases pu : p = u
    · subst p
      simp [add, du, Ne.symm du]
      omega
    by_cases pd : p = d <;> simp [add, du, pu, pd] <;> omega

#print axioms account
end WhisperTransfer
