import Quantization.Deployment

/-!
# From heterogeneous projection proofs to autoregressive serving

The interface is a normalized list of nodes. Every opaque operator retains
its encoded payload, every projection retains its logical wires. A private
last-axis gather and its constant may be inlined into a projection's route.
Extraction from a file format and execution by a particular engine are
outside this theorem. The shared interpreter can include arbitrary
deterministic floating-point operations, branching and cache management.
-/

namespace Quantization.Deployment

inductive Node
  | opaqueOp (payload : String)
  | project (index : Nat) (wires : String)
  deriving DecidableEq

def Node.site : Node → Option Nat
  | .opaqueOp _ => none
  | .project i _ => some i

structure Plan where
  source : List Node
  target : List Node
  catalog : List Site

namespace Plan

variable (p : Plan)

/-- At least one projection, same ordered trace, one record per
    projection, and all its serialized operands accepted. -/
def check : Bool :=
  let ids := p.catalog.map Site.index
  decide (ids ≠ [] ∧ p.source = p.target ∧
    p.source.filterMap Node.site = ids ∧ ids.Nodup) &&
    p.catalog.all Site.check

theorem conditions (h : p.check = true) :
    (p.catalog.map Site.index ≠ [] ∧ p.source = p.target ∧
      p.source.filterMap Node.site = p.catalog.map Site.index ∧
      (p.catalog.map Site.index).Nodup) ∧ ∀ s ∈ p.catalog, s.check = true := by
  simpa only [check, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true] using h

def lookup (i : Nat) := p.catalog.find? (fun s => s.index == i)

theorem covered (h : p.check = true) {i : Nat} {w : String}
    (hn : Node.project i w ∈ p.source) :
    ∃ s, p.lookup i = some s ∧ s.index = i ∧ s.check = true := by
  have ok := p.conditions h
  have mem : i ∈ p.catalog.map Site.index := by
    rw [← ok.1.2.2.1]
    exact List.mem_filterMap.mpr ⟨_, hn, rfl⟩
  obtain ⟨s, hs, hi⟩ := List.mem_map.mp mem
  cases he : p.lookup i with
  | none =>
    have bad := List.find?_eq_none.mp he s hs
    exact False.elim (bad (beq_iff_eq.mpr hi))
  | some t =>
    have hi' : (t.index == i) = true := List.find?_some (p := fun s : Site => s.index == i) he
    exact ⟨t, rfl, beq_iff_eq.mp hi',
           ok.2 t (List.mem_of_find?_eq_some he)⟩

end Plan

structure BatchRow where
  bytes : ByteArray
  zero : UInt8

/-- Batch shape and every activation may depend on the entire accumulated
    state. A failed input shape returns none on both paths. -/
structure Context (σ : Type) where
  op : String → σ → σ
  read : String → σ → List BatchRow
  write : String → Option (List (List Int)) → σ → σ

abbrev Compute := Site → Request → Int

def matrix (f : Compute) (s : Site) (rows : List BatchRow) : Option (List (List Int)) :=
  rows.mapM fun a => (List.range s.n).mapM fun j =>
    let r : Request := ⟨a.bytes, a.zero, j⟩
    if s.legal r then some (f s r) else none

/-- The scheduler is free to depend on all the actual inputs. -/
abbrev Scheduler := Site → Request → Schedule

def deployed (policy : Scheduler) : Compute := fun s r => (s.compiled r (policy s r)).toInt

theorem matrix_eq (s : Site) (ok : s.check = true) (policy : Scheduler)
    (rows : List BatchRow) :
    matrix (deployed policy) s rows = matrix Site.original s rows := by
  unfold matrix
  congr 1
  funext a
  congr 1
  funext j
  dsimp only
  split
  · rename_i h
    exact congrArg some (s.correct _ ok h _)
  · rfl

namespace Plan

variable {σ : Type} (p : Plan) (ctx : Context σ)

def step (f : Compute) (state : σ) : Node → σ
  | .opaqueOp code => ctx.op code state
  | .project i w =>
    let result := (p.lookup i).bind fun s => matrix f s (ctx.read w state)
    ctx.write w result state

theorem step_eq (h : p.check = true) (policy : Scheduler) :
    p.step ctx (deployed policy) = p.step ctx Site.original := by
  funext state node
  cases node with
  | opaqueOp => rfl
  | project i w =>
    simp only [step]
    cases he : p.lookup i with
    | none => rfl
    | some s =>
      have ok := (p.conditions h).2 s (List.mem_of_find?_eq_some he)
      simp only [Option.bind_some, matrix_eq s ok]

/-- Includes the state just before any KV read, branch or token selection. -/
theorem prefix_eq (h : p.check = true) (policy : Scheduler) (start : σ) (k : Nat) :
    (p.target.take k).foldl (p.step ctx (deployed policy)) start =
      (p.source.take k).foldl (p.step ctx Site.original) start := by
  rw [p.step_eq ctx h, (p.conditions h).1.2.1]

def referenceStep (start : σ) : σ := p.source.foldl (p.step ctx Site.original) start
def targetStep (policy : Scheduler) (start : σ) : σ :=
  p.target.foldl (p.step ctx (deployed policy)) start

theorem graph_eq (h : p.check = true) (policy : Scheduler) :
    p.targetStep ctx policy = p.referenceStep ctx := by
  unfold targetStep referenceStep
  rw [p.step_eq ctx h, (p.conditions h).1.2.1]

end Plan

variable {σ α : Type}

/-- Each iteration may choose a new batch, keep any cache state, and
    terminate early. The final state is observable even on early stop. -/
def generate (forward : σ → σ) (choose : σ → Option (α × σ)) :
    Nat → σ → List α × σ
  | 0, state => ([], state)
  | fuel+1, state =>
    let out := forward state
    match choose out with
    | none => ([], out)
    | some (token, next) =>
      let tail := generate forward choose fuel next
      (token :: tail.1, tail.2)

theorem generate_eq (p : Plan) (h : p.check = true) (ctx : Context σ)
    (policy : Scheduler) (choose : σ → Option (α × σ)) (fuel : Nat) (start : σ) :
    generate (p.targetStep ctx policy) choose fuel start =
      generate (p.referenceStep ctx) choose fuel start := by
  rw [p.graph_eq ctx h]

end Quantization.Deployment
