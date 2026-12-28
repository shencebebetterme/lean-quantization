import Quantization.LiteGrid

/-!
# Translation across a residual network

A graph is a list of tensor writes. A static pass checks edges, zero points,
square feature sizes, channels, convolution bounds, residual scales and
global pooling. The dynamic theorem quantifies over all signed inputs and
all filters, biases and multipliers satisfying the supplied layer bounds.
The original and lowered graphs use the same connectivity.
-/

namespace Quantization.Lite.Graph

open Linear

inductive Stage
  | conv (f : Filter)
  | add (x y : Port) (dst : Nat) (a : Residual.Add)
  | mean (x : Port) (dst : Nat) (q : Scale) (oz : Int)
  deriving Repr

def Stage.inputs : Stage → List Port
  | .conv f => [f.input]
  | .add x y _ _ => [x, y]
  | .mean x .. => [x]

def Stage.out : Stage → Port
  | .conv f => f.out
  | .add x _ dst a => ⟨dst, x.side, x.channels, a.oz⟩
  | .mean x dst _ oz => ⟨dst, 1, x.channels, oz⟩

def Stage.Valid : Stage → Prop
  | .conv f => f.Valid
  | .add x y _ a =>
    a.Valid ∧ x.side = y.side ∧ x.channels = y.channels ∧ x.zero = a.lz ∧ y.zero = a.rz
  | .mean x _ q oz =>
    q.Valid ∧ x.Valid ∧ Code.s8.contains oz ∧ x.side * x.side * 255 < 1073741824

instance (s : Stage) : Decidable s.Valid := by
  cases s <;> unfold Stage.Valid <;> infer_instance

/-- The signed weight type is enforced by construction. Biases and
    per-channel scales are inspected only for real output channels. -/
def Stage.Fits (model : Parameters) : Stage → Prop
  | .conv f => ∀ c, c < f.conv.channels → (model f c).Fits f.conv
  | _ => True

def pool (x : Port) (src : Tensor) (ch : Nat) : List Int :=
  (List.range (x.side * x.side)).map fun j => (src ⟨j / x.side, j % x.side, ch⟩).val

theorem pool_typed (x : Port) (src : Tensor) (ch : Nat) :
    ∀ v ∈ pool x src ch, Code.s8.contains v := by
  intro v hv
  obtain ⟨j, _, rfl⟩ := List.mem_map.mp hv
  exact (src _).property

def Stage.eval (model : Parameters) (backend : Backend) (mem : Memory) (i : Point) : Stage → Int
  | .conv f => f.eval model backend mem i
  | .add x y _ a =>
    let u := (mem x.slot i).val
    let v := (mem y.slot i).val
    match backend with
    | .source => a.eval u v
    | .tosa t _ => a.lower t u v
  | .mean x _ q oz =>
    let xs := pool x (mem x.slot) i.channel
    match backend with
    | .source => q.eval (Mean.sourceSum xs x.zero) oz (-128) 127
    | .tosa t _ => q.lower t (Mean.targetSum xs x.zero) oz (-128) 127

theorem Stage.correct {s : Stage} (hs : s.Valid) {model : Parameters} (hm : s.Fits model)
    (mem : Memory) (i : Point) (hi : s.out.has i) (t : Target) (plan : Option Schedule) :
    s.eval model (.tosa t plan) mem i = s.eval model .source mem i := by
  cases s with
  | conv f => exact Filter.correct hs (hm i.channel hi.2.2) mem t plan
  | add x y _ a =>
    exact (Residual.Add.Valid.correct hs.1 t (mem x.slot i).property (mem y.slot i).property).2
  | mean x _ q oz =>
    refine Mean.correct hs.1 t oz (pool_typed x (mem x.slot) i.channel) hs.2.1.2.2 ?_
    simpa only [pool, List.length_map, List.length_range] using hs.2.2.2

/-- Tensor IDs are never reused in an accepted program. Out-of-range
    coordinates receive a fixed dummy value and cannot be padding inputs. -/
def Stage.write (model : Parameters) (backend : Backend) (mem : Memory) (s : Stage) : Memory :=
  fun slot i =>
    if slot = s.out.slot then
      if s.out.has i then store (s.eval model backend mem i) else store 0
    else mem slot i

theorem Stage.write_eq {s : Stage} (hs : s.Valid) {model : Parameters} (hm : s.Fits model)
    (mem : Memory) (t : Target) (plan : Option Schedule) :
    s.write model (.tosa t plan) mem = s.write model .source mem := by
  funext slot i
  unfold write
  split
  · split
    · exact congrArg store (Stage.correct hs hm mem i ‹_› t plan)
    · rfl
  · rfl

def verify (known : List Port) : List Stage → Bool
  | [] => true
  | s :: rest =>
    decide s.Valid && decide s.out.Valid &&
    s.inputs.all (fun p => decide (p ∈ known)) &&
    decide (s.out.slot ∉ known.map Port.slot) &&
    verify (s.out :: known) rest

theorem verify_step (known : List Port) (s : Stage) (rest : List Stage) :
    verify known (s :: rest) = true ↔
      (((s.Valid ∧ s.out.Valid) ∧ ∀ p ∈ s.inputs, p ∈ known) ∧
        s.out.slot ∉ known.map Port.slot) ∧ verify (s.out :: known) rest = true := by
  simp only [verify, Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq]

def Fits (program : List Stage) (model : Parameters) : Prop := ∀ s ∈ program, s.Fits model

theorem verified {program : List Stage} {known : List Port} (h : verify known program = true) :
    ∀ s ∈ program, s.Valid := by
  induction program generalizing known with
  | nil => simp
  | cons s rest ih =>
    have hs := (verify_step known s rest).mp h
    exact List.forall_mem_cons.mpr ⟨hs.1.1.1.1, ih hs.2⟩

/-- Certification cannot succeed by imposing impossible parameter bounds. -/
theorem realizable {program : List Stage} {known : List Port} (h : verify known program = true) :
    ∃ model, Fits program model := by
  refine ⟨fun f _ => ⟨fun _ => store 0, f.conv.biasLo, ⟨1073741824, 1⟩⟩, ?_⟩
  intro s hs
  have safe := verified h s hs
  cases s with
  | conv f =>
    intro _ _
    exact ⟨Int.le_refl _, safe.1.1.2.2.2.2.1, by change Scale.Valid ⟨1073741824, 1⟩; decide⟩
  | add | mean => trivial

def run (model : Parameters) (backend : Backend) : List Stage → Memory → Memory
  | [], mem => mem
  | s :: rest, mem => run model backend rest (s.write model backend mem)

/-- Every tensor agrees, including skip connections read by later ADDs.
    A plan can be omitted for direct TOSA dot products, or supplied to
    use the proven blocked i32 kernel for every convolution. -/
theorem run_eq {program : List Stage} {known : List Port} (h : verify known program = true)
    {model : Parameters} (hm : Fits program model) (mem : Memory) (t : Target)
    (plan : Option Schedule) :
    run model (.tosa t plan) program mem = run model .source program mem := by
  induction program generalizing known mem with
  | nil => rfl
  | cons s rest ih =>
    have hs := (verify_step known s rest).mp h
    have hm' := List.forall_mem_cons.mp hm
    rw [run, run, Stage.write_eq hs.1.1.1.1 hm'.1]
    exact ih hs.2 hm'.2 _

/-- No assumptions about the contents of uninitialized slots. -/
def Agrees (ports : List Port) (a b : Memory) : Prop := ∀ p ∈ ports, a p.slot = b p.slot

theorem Stage.reads {s : Stage} {mem mem' : Memory} (h : Agrees s.inputs mem mem')
    (model : Parameters) (backend : Backend) (i : Point) :
    s.eval model backend mem i = s.eval model backend mem' i := by
  cases s with
  | conv f =>
    have hx := h f.input (by simp [inputs])
    simp only [eval, Filter.eval, hx]
  | add x y _ _ =>
    have hx := h x (by simp [inputs])
    have hy := h y (by simp [inputs])
    simp only [eval, hx, hy]
  | mean x _ _ _ =>
    have hx := h x (by simp [inputs])
    simp only [eval, hx]

theorem Stage.agrees {s : Stage} {ports : List Port} (hs : ∀ p ∈ s.inputs, p ∈ ports)
    {mem mem' : Memory} (h : Agrees ports mem mem') (model : Parameters) (backend : Backend) :
    Agrees (s.out :: ports) (s.write model backend mem) (s.write model backend mem') := by
  have read : Agrees s.inputs mem mem' := fun p hp => h p (hs p hp)
  intro p hp
  funext i
  unfold write
  rw [Stage.reads read]
  split
  · rfl
  · have hp' : p ∈ ports := (List.mem_cons.mp hp).resolve_left (by rintro rfl; contradiction)
    rw [h p hp']

/-- Every read is justified by the declared input ports or an earlier write.
    This checks the data dependencies of the residual connections too. -/
theorem run_agrees {program : List Stage} {known : List Port} (h : verify known program = true)
    (model : Parameters) (backend : Backend) {mem mem' : Memory} (ha : Agrees known mem mem') :
    Agrees (program.map Stage.out ++ known)
      (run model backend program mem) (run model backend program mem') := by
  induction program generalizing known mem mem' with
  | nil => exact ha
  | cons s rest ih =>
    have hs := (verify_step known s rest).mp h
    have step := ih hs.2 (Stage.agrees hs.1.1.2 ha model backend)
    intro p hp
    apply step
    simp only [List.map_cons, List.cons_append, List.mem_cons, List.mem_append] at hp ⊢
    exact hp.elim (fun he => .inr (.inl he)) (Or.imp_right Or.inr)

/-- It suffices to share the input tensors, even if the two implementations
    start with different temporary storage. -/
theorem translate {program : List Stage} {known : List Port} (h : verify known program = true)
    {model : Parameters} (hm : Fits program model) {mem mem' : Memory}
    (ha : Agrees known mem mem') (t : Target) (plan : Option Schedule) :
    Agrees (program.map Stage.out)
      (run model (.tosa t plan) program mem) (run model .source program mem') := by
  rw [run_eq h hm]
  intro p hp
  exact run_agrees h model _ ha p (List.mem_append_left _ hp)

end Quantization.Lite.Graph
