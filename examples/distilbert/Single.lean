import Quantization.Pair.Column
import Quantization.Pair.Head
import Quantization.Linear.Bytes
import Quantization.Linear.Bounds

/-!
# Replace exactly one widened pair in a column by a saturating pair

The activation row and weight column use increasing K order. The arithmetic
is independent of how the graph produced those bytes. The two pairs of
binary32 logits are separate observations at the classifier boundary.
-/

namespace SST2.Single
open Quantization Quantization.Pair Quantization.Linear.Radix

def signExtend (b : Nat) : Int :=
  if b < 128 then b else (b : Int) - 256

def block (a w i : Nat) : Block :=
  ⟨byte a (2*i), byte a (2*i+1),
   signExtend (byte w (2*i)), signExtend (byte w (2*i+1))⟩

theorem block_bytes (a w i : Nat) : (block a w i).valid := by
  unfold Block.valid U8 S8 block byte signExtend
  dsimp only
  split <;> split <;> omega

def blocks (a w count : Nat) := (List.range count).map (block a w)

/-- The same source zero-point correction is applied after the sum.
Only the selected pair uses the saturating operator. -/
def splice (z : Int) (pre : List Block) (event : Block) (post : List Block) :=
  (pre.map unbounded).sum + rawPair event + (post.map unbounded).sum -
  z * Linear.col ((pre ++ event :: post).flatMap Block.lanes)

theorem splice_eq (z : Int) (pre : List Block) (t : Block) (post : List Block) :
    splice z pre t post = ideal z 0 (pre ++ t :: post) + errorAt t := by
  rw [← corrected_unbounded]
  simp only [splice, Pair.corrected, List.map_append, List.sum_append, List.map_cons, List.sum_cons]
  change _ = _ + (rawPair t - unbounded t)
  omega

def injected (z : Int) (a w i right : Nat) :=
  splice z (blocks a w i) (block a w i)
    ((List.range right).map fun j => block a w (i + 1 + j))

theorem injected_eq (z : Int) (a w i right : Nat) :
    injected z a w i right =
      ideal z 0 (blocks a w (i+1+right)) + errorAt (block a w i) := by
  rw [injected, splice_eq]
  have h : blocks a w (i+1+right) = blocks a w i ++ block a w i ::
      ((List.range right).map fun j => block a w (i+1+j)) := by
    simp only [blocks, List.range_add (n := i+1), List.range_succ, List.map_append,
      List.map_cons, List.append_assoc, List.cons_append, List.nil_append,
      List.map_map, Function.comp_def]
  rw [h]

section
open Linear

/-- The diagnostic graph multiplies a pair correction by a binary token
mask, then a one-hot column mask, and finally adds it to a widened dot. -/
def SafeUpdate (a w : Nat) (z : Int) : Prop :=
  let ts := blocks a w 384
  let t := block a w 351
  AllPartials (params z 0) (ts.flatMap Block.lanes) ∧
  Fits32 (t.x * t.b) ∧ Fits32 (t.y * t.c) ∧ Fits32 (unbounded t) ∧ Fits32 (errorAt t) ∧
  ∀ mask column : Int, (mask = 0 ∨ mask = 1) → (column = 0 ∨ column = 1) →
    Fits32 (errorAt t * mask) ∧ Fits32 (errorAt t * mask * column) ∧
    Fits32 (ideal z 0 ts + errorAt t * mask * column)

/-- Applies to every possible 768-byte row and signed column, including
all U8 activation zero points. The pure integer Add is safe for either
selector value. -/
theorem update_safe (a w : Nat) {z : Int} (hz : U8 z) : SafeUpdate a w z := by
  let ts := blocks a w 384
  let t := block a w 351
  let s : Shape := ⟨.u8, .s8, 768, 3072, ⟨0,255⟩, ⟨0,0⟩, ⟨0,0⟩⟩
  have typed : Typed (params z 0) (ts.flatMap Block.lanes) := by
    intro lane mem
    obtain ⟨u, hu, hi⟩ := List.mem_flatMap.mp mem
    obtain ⟨i, _, rfl⟩ := List.mem_map.mp hu
    obtain ⟨x, y, b, c⟩ := block_bytes a w i
    simp only [Block.lanes, List.mem_cons, List.not_mem_nil, or_false] at hi
    rcases hi with rfl | rfl
    · exact ⟨x, b⟩
    · exact ⟨y, c⟩
  have len : (ts.flatMap Block.lanes).length ≤ s.k := by
    have size (xs : List Block) : (xs.flatMap Block.lanes).length = 2 * xs.length := by
      induction xs with
      | nil => simp
      | cons u xs ih => simp [Block.lanes, ih, Nat.mul_add]
    rw [size]
    simp [ts, blocks, s]
  have safe : s.Safe := by decide +kernel
  have covers : s.covers (params z 0) :=
    ⟨rfl, rfl, hz, ⟨Int.le_refl 0, Int.le_refl 0⟩, ⟨Int.le_refl 0, Int.le_refl 0⟩⟩
  refine ⟨safe.partials covers typed len, ?_⟩
  have bounds := Shape.output_bounds covers typed len
  rw [show s.bias.lo - s.limit = -25067520 by decide +kernel,
      show s.bias.hi + s.limit = 25067520 by decide +kernel] at bounds
  change -25067520 ≤ ideal z 0 ts ∧ ideal z 0 ts ≤ 25067520 at bounds
  obtain ⟨hx, hy, hb, hc⟩ : t.valid := block_bytes a w 351
  have p := envelope (b := t.b) (m := 255) hx
  have q := envelope (b := t.c) (m := 255) hy
  have pair : -65280 ≤ unbounded t ∧ unbounded t ≤ 64770 := by
    unfold S8 at hb hc
    unfold unbounded
    omega
  have delta : -32003 ≤ errorAt t ∧ errorAt t ≤ 32512 := by
    change -32003 ≤ saturate (unbounded t) - unbounded t ∧
      saturate (unbounded t) - unbounded t ≤ 32512
    unfold saturate
    omega
  unfold S8 at hb hc
  change Fits32 (t.x * t.b) ∧ Fits32 (t.y * t.c) ∧ Fits32 (unbounded t) ∧ Fits32 (errorAt t) ∧
    ∀ mask column : Int, (mask = 0 ∨ mask = 1) → (column = 0 ∨ column = 1) →
      Fits32 (errorAt t * mask) ∧ Fits32 (errorAt t * mask * column) ∧
      Fits32 (ideal z 0 ts + errorAt t * mask * column)
  unfold Fits32
  refine ⟨by omega, by omega, by omega, by omega, ?_⟩
  rintro m c (rfl | rfl) (rfl | rfl) <;> simp only [Int.mul_zero, Int.mul_one] <;> omega

end

/-- A finite classifier observation. Class zero wins ties. -/
def winner (neg pos : Nat) : Nat :=
  (ArgMax.first fun k : Fin 2 => Head.decode32 (if k = 0 then neg else pos)).val

structure Observation where
  a : Nat
  w : Nat
  source : Nat
  target : Nat
  token : Nat
  label : Nat
  z : Int
  before : Int
  after : Int
  pairSum : Int
  word : Int
  fullColumn : Int
  overflows : Nat
  originalNeg : Nat
  originalPos : Nat
  changedNeg : Nat
  changedPos : Nat

-- Node 236, K indices 702 and 703. The column has 384 adjacent pairs.
def Observation.matches (o : Observation) : Prop :=
  o.a < 2^(8*768) ∧ o.w < 2^(8*768) ∧ o.z = 240 ∧
  unbounded (block o.a o.w 351) = o.pairSum ∧ o.pairSum > 32767 ∧
  rawPair (block o.a o.w 351) = o.word ∧ o.word = 32767 ∧
  ideal o.z 0 (blocks o.a o.w 384) = o.before ∧
  o.after = o.before + o.word - o.pairSum ∧ o.after ≠ o.fullColumn ∧
  Pair.corrected o.z 0 rawPair (blocks o.a o.w 384) = o.fullColumn ∧
  (blocks o.a o.w 384).countP (fun t => errorAt t != 0) = o.overflows ∧ o.overflows = 2 ∧
  o.source < 872 ∧ o.target < 872 ∧ o.source / 8 = o.target / 8 ∧ o.token < 64 ∧
  Head.finite32 o.originalNeg ∧ Head.finite32 o.originalPos ∧
  Head.finite32 o.changedNeg ∧ Head.finite32 o.changedPos ∧
  winner o.originalNeg o.originalPos = o.label ∧ winner o.changedNeg o.changedPos ≠ o.label

instance (o : Observation) : Decidable o.matches := by
  unfold Observation.matches
  infer_instance

/-- Replay a concrete observation. The post-intervention score bits are
data, with no theorem about evaluating the rest of the network. -/
theorem certify {o : Observation} (h : o.matches) :
    o.matches ∧ SafeUpdate o.a o.w o.z ∧ injected o.z o.a o.w 351 32 = o.after ∧
    o.after - o.before = o.word - o.pairSum ∧ o.after < o.before ∧
    o.after ≠ o.fullColumn := by
  refine ⟨h, update_safe o.a o.w ?_, ?_⟩
  · rw [h.2.2.1]
    decide
  rw [injected_eq]
  obtain ⟨_, _, _, ep, p, ew, w, eb, b, c, _⟩ := h
  rw [show 351+1+32 = 384 by rfl, eb,
      show errorAt (block o.a o.w 351) = rawPair (block o.a o.w 351) -
        unbounded (block o.a o.w 351) by rfl]
  omega

end SST2.Single
