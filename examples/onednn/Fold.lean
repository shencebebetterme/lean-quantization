import Quantization.Pair.Order

/-!
# Eliminate the shared activation gather after a gated feed-forward block

Stack all producer matrices vertically, so all their column indices refer to
one table. The hidden input rows and their zero point are arbitrary. The
pointwise function and the quantizer can implement any deterministic finite
arithmetic provided they depend only on their arguments. In particular the
quantizer can use both extrema over the entire batch and zero.
-/

namespace OneDNN.Fold
open Quantization Quantization.Linear Quantization.Pair Quantization.Assignment

private def same (w v : ByteArray) (p : Nat → Nat) (offset : Nat) : Nat → Bool
  | 0 => true
  | j+1 => w[offset + p j]? == v[offset+j]? && same w v p offset j

private theorem same_iff (w v : ByteArray) (p : Nat → Nat) (offset n : Nat) :
    same w v p offset n = true ↔ ∀ j < n, w[offset + p j]? = v[offset+j]? := by
  induction n with
  | zero => simp [same]
  | succ n ih =>
    rw [same, Bool.and_eq_true, beq_iff_eq, ih]
    constructor
    · intro h j hj
      rcases Nat.lt_or_eq_of_le (Nat.le_of_lt_succ hj) with lt|rfl
      · exact h.2 _ lt
      exact h.1
    exact fun h => ⟨h n (by omega), fun j hj => h j (by omega)⟩

def columns (w v : ByteArray) (m n : Nat) (p : Nat → Nat) : Bool :=
  decide (0 < m ∧ 0 < n ∧ w.size = 2*m*n ∧ v.size = w.size) &&
  ((List.range n).map p).isPerm (List.range n) &&
  ((List.range (2*m)).all fun i => same w v p (i*n) n)

variable {w v : ByteArray} {m n : Nat} {p : Nat → Nat}

theorem columns_spec (h : columns w v m n p = true) :
    Permutation n p ∧ w.size = 2*m*n ∧ v.size = 2*m*n ∧
      ∀ i < 2*m, ∀ j < n, weight v n i j = weight w n i (p j) := by
  simp only [columns, Bool.and_eq_true, decide_eq_true_eq, List.isPerm_iff, List.all_eq_true,
    List.mem_range, same_iff] at h
  obtain ⟨⟨⟨_, _, hw, hv⟩, perm⟩, eq⟩ := h
  have hp : Permutation n p := perm
  have hs := hv.trans hw
  refine ⟨hp, hw, hs, ?_⟩
  intro i hi j hj
  have e := eq i hi j hj
  rw [getElem?_pos w _ (offset_lt hw hi (hp.lt hj)), getElem?_pos v _ (offset_lt hs hi hj)] at e
  rw [weight_eq hs hi hj, weight_eq hw hi (hp.lt hj), Option.some.inj e]

theorem safe (h : columns w v m n p = true) (hw : Order.Clean w m n id) :
    Order.Clean v m n id := by
  intro i hi j hj
  obtain ⟨hp, _, _, bytes⟩ := columns_spec h
  simp only [id_eq]
  rw [bytes (2*i) (by omega) j hj, bytes (2*i+1) (by omega) j hj]
  exact hw i hi _ (hp.lt hj)

def projection (w : ByteArray) (n start : Nat) (z : Int) (a : ByteArray) (j : Nat) : Int :=
  reference (params z 0) ((List.range a.size).map fun i =>
    ((a[i]?.getD 0).toNat, weight w n (start+i) j))

theorem projected (h : columns w v m n p = true) (z : Int) {a : ByteArray} {start j : Nat}
    (hstart : start+a.size ≤ 2*m) (hj : j < n) :
    projection v n start z a j = projection w n start z a (p j) := by
  unfold projection
  congr 1
  apply List.map_congr_left
  intro i hi
  have := List.mem_range.mp hi
  rw [(columns_spec h).2.2.2 (start+i) (by omega) j hj]

abbrev Field := ByteArray → Nat → Int

def mix (w : ByteArray) (n gate up : Nat) (z : Int) (f : Int → Int → Int) : Field :=
  fun a j => f (projection w n gate z a j) (projection w n up z a j)

def Ordered (rows : List ByteArray) (n : Nat) (p : Nat → Nat) (x y : Field) : Prop :=
  ∀ a ∈ rows, ∀ j < n, y a j = x a (p j)

theorem pointwise (h : columns w v m n p = true) (z : Int) (f : Int → Int → Int)
    {rows : List ByteArray} {gate up : Nat}
    (ok : ∀ a ∈ rows, gate+a.size ≤ 2*m ∧ up+a.size ≤ 2*m) :
    Ordered rows n p (mix w n gate up z f) (mix v n gate up z f) := by
  intro a ha j hj
  unfold mix
  rw [projected h z (ok a ha).1 hj, projected h z (ok a ha).2 hj]

def extrema : List Int → Int × Int
  | [] => (0, 0)
  | x :: xs => (min x (extrema xs).1, max x (extrema xs).2)

theorem extrema_perm {xs ys : List Int} (h : xs.Perm ys) : extrema xs = extrema ys := by
  induction h with
  | nil => rfl
  | cons _ _ ih => rw [extrema, extrema, ih]
  | swap => simp only [extrema, Prod.mk.injEq]; omega
  | trans _ _ a b => exact a.trans b

def flatten (rows : List ByteArray) (n : Nat) (x : Field) : List Int :=
  rows.flatMap fun a => (List.range n).map (x a)

variable {rows : List ByteArray} {x y : Field}

theorem flattened (hp : Permutation n p) (h : Ordered rows n p x y) :
    (flatten rows n y).Perm (flatten rows n x) := by
  induction rows with
  | nil => exact .nil
  | cons a rows ih =>
    simp only [flatten, List.flatMap_cons]
    apply List.Perm.append _ (ih fun r hr => h _ (by simp [hr]))
    have eq : (List.range n).map (y a) = ((List.range n).map p).map (x a) := by
      rw [List.map_map]
      exact List.map_congr_left fun j hj => h a (by simp) _ (List.mem_range.mp hj)
    rw [eq]
    exact hp.map _

def quantize (rows : List ByteArray) (n : Nat) (q : Int × Int → Int → UInt8)
    (x : Field) (a : ByteArray) (j : Nat) := q (extrema (flatten rows n x)) (x a j)

theorem quantized (hp : Permutation n p) (h : Ordered rows n p x y)
    (q : Int × Int → Int → UInt8) {a : ByteArray} (ha : a ∈ rows) {j : Nat} (hj : j < n) :
    quantize rows n q y a j = quantize rows n q x a (p j) := by
  unfold quantize
  rw [extrema_perm (flattened hp h), h _ ha j hj]

def Encodes (rows : List ByteArray) (n : Nat) (q : Int × Int → Int → UInt8)
    (x : Field) (a bytes : ByteArray) : Prop :=
  bytes.size = n ∧ ∀ j < n, bytes[j]? = some (quantize rows n q x a j)

/-- The actual input bytes of the folded down projection need no Gather.
The downstream S8 weights are still the ones verified by qorder. -/
theorem direct {d b j : Nat} {down candidate a before after : ByteArray}
    (hd : Order.verify down candidate d b p = true)
    (h : Ordered rows (2*d) p x y) (q : Int × Int → Int → UInt8)
    (zero : Int × Int → Int) (hz : U8 (zero (extrema (flatten rows (2*d) x))))
    (ha : a ∈ rows) (hx : Encodes rows (2*d) q x a before) (hy : Encodes rows (2*d) q y a after)
    (hj : j < b) {ys : List Int}
    (hs : ys.Perm (pieces rawPass (Order.rewritten after candidate d b j id))) :
    (execute (zero (extrema (flatten rows (2*d) y)))
      (Order.rewritten after candidate d b j id) ys).toInt =
    reference (params (zero (extrema (flatten rows (2*d) x))) 0)
      ((List.range before.size).map (lanesAt before down b j)) := by
  have perm := (Order.accept_iff.mp (Order.verify_spec hd).1).2.1
  have eq (i : Nat) (hi : i < 2*d) : after[i]? = before[p i]? := by
    rw [hy.2 i hi, hx.2 (p i) (perm.lt hi), quantized perm h q ha hi]
  have noGather : Order.rewritten after candidate d b j id =
      Order.rewritten before candidate d b j p := by
    unfold Order.rewritten
    apply List.map_congr_left
    intro i hi
    have := List.mem_range.mp hi
    simp only [id_eq, eq (2*i) (by omega), eq (2*i+1) (by omega)]
  rw [noGather] at hs ⊢
  rw [extrema_perm (flattened perm h)]
  exact Order.from_bytes hd before hx.1 hj hz hs

/-- Compose both byte checks, the common pointwise arithmetic, batch-level
quantization, and the arbitrary widened accumulation order of the final dot. -/
theorem fused {d b gate up j : Nat} {down candidate a before after : ByteArray}
    (hc : columns w v m (2*d) p = true) (hd : Order.verify down candidate d b p = true)
    (ok : ∀ r ∈ rows, gate+r.size ≤ 2*m ∧ up+r.size ≤ 2*m)
    (z : Int) (f : Int → Int → Int) (q : Int × Int → Int → UInt8) (zero : Int × Int → Int)
    (ha : a ∈ rows) (hj : j < b)
    (hx : Encodes rows (2*d) q (mix w (2*d) gate up z f) a before)
    (hy : Encodes rows (2*d) q (mix v (2*d) gate up z f) a after)
    (hz : U8 (zero (extrema (flatten rows (2*d) (mix w (2*d) gate up z f)))))
    {ys : List Int} (hs : ys.Perm (pieces rawPass (Order.rewritten after candidate d b j id))) :
    (execute (zero (extrema (flatten rows (2*d) (mix v (2*d) gate up z f))))
      (Order.rewritten after candidate d b j id) ys).toInt =
    reference (params (zero (extrema (flatten rows (2*d) (mix w (2*d) gate up z f)))) 0)
      ((List.range before.size).map (lanesAt before down b j)) :=
  direct hd (pointwise hc z f ok) q zero hz ha hx hy hj hs

end OneDNN.Fold

/-- Check vertically concatenated gate and up matrices in their original byte order. -/
def main (args : List String) : IO UInt32 := do
  let [original, candidate, table] := args | return 2
  let words := ((← IO.FS.readFile table).splitToList Char.isWhitespace).filter (!·.isEmpty)
  let some (rows :: n :: ids) := words.mapM String.toNat? | return 2
  if rows % 2 != 0 || ids.length != n then return 2
  let w ← IO.FS.readBinFile original
  let v ← IO.FS.readBinFile candidate
  let p := ids.toArray
  if !OneDNN.Fold.columns w v (rows/2) n (p.getD · 0) then
    IO.println "{\"accepted\":false}"
    return 1
  IO.println ("{\"accepted\":true,\"rows\":" ++ toString rows ++ ",\"width\":" ++ toString n ++
    ",\"bytes\":" ++ toString w.size ++ "}")
  return 0
