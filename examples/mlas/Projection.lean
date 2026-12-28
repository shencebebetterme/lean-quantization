import Quantization.Pair.Head
import Quantization.Pair.Order

/-!
Check a column across two independently captured ONNX executions. Bind both
actual operands to the same channel permutation, then certify the observed
raw and repaired int32 dots including the activation zero point.
-/

namespace Quantization.Mlas.Projection
open Linear Pair Assignment Order

structure Capture where
  rows : Nat
  pairs : Nat
  zero : Int
  activation : ByteArray
  column : ByteArray
  gathered : ByteArray
  reordered : ByteArray
  indices : ByteArray
  raw : ByteArray
  clean : ByteArray

variable (d : Capture)

def order (i : Nat) := Head.le32 d.indices (4*i)

def value (a : ByteArray) (i : Nat) : Int :=
  let u := Head.le32 a (4*i)
  if u < 2^31 then u else (u : Int) - 2^32

def row (a : ByteArray) (i : Nat) :=
  a.extract (i * (2*d.pairs)) ((i+1) * (2*d.pairs))

def before (i : Nat) :=
  paired (row d d.activation i) d.column 1 0 (slots d.pairs id)

def after (i : Nat) :=
  paired (row d d.gathered i) d.reordered 1 0 (slots d.pairs id)

def target (i : Nat) :=
  paired (row d d.activation i) d.column 1 0 (slots d.pairs (order d))

def Fits : Prop :=
  U8 d.zero ∧ 0 < d.rows ∧ 0 < d.pairs ∧ d.pairs ≤ 8192 ∧
  d.activation.size = d.rows * (2*d.pairs) ∧ d.gathered.size = d.activation.size ∧
  d.column.size = 2*d.pairs ∧ d.reordered.size = d.column.size ∧
  d.indices.size = 4 * (2*d.pairs) ∧ d.raw.size = 4*d.rows ∧ d.clean.size = d.raw.size

instance : Decidable (Fits d) := by unfold Fits; infer_instance

def checkRow (i : Nat) : Bool :=
  let ts := after d i
  decide (ts = target d i ∧
    Pair.corrected d.zero 0 rawPair (before d i) = value d.raw i ∧
    Pair.corrected d.zero 0 rawPair ts = value d.clean i) &&
  ts.all fun t => decide (Safe t.b t.c)

def check : Bool :=
  let indices := List.range (2*d.pairs)
  decide (Fits d) && (indices.map (order d)).isPerm indices &&
    (List.range d.rows).all (checkRow d)

def Executes (ts : List Block) (v : Int) : Prop :=
  ∀ ys, ys.Perm (pieces rawPass ts) → (execute d.zero ts ys).toInt = v

structure Verdict (i : Nat) : Prop where
  sameOrder : after d i = target d i
  safe : ∀ t ∈ after d i, Safe t.b t.c
  original : Executes d (before d i) (value d.raw i)
  repaired : Executes d (after d i) (value d.clean i)
  exact : value d.clean i = ideal d.zero 0 (before d i)
  difference : value d.raw i - value d.clean i = ((before d i).map errorAt).sum

variable {d}

/-- The checker never reaches an out-of-bounds fallback byte. -/
theorem offsets (fit : Fits d) (p : Permutation (2*d.pairs) (order d))
    {i j : Nat} (hi : i < d.rows) (hj : j < 2*d.pairs) :
    4*i+3 < d.raw.size ∧ 4*i+3 < d.clean.size ∧ 4*j+3 < d.indices.size ∧
    j < (row d d.gathered i).size ∧ order d j < (row d d.activation i).size ∧
    j < d.reordered.size ∧ order d j < d.column.size := by
  obtain ⟨_, _, _, _, ha, hg, hw, hv, ht, hr, hc⟩ := fit
  have := p.lt hj
  have bound := Nat.mul_le_mul_right (2*d.pairs) hi
  simp only [row, ByteArray.size_extract, Nat.succ_mul] at *
  omega

private theorem executes {ts : List Block} {v : Int}
    (hz : U8 d.zero) (hv : Valid ts) (hk : ts.length ≤ 8192)
    (obs : Pair.corrected d.zero 0 rawPair ts = v) : Executes d ts v := by
  intro ys p
  have f : rawPass.value = rawPair := by funext t; exact Int.add_zero _
  rw [execute_corr hv hk hz (raw_small ts) p, f, obs]

private theorem all_exact {ts : List Block} (z : Int) (hv : Valid ts)
    (safe : ∀ t ∈ ts, Safe t.b t.c) : Pair.corrected z 0 rawPair ts = ideal z 0 ts := by
  rw [← corrected_unbounded, Pair.corrected, Pair.corrected]
  have h : ts.map rawPair = ts.map unbounded := by
    apply List.map_congr_left
    intro t ht
    obtain ⟨a, b, c, e⟩ := hv t ht
    exact safe_madd a b c e (safe t ht)
  rw [h]

/-- Every accepted output agrees with *every* interleaving of the widened
    terms. The difference is the sum of the original clipping defects. -/
theorem sound (h : check d = true) :
    Fits d ∧ Permutation (2*d.pairs) (order d) ∧ ∀ i < d.rows, Verdict d i := by
  simp only [check, checkRow, Bool.and_eq_true, decide_eq_true_eq, List.isPerm_iff,
    List.all_eq_true, List.mem_range] at h
  obtain ⟨⟨fit, p⟩, rows⟩ := h
  refine ⟨fit, p, fun i hi => ?_⟩
  obtain ⟨⟨eq, old, new⟩, safe⟩ := rows i hi
  have hb : Valid (before d i) := paired_valid _ _ _ _ _
  have ha : Valid (after d i) := paired_valid _ _ _ _ _
  have len := fit.2.2.2.1
  have raw := executes fit.1 hb (by simpa [before, paired, slots] using len) old
  have fixed := executes fit.1 ha (by simpa [after, paired, slots] using len) new
  have correct : value d.clean i = ideal d.zero 0 (before d i) := by
    rw [← new, all_exact _ ha safe, eq, ideal, ideal]
    apply reference_perm
    rw [target, before, paired_flat, paired_flat, endpoints_slots, endpoints_slots, List.map_id]
    exact p.map _
  exact ⟨eq, safe, raw, fixed, correct, by rw [← old, correct, error_sum]⟩

end Quantization.Mlas.Projection

open Quantization.Mlas.Projection in
def main (args : List String) : IO UInt32 := do
  let [path, rows, pairs, zero] := args | return 2
  let some n := rows.toNat? | return 2
  let some m := pairs.toNat? | return 2
  let some z := zero.toInt? | return 2
  let load := fun name => IO.FS.readBinFile (System.FilePath.mk path / name)
  let data : Capture := ⟨n, m, z, ← load "a.u8", ← load "b.s8", ← load "ap.u8", ← load "bp.s8",
    ← load "order.u32", ← load "raw.i32", ← load "clean.i32"⟩
  if !check data then return 1
  IO.println (reprStr ((List.range n).map fun i => value data.raw i - value data.clean i))
  return 0
