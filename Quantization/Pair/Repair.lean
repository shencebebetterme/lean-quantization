import Quantization.Pair.Column
import Quantization.Linear.Bounds
import Quantization.Assignment

/-!
# Verified repairs and their accumulator contract

A pass contributes at most two signed i16 terms for each adjacent K pair.
These can be reduced in different orders and need not be added to one
another until after widening. The compensation always uses the original B.
-/

namespace Quantization.Pair
open Linear

structure Pass where
  first : Block → Int
  second : Block → Int

def Pass.value (r : Pass) (t : Block) := r.first t + r.second t
def Pass.legal (r : Pass) : Prop :=
  ∀ t, t.valid → r.value t = unbounded t ∧
    (-32768 ≤ r.first t ∧ r.first t ≤ 32767) ∧
    (-32768 ≤ r.second t ∧ r.second t ≤ 32767)

def sparse : Pass :=
  ⟨fun t => madd t.x t.y t.b (t.c - excess t.b t.c),
   fun t => t.y * excess t.b t.c⟩

def residual : Pass :=
  ⟨sparse.first, fun t => madd t.x t.y 0 (excess t.b t.c)⟩

def activation (f g : Int → Int) : Pass :=
  ⟨fun t => madd (f t.x) (f t.y) t.b t.c, fun t => madd (g t.x) (g t.y) t.b t.c⟩

def rawPass : Pass := ⟨rawPair, fun _ => 0⟩

theorem madd_range (x y b c : Int) : -32768 ≤ madd x y b c ∧ madd x y b c ≤ 32767 := by
  unfold madd saturate
  omega

theorem sparse_legal : sparse.legal := by
  rintro t ⟨hx, hy, hb, hc⟩
  refine ⟨sparse_madd hx hy hb hc, madd_range .., ?_⟩
  obtain ⟨_, hd, _, hs⟩ := repair_range hb hc
  have h := madd_range t.x t.y 0 (excess t.b t.c)
  rw [safe_madd hx hy (by decide) hd hs, Int.mul_zero, Int.zero_add] at h
  exact h

theorem residual_legal : residual.legal := by
  rintro t ⟨hx, hy, hb, hc⟩
  exact ⟨residual_madd hx hy hb hc, madd_range .., madd_range ..⟩

theorem activation_legal {f g : Int → Int} (h : Decomposes f g) : (activation f g).legal := by
  rintro t ⟨hx, hy, hb, hc⟩
  exact ⟨split_madd h hx hy hb hc, madd_range .., madd_range ..⟩

theorem mask_legal : (activation low high).legal := activation_legal masks

theorem clip_legal :
    (activation (fun x => min x 128) (fun x => x - min x 128)).legal :=
  activation_legal clip_sub

theorem Pass.legal.ideal_eq {r : Pass} (hr : r.legal) {ts : List Block} (ht : Valid ts)
    (z bias : Int) : corrected z bias r.value ts = ideal z bias ts := by
  rw [← corrected_unbounded]
  unfold corrected
  rw [List.map_congr_left (fun t h => (hr t (ht t h)).1)]

/-- In every original column S8↦U8 is a centered-code isomorphism when
    the zero point is shifted by the same amount. No scale is refitted. -/
theorem recode_reference (z b : Int) (xs : List Lane) :
    reference ⟨.u8,.u8,z,128,b⟩ (xs.map fun t => (t.1, t.2 + 128)) =
    reference (params z b) xs := by
  simp [reference, dot, params, List.map_map, Function.comp_def]

/-- The high activation half carries zero point 0. The upper pass of the
    residual-weight split uses the original activation zero point. -/
theorem two_passes (z : Int) (ts : List Block) (f g : Block → Int) (c d : Int)
    (hc : c + d = col (ts.flatMap Block.lanes)) :
    ((ts.map f).sum - z*c) + ((ts.map g).sum - z*d) =
      corrected z 0 (fun t => f t + g t) ts := by
  rw [corrected, Assignment.sum_map_add, ← hc, Int.mul_add]
  omega

def Small (x : Int) := -32768 ≤ x ∧ x ≤ 32767
def pieces (r : Pass) (ts : List Block) := ts.map r.first ++ ts.map r.second
def offset (z : Int) (ts : List Block) := -(z * col (ts.flatMap Block.lanes))

theorem col_eq (ts : List Block) :
    col (ts.flatMap Block.lanes) = (ts.map fun t => t.b + t.c).sum := by
  induction ts with
  | nil => rfl
  | cons t ts ih =>
    simp only [col, List.flatMap_cons, Block.lanes, List.cons_append, List.nil_append,
      List.map_cons, List.sum_cons] at ih ⊢
    omega

theorem offset_bound {ts : List Block} (ht : Valid ts) (hk : ts.length ≤ 8192)
    {z : Int} (hz : U8 z) : (offset z ts).natAbs ≤ 534773760 := by
  have hcol : (col (ts.flatMap Block.lanes)).natAbs ≤ 8192*256 := by
    rw [col_eq]
    refine sum_bound _ hk ?_
    intro t h
    obtain ⟨_, _, hb, hc⟩ := ht t h
    unfold S8 at *
    omega
  unfold offset
  rw [Int.natAbs_neg]
  exact mul_bound (a := 255) (by unfold U8 at hz; omega) hcol

theorem Pass.legal.small {r : Pass} (hr : r.legal) {ts : List Block} (ht : Valid ts) :
    ∀ x ∈ pieces r ts, Small x := by
  intro x hx
  rcases List.mem_append.mp hx with hx | hx
  · obtain ⟨t, h, rfl⟩ := List.mem_map.mp hx
    exact (hr t (ht t h)).2.1
  · obtain ⟨t, h, rfl⟩ := List.mem_map.mp hx
    exact (hr t (ht t h)).2.2

/-- Any sub-reduction, optionally already seeded with the whole zero-point
    correction. This bounds intermediates even when residuals are added last. -/
theorem partial_fits {ts : List Block} (ht : Valid ts) (hk : ts.length ≤ 8192)
    {z : Int} (hz : U8 z) {r : Pass} (small : ∀ x ∈ pieces r ts, Small x)
    {ys rest : List Int} (hp : (ys ++ rest).Perm (pieces r ts)) :
    Fits32 ys.sum ∧ Fits32 (offset z ts + ys.sum) := by
  have hl := hp.length_eq
  simp only [List.length_append, pieces, List.length_map] at hl
  have h : (ys.map id).sum.natAbs ≤ 16384 * 32768 := by
    apply sum_bound _ (by omega)
    intro x hx
    have hc := small x (hp.mem_iff.mp (List.mem_append.mpr (Or.inl hx)))
    unfold Small at hc
    simp only [id]
    omega
  rw [List.map_id] at h
  have := offset_bound ht hk hz
  unfold Fits32
  omega

/-- Selections of words can be interleaved after signed widening. -/
def widen (x : Int) := w32 (BitVec.ofInt 16 x).toInt
def execute (z : Int) (ts : List Block) (ys : List Int) :=
  -(w32 z * w32 (col (ts.flatMap Block.lanes))) + (ys.map widen).sum

theorem widened_sum {ys : List Int} (hs : ∀ x ∈ ys, Small x) :
    (ys.map widen).sum = w32 ys.sum := by
  induction ys with
  | nil => rfl
  | cons x ys ih =>
    have hx := hs x (by simp)
    have h16 : (BitVec.ofInt 16 x).toInt = x :=
      BitVec.toInt_ofInt_eq_self (by decide) hx.1 (show x < 32768 by unfold Small at hx; omega)
    rw [List.map_cons, List.sum_cons, widen, h16,
        ih fun t ht => hs t (by simp [ht]), List.sum_cons]
    exact (BitVec.ofInt_add _ _).symm

theorem execute_corr {ts : List Block} (ht : Valid ts) (hk : ts.length ≤ 8192)
    {z : Int} (hz : U8 z) {r : Pass} (small : ∀ x ∈ pieces r ts, Small x)
    {ys : List Int} (hp : ys.Perm (pieces r ts)) :
    (execute z ts ys).toInt = corrected z 0 r.value ts := by
  have hfit := (partial_fits ht hk hz small (ys := ys) (rest := []) (by simpa)).2
  have hout : execute z ts ys = w32 (offset z ts + ys.sum) := by
    unfold execute offset w32
    rw [widened_sum fun x hx => small x (hp.mem_iff.mp hx),
        BitVec.ofInt_add, BitVec.ofInt_neg, BitVec.ofInt_mul]
  rw [hout, hfit.exact, sum_perm hp, pieces, List.sum_append, corrected, offset]
  unfold Pass.value
  rw [Assignment.sum_map_add]
  omega

/-- Permute activations and weights together along K, then reduce *the widened
    terms* in any order. The result equals the original ONNX integer dot. -/
theorem execute_exact {ts : List Block} (ht : Valid ts) (hk : ts.length ≤ 8192)
    {z : Int} (hz : U8 z) {r : Pass} (hr : r.legal)
    {ys : List Int} (hp : ys.Perm (pieces r ts)) {xs : List Lane}
    (order : (ts.flatMap Block.lanes).Perm xs) :
    (execute z ts ys).toInt = reference (params z 0) xs := by
  rw [execute_corr ht hk hz (hr.small ht) hp, hr.ideal_eq ht, ideal, reference_perm _ order]

end Quantization.Pair
