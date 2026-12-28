import Quantization.Greedy
import Quantization.ScoreCohort

/-!
# Paired multiple-choice decisions from captured binary32 scores

Each 44-byte record contains the number of choices minus one, the gold
index, two proposed winners and two rows of five little-endian binary32
words. Unused columns must contain the least finite value. Only real
choices participate in the specification. The range of acceptable
perturbations is exact for integer scores in units of 2⁻¹⁴⁹.
-/

namespace Quantization.Choice

open Linear.Radix

def code (x i : Nat) := (x >>> (32*i)) % 2^32
def value (x i : Nat) := Head.decode32 (code x i)
def left (r : Nat) := (r >>> 32) % 2^160
def right (r : Nat) := r >>> 192
def width (r : Nat) := byte r 0 + 1
def label (r : Nat) := byte r 1
def base (r : Nat) := byte r 2
def test (r : Nat) := byte r 3

theorem code_bytes (data : ByteArray) {i : Nat} (hi : 4*i+4 ≤ data.size) :
    code (readLE data 0 data.size) i = readLE data (4*i) 4 := by
  rw [code, show 32*i = 8*(4*i) by omega]
  exact readLE_slice data hi

/-- A proposed answer is required to survive arbitrary, independent
movements up to `e` units, rounded neither to binary32 nor to binary64. -/
def Within (n x e : Nat) (f : Fin (n+1) → Int) : Prop :=
  ∀ j, value x j.val - e ≤ f j ∧ f j ≤ value x j.val + e

def Stable (n x w e : Nat) : Prop :=
  ∀ f, Within n x e f → (ArgMax.first f).val = w

def margin (n x w e : Nat) : Bool :=
  decide (w < n+1) && (List.range (n+1)).all fun i =>
    decide ((i < w → value x i + 2*e < value x w) ∧
            (w < i → value x i + 2*e ≤ value x w))

variable {n x w e r : Nat}

theorem Stable.exact (h : Stable n x w e) :
    (ArgMax.first (n := n) fun j => value x j.val).val = w := by
  apply h
  intro j
  dsimp
  omega

theorem margin_iff : margin n x w e = true ↔ Stable n x w e := by
  simp only [margin, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true, List.mem_range]
  constructor
  · rintro ⟨hw, gap⟩ f hf
    let q := ArgMax.first f
    have ⟨lo, hi⟩ := ArgMax.first_spec f ⟨w, hw⟩
    change f ⟨w, hw⟩ ≤ f q at lo
    change w < q.val → f ⟨w, hw⟩ < f q at hi
    have ⟨a, b⟩ := hf ⟨w, hw⟩
    have ⟨c, d⟩ := hf q
    have ⟨l, g⟩ := gap q.val q.isLt
    change q.val = w
    dsimp at a b
    omega
  · intro stable
    have hw : w < n+1 := stable.exact ▸ (ArgMax.first (n := n) fun j => value x j.val).isLt
    refine ⟨hw, fun i hi => ?_⟩
    let f (j : Fin (n+1)) := if j.val = w then value x j.val - e else value x j.val + e
    have near : Within n x e f := by
      intro j
      unfold f
      split <;> omega
    have best : ArgMax.first f = ⟨w, hw⟩ := Fin.ext (stable f near)
    have spec := ArgMax.first_spec f ⟨i, hi⟩
    rw [best] at spec
    by_cases eq : i = w
    · subst i; simp
    simp [f, eq, Fin.lt_def] at spec
    omega

/-- Words after the legal choices are fixed padding, even when all legal
scores are negative. -/
def well (n x : Nat) : Bool :=
  (List.range 5).all fun i =>
    if i ≤ n then decide (Head.finite32 (code x i)) else code x i == 0xff7fffff

def Well (n x : Nat) : Prop :=
  (∀ i < 5, i ≤ n → Head.finite32 (code x i)) ∧
  (∀ i < 5, n < i → code x i = 0xff7fffff)

theorem well_iff : well n x = true ↔ Well n x := by
  simp only [well, Well, List.all_eq_true, List.mem_range]
  constructor
  · intro h
    constructor
    · intro i hi le
      simpa [le] using h i hi
    · intro i hi gt
      simpa [Nat.not_le.mpr gt] using h i hi
  · rintro ⟨a,b⟩ i hi
    split <;> simp_all

def check (e r : Nat) : Bool :=
  let n := byte r 0
  decide (r < 2^352 ∧ n < 5 ∧ label r ≤ n) &&
  well n (left r) && well n (right r) &&
  margin n (left r) (base r) e && margin n (right r) (test r) e

structure Valid (e r : Nat) : Prop where
  shape : r < 2^352 ∧ byte r 0 < 5 ∧ label r ≤ byte r 0
  finiteBase : Well (byte r 0) (left r)
  finiteTest : Well (byte r 0) (right r)
  safeBase : Stable (byte r 0) (left r) (base r) e
  safeTest : Stable (byte r 0) (right r) (test r) e

theorem check_iff : check e r = true ↔ Valid e r := by
  simp only [check, Bool.and_eq_true, decide_eq_true_eq, margin_iff, well_iff]
  exact ⟨fun ⟨⟨⟨⟨a,b⟩,c⟩,d⟩,f⟩ => ⟨a,b,c,d,f⟩,
    fun h => ⟨⟨⟨⟨h.shape,h.finiteBase⟩,h.finiteTest⟩,h.safeBase⟩,h.safeTest⟩⟩

/-- Failure at a larger bound has an actual witness on at least one path. -/
theorem Valid.breaks {d : Nat} (v : Valid e r) (fail : check d r = false) :
    (∃ f, Within (byte r 0) (left r) d f ∧ (ArgMax.first f).val ≠ base r) ∨
    (∃ f, Within (byte r 0) (right r) d f ∧ (ArgMax.first f).val ≠ test r) := by
  apply Classical.byContradiction
  intro h
  have both : Valid d r :=
    ⟨v.shape, v.finiteBase, v.finiteTest,
     fun f hf => Classical.byContradiction fun ne => h (.inl ⟨f, hf, ne⟩),
     fun f hf => Classical.byContradiction fun ne => h (.inr ⟨f, hf, ne⟩)⟩
  simp [check_iff.mpr both] at fail

/-- Retain only the classification fields for the generic transition counter. -/
def recorded (r : Nat) : Score.Row := ⟨0, 0, base r, test r, label r⟩

def recompute (r : Nat) : Score.Row :=
  let n := byte r 0
  ⟨0, 0, (ArgMax.first (n := n) fun j => value (left r) j.val).val,
    (ArgMax.first (n := n) fun j => value (right r) j.val).val, label r⟩

theorem Valid.recompute_eq (v : Valid e r) : recompute r = recorded r := by
  simp only [recompute, recorded, v.safeBase.exact, v.safeTest.exact]

def records (count data : Nat) : List Nat :=
  (List.range count).map fun i => (data >>> (352*i)) % 2^352

theorem records_length (count data : Nat) : (records count data).length = count := by
  simp only [records, List.length_map, List.length_range]

set_option exponentiation.threshold 400 in
theorem record_bytes (a : ByteArray) {i count : Nat} (size : a.size = 44*count) (hi : i < count) :
    (records count (readLE a 0 a.size))[i]? = some (readLE a (44*i) 44) := by
  have hr : i < (records count (readLE a 0 a.size)).length := by simpa [records_length]
  rw [getElem?_pos (records count (readLE a 0 a.size)) i hr]
  simp only [records, List.getElem_map, List.getElem_range, Option.some.injEq]
  rw [show 352*i = 8*(44*i) by omega]
  exact readLE_slice a (i := 44*i) (n := 44) (by omega)

open Score (Summary summarize)

structure Checked (e offset : Nat) (rs : List Nat) (s : Summary) : Prop where
  valid : ∀ r ∈ rs, Valid e r
  summary : summarize offset (rs.map recorded) = s

def verify (e offset : Nat) (rs : List Nat) (s : Summary) : Bool :=
  rs.all (check e) && decide (summarize offset (rs.map recorded) = s)

variable {offset : Nat} {rs ts : List Nat} {s t : Summary}

theorem verify_iff : verify e offset rs s = true ↔ Checked e offset rs s := by
  simp only [verify, Bool.and_eq_true, List.all_eq_true, check_iff, decide_eq_true_eq]
  exact ⟨fun h => ⟨h.1, h.2⟩, fun h => ⟨h.valid, h.summary⟩⟩

theorem Checked.length (h : Checked e offset rs s) : rs.length = s.rows := by
  rw [← h.summary]
  simp [summarize]

theorem Checked.join (h : Checked e offset rs s) (k : Checked e (offset+s.rows) ts t) :
    Checked e offset (rs++ts) (s.merge t) := by
  constructor
  · intro r hr
    exact (List.mem_append.mp hr).elim (h.valid r) (k.valid r)
  · rw [List.map_append, Score.summarize_append, List.length_map, h.length, h.summary, k.summary]

/-- The published counts, including every changed position, can be
recovered without consulting either prediction byte. -/
theorem Checked.from_scores (h : Checked e offset rs s) :
    summarize offset (rs.map recompute) = s := by
  rw [← h.summary]
  congr 1
  exact List.map_congr_left fun i hi => (h.valid i hi).recompute_eq

theorem Checked.balanced (h : Checked e offset rs s) : s.balanced := by
  rw [← h.summary]
  exact Score.summarize_balanced _ _

theorem Checked.distinct (h : Checked e offset rs s) : s.changes.Nodup := by
  rw [← h.summary]
  exact Score.positions_nodup _ _ _

def Allowed (e r : Nat) (row : Score.Row) : Prop :=
  ∃ f g, Within (byte r 0) (left r) e f ∧ Within (byte r 0) (right r) e g ∧
    row = ⟨0, 0, (ArgMax.first f).val, (ArgMax.first g).val, label r⟩

theorem Valid.eq_recorded {row : Score.Row} (h : Valid e r) (a : Allowed e r row) :
    row = recorded r := by
  obtain ⟨f,g,hf,hg,rfl⟩ := a
  rw [h.safeBase f hf, h.safeTest g hg]
  rfl

inductive AllowedRows (e : Nat) : List Nat → List Score.Row → Prop
  | nil : AllowedRows e [] []
  | cons {r rs y ys} : Allowed e r y → AllowedRows e rs ys → AllowedRows e (r :: rs) (y :: ys)

/-- Even two identical records may be perturbed independently. -/
theorem Checked.robust {ys : List Score.Row} (h : Checked e offset rs s)
    (changes : AllowedRows e rs ys) : summarize offset ys = s := by
  rw [← h.summary]
  congr 1
  have valid := h.valid
  clear h
  induction changes with
  | nil => rfl
  | cons a _ ih =>
    rw [List.map_cons, (valid _ List.mem_cons_self).eq_recorded a]
    exact congrArg (List.cons _) (ih (fun r hr => valid r (List.mem_cons_of_mem _ hr)))

/-- A maximal radius on the binary32 input lattice. This sharpness claim
concerns independent integer perturbations, without imposing binary32
representability on the resulting scores. -/
structure Sharp (e offset : Nat) (rs : List Nat) (s : Summary) : Prop extends
    Checked e offset rs s where
  breaks : ∃ r ∈ rs, ¬ Stable (byte r 0) (left r) (base r) (e+1) ∨
    ¬ Stable (byte r 0) (right r) (test r) (e+1)

theorem Checked.sharp (h : Checked e offset rs s)
    (fail : rs.any (fun r => !check (e+1) r) = true) : Sharp e offset rs s := by
  rw [List.any_eq_true] at fail
  obtain ⟨r, hr, hr'⟩ := fail
  have bad : check (e+1) r = false := by simpa using hr'
  obtain h₀|h₁ := (h.valid _ hr).breaks bad
  · obtain ⟨f, near, ne⟩ := h₀
    exact ⟨h, r, hr, Or.inl (fun s => ne (s f near))⟩
  · obtain ⟨g, near, ne⟩ := h₁
    exact ⟨h, r, hr, Or.inr (fun s => ne (s g near))⟩

theorem Sharp.joinLeft (h : Sharp e offset rs s) (k : Checked e (offset+s.rows) ts t) :
    Sharp e offset (rs++ts) (s.merge t) := by
  obtain ⟨r, hr, hb⟩ := h.breaks
  exact ⟨h.toChecked.join k, r, List.mem_append_left _ hr, hb⟩

theorem Checked.joinRight (h : Checked e offset rs s) (k : Sharp e (offset+s.rows) ts t) :
    Sharp e offset (rs++ts) (s.merge t) := by
  obtain ⟨r, hr, hb⟩ := k.breaks
  exact ⟨h.join k.toChecked, r, List.mem_append_right _ hr, hb⟩

structure Totals where
  rows : Nat
  correctBase : Nat
  correctTest : Nat
  changed : Nat
  losses : Nat
  gains : Nat
  other : Nat
  deriving DecidableEq

def totals (s : Summary) : Totals :=
  ⟨s.rows, s.recodeCorrect, s.rawCorrect, s.changes.length,
   s.regressions.length, s.improvements.length, s.wrongSwitches.length⟩

/-- A single export root binds the transition counts to the original
scores and proves an exact simultaneous stability radius for both paths. -/
structure Report (e offset : Nat) (rs : List Nat) (s : Summary) (t : Totals) : Prop extends
    Sharp e offset rs s where
  count : totals s = t
  balanced : s.balanced
  distinct : s.changes.Nodup
  observed : summarize offset (rs.map recompute) = s
  stable : ∀ ys, AllowedRows e rs ys → summarize offset ys = s

theorem Sharp.report (h : Sharp e offset rs s) {q : Totals} (hq : totals s = q) :
    Report e offset rs s q :=
  ⟨h, hq, h.balanced, h.distinct, h.from_scores, fun _ => h.robust⟩

end Quantization.Choice
