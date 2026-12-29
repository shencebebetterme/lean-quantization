import Std

/-!
ONNX Transpose in row-major storage. Output dimension j comes from input
dimension perm[j]. Derive the whole address permutation from that small
axis permutation. The checker needs no trusted per-element address table.
-/
namespace Quantization.QAxis

abbrev Index := Nat → Nat

def Fits (shape : List Nat) (c : Index) : Prop :=
  ∀ a, a < shape.length → c a < shape.getD a 0

def pack : List Nat → Index → Nat
  | [], _ => 0
  | _ :: ds, c => ds.prod * c 0 + pack ds (fun i => c (i + 1))

def unpack : List Nat → Nat → Index
  | [], _ => fun _ => 0
  | _ :: ds, i => fun
    | 0 => i / ds.prod
    | a + 1 => unpack ds (i % ds.prod) a

private theorem tailFits {d : Nat} {ds : List Nat} {c : Index} (h : Fits (d :: ds) c) :
    Fits ds (fun i => c (i + 1)) := fun i hi => h (i + 1) (by simpa)

theorem pack_lt {ds : List Nat} {c : Index} (h : Fits ds c) : pack ds c < ds.prod := by
  induction ds generalizing c with
  | nil => exact Nat.zero_lt_one
  | cons d ds ih =>
    have hd : c 0 < d := h 0 (by simp)
    rw [pack, List.prod_cons, Nat.mul_comm d]
    calc
      _ < ds.prod * (c 0 + 1) := by
        rw [Nat.mul_succ]
        exact Nat.add_lt_add_left (ih (tailFits h)) _
      _ ≤ ds.prod * d := Nat.mul_le_mul_left _ hd

private theorem tailPos {d i : Nat} {ds : List Nat} (h : i < (d :: ds).prod) :
    0 < ds.prod := by
  apply Nat.pos_of_ne_zero
  intro he
  simp [he] at h

theorem unpack_fits {ds : List Nat} {i : Nat} (h : i < ds.prod) : Fits ds (unpack ds i) := by
  induction ds generalizing i with
  | nil => simp [Fits]
  | cons d ds ih =>
    have hd := tailPos h
    intro a ha
    cases a with
    | zero => exact (Nat.div_lt_iff_lt_mul hd).mpr h
    | succ a => exact ih (Nat.mod_lt i hd) a (by simpa using ha)

theorem unpack_pack {ds : List Nat} {c : Index} (h : Fits ds c) (a : Nat) (ha : a < ds.length) :
    unpack ds (pack ds c) a = c a := by
  induction ds generalizing c a with
  | nil => simp at ha
  | cons d ds ih =>
    have ht := pack_lt (tailFits h)
    cases a with
    | zero =>
      rw [pack, unpack, Nat.mul_add_div (Nat.zero_lt_of_lt ht), Nat.div_eq_of_lt ht, Nat.add_zero]
    | succ a =>
      rw [pack, unpack, Nat.mul_add_mod, Nat.mod_eq_of_lt ht]
      exact ih (tailFits h) a (by simpa using ha)

theorem pack_unpack {ds : List Nat} {i : Nat} (h : i < ds.prod) :
    pack ds (unpack ds i) = i := by
  induction ds generalizing i with
  | nil => simp at h; exact h.symm
  | cons d ds ih =>
    have ht := ih (Nat.mod_lt i (tailPos h))
    rw [pack]
    change ds.prod * (i / ds.prod) + pack ds (unpack ds (i % ds.prod)) = i
    rw [ht, Nat.div_add_mod]

theorem pack_congr {ds : List Nat} {x y : Index} (h : ∀ a, a < ds.length → x a = y a) :
    pack ds x = pack ds y := by
  induction ds generalizing x y with
  | nil => rfl
  | cons d ds ih =>
    rw [pack, pack, h 0 (by simp)]
    exact congrArg (_ + ·) (ih fun a ha => h (a + 1) (by simpa))

structure Layout where
  shape : List Nat
  perm : List Nat

namespace Layout

def output (l : Layout) : List Nat := l.perm.map (fun a => l.shape.getD a 0)

/-- Coordinates in the original, untransposed array for output slot j. -/
def inputIndex (l : Layout) (j : Nat) : Index :=
  fun a => unpack l.output j (l.perm.idxOf a)

def outputIndex (l : Layout) (i : Nat) : Index :=
  fun b => unpack l.shape i (l.perm.getD b 0)

def read (l : Layout) (j : Nat) : Nat := pack l.shape (l.inputIndex j)
def write (l : Layout) (i : Nat) : Nat := pack l.output (l.outputIndex i)

def Valid (l : Layout) : Prop := l.perm.Perm (List.range l.shape.length)

instance (l : Layout) : Decidable l.Valid := by unfold Valid; infer_instance

variable {l : Layout} {i j a b : Nat}

theorem Valid.axis (h : l.Valid) (hb : b < l.perm.length) :
    l.perm[b] < l.shape.length := List.mem_range.mp (h.mem_iff.mp (List.getElem_mem _))

theorem Valid.inverse (h : l.Valid) (ha : a < l.shape.length) :
    l.perm.idxOf a < l.perm.length :=
  List.idxOf_lt_length_of_mem (h.mem_iff.mpr (List.mem_range.mpr ha))

theorem Valid.unique (h : l.Valid) (hb : b < l.perm.length) :
    l.perm.idxOf l.perm[b] = b :=
  (h.symm.nodup List.nodup_range).idxOf_getElem _ hb

theorem Valid.inputFits (h : l.Valid) (hj : j < l.output.prod) :
    Fits l.shape (l.inputIndex j) := by
  intro a ha
  have hl := h.inverse ha
  have hc := unpack_fits hj (l.perm.idxOf a) (by simpa [output] using hl)
  simpa only [inputIndex, List.getD_eq_getElem?_getD, output, List.getElem?_map,
    List.getElem?_eq_getElem hl, Option.map_some, Option.getD_some, List.getElem_idxOf] using hc

theorem Valid.outputFits (h : l.Valid) (hi : i < l.shape.prod) :
    Fits l.output (l.outputIndex i) := by
  intro b hb
  have hl : b < l.perm.length := by simpa [output] using hb
  have hc := unpack_fits hi _ (h.axis hl)
  simpa only [outputIndex, output, List.getD_eq_getElem?_getD, List.getElem?_map,
    List.getElem?_eq_getElem hl, Option.map_some, Option.getD_some] using hc

theorem Valid.read_lt (h : l.Valid) (hj : j < l.output.prod) :
    l.read j < l.shape.prod := pack_lt (h.inputFits hj)

theorem Valid.write_lt (h : l.Valid) (hi : i < l.shape.prod) :
    l.write i < l.output.prod := pack_lt (h.outputFits hi)

theorem Valid.read_write (h : l.Valid) (hi : i < l.shape.prod) :
    l.read (l.write i) = i := by
  refine (pack_congr ?_).trans (pack_unpack hi)
  intro a ha
  have hl := h.inverse ha
  unfold inputIndex write
  rw [unpack_pack (h.outputFits hi) _ (by simpa [output] using hl)]
  simp only [outputIndex, List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hl,
    Option.getD_some, List.getElem_idxOf]

theorem Valid.write_read (h : l.Valid) (hj : j < l.output.prod) :
    l.write (l.read j) = j := by
  refine (pack_congr ?_).trans (pack_unpack hj)
  intro b hb
  have hl : b < l.perm.length := by simpa [output] using hb
  unfold outputIndex read
  rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hl, Option.getD_some,
    unpack_pack (h.inputFits hj) _ (h.axis hl), inputIndex, h.unique hl]

/-- Every input has exactly one corresponding output. -/
theorem Valid.coverage (h : l.Valid) (hi : i < l.shape.prod) :
    ∃ j, j < l.output.prod ∧ l.read j = i ∧ ∀ k, k < l.output.prod → l.read k = i → k = j := by
  refine ⟨l.write i, h.write_lt hi, h.read_write hi, ?_⟩
  intro k hk he
  rw [← he, h.write_read hk]

/-- A correct axis rewrite preserves the channel number independently of the data. -/
theorem Valid.channel (h : l.Valid) (hj : j < l.output.prod) (he : l.perm[b]? = some a) :
    unpack l.shape (l.read j) a = unpack l.output j b := by
  obtain ⟨hb, rfl⟩ := List.getElem?_eq_some_iff.mp he
  rw [read, unpack_pack (h.inputFits hj) _ (h.axis hb), inputIndex, h.unique hb]

private def pulse (a k : Nat) : Index := fun b => if b = a then k else 0

private theorem fits_pulse (hp : 0 < l.shape.prod) {k : Nat} (hk : k < l.shape.getD a 0) :
    Fits l.shape (pulse a k) := by
  intro b hb
  by_cases he : b = a
  · simpa [pulse, he] using hk
  · simpa [pulse, he] using Nat.zero_lt_of_lt (unpack_fits hp b hb)

/-- Every legal source channel is reached by at least one output. -/
theorem Valid.reaches (h : l.Valid) (hp : 0 < l.shape.prod) (ha : a < l.shape.length)
    {k : Nat} (hk : k < l.shape.getD a 0) :
    ∃ j, j < l.output.prod ∧ unpack l.shape (l.read j) a = k := by
  have fit := fits_pulse hp hk
  have hi := pack_lt fit
  refine ⟨_, h.write_lt hi, ?_⟩
  rw [h.read_write hi, unpack_pack fit _ ha]
  simp [pulse]

/-- For a non-singleton channel axis, even equal-size dimensions cannot
    substitute for each other if channel identity must be preserved. -/
theorem Valid.channel_iff (h : l.Valid) (hp : 0 < l.shape.prod) (ha : a < l.shape.length)
    (hs : 1 < l.shape.getD a 0) (hb : b < l.perm.length) :
    (∀ j, j < l.output.prod → unpack l.shape (l.read j) a = unpack l.output j b) ↔
    l.perm[b]? = some a := by
  refine ⟨?_, fun he _ hj => h.channel hj he⟩
  intro same
  rw [List.getElem?_eq_getElem hb]
  by_cases he : l.perm[b] = a
  · exact congrArg some he
  have fit := fits_pulse hp hs
  have hi := pack_lt fit
  have eq := same _ (h.write_lt hi)
  rw [h.read_write hi, unpack_pack fit _ ha, write,
    unpack_pack (h.outputFits hi) _ (by simpa [output] using hb), outputIndex,
    List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hb, Option.getD_some,
    unpack_pack fit _ (h.axis hb)] at eq
  simp [pulse, he] at eq

end Layout
end Quantization.QAxis
