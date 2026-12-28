import Classifier

/-!
# Recheck a batch of raw examples against a signed I32 checkpoint

The magnitudes and labels are small. Decode the coefficients once, prove
they match the file, then use a structurally recursive dot over lists of
naturals. This is a computational shortcut for the Lean kernel. The result
theorems refer to the original ordered dot and to the selected file bytes.
-/

open Quantization ArgMax
namespace DigitAudit.Batch

abbrev Pixels := Vector Nat 64
abbrev Row := Pixels × Fin 10
abbrev Coeffs := Vector Nat 64 × Int
abbrev Parameters := Vector Coeffs 10

def dotFast : List Nat → List Nat → Nat
  | [], _ => 0
  | _, [] => 0
  | u :: x, v :: y => u*v + dotFast x y

def score (x : Pixels) (c : Coeffs) : Int :=
  quantize ((dotFast x.toList c.1.toList : Int) + c.2) 16384 0

def run (p : Parameters) (r : Row) : Sample 9 :=
  (p.map (score r.1), r.2)

def pixels (x : Pixels) : Image := x.map Int.ofNat

abbrev MatchesAt (p : Parameters) (w : Weights) (b : ByteArray) (j : Fin 10) : Prop :=
  (p.get j).2 = i32 b j.val ∧
    ∀ k : Fin 64, ((p.get j).1.get k : Int) = i32 (w j) k.val

abbrev Matches (p : Parameters) (w : Weights) (b : ByteArray) : Prop :=
  ∀ j, MatchesAt p w b j

def fromFile (w : Weights) (b : ByteArray) (r : Row) : Sample 9 :=
  (Vector.ofFn (codes (fileLogit (pixels r.1) w b)), r.2)

theorem dotFast_correct {n : Nat} (x w : Fin n → Nat) (acc : Int) :
    Fin.foldl n (fun z k => z + (x k : Int) * (w k : Int)) acc =
    acc + (dotFast (List.ofFn x) (List.ofFn w) : Int) := by
  induction n generalizing acc with
  | zero => simp [dotFast]
  | succ n ih =>
    rw [Fin.foldl_succ, ih (fun k => x k.succ) (fun k => w k.succ)]
    simp [List.ofFn_succ, dotFast, Int.add_assoc]

theorem list_get {n : Nat} (v : Vector Nat n) : List.ofFn v.get = v.toList := by
  apply List.ext_getElem (by simp)
  intro i h₁ h₂
  rw [List.getElem_ofFn, Vector.getElem_toList]
  rfl

theorem pixel_get (v : Pixels) (k : Fin 64) :
    (pixels v).get k = (v.get k : Int) := by
  change (v.map Int.ofNat)[k.val] = Int.ofNat v[k.val]
  rw [Vector.getElem_map]

variable {p : Parameters} {w : Weights} {b : ByteArray}

theorem score_eq (hp : Matches p w b) (x : Pixels) (j : Fin 10) :
    score x (p.get j) = codes (logit (pixels x) w b) j := by
  have hw := (hp j).2
  unfold score codes logit dot
  simp only [pixel_get, ← hw, (hp j).1]
  rw [dotFast_correct x.get (p.get j).1.get, list_get, list_get, Int.zero_add]

theorem run_eq (hp : Matches p w b) (hb : b.size = 40) (hw : ∀ j, (w j).size = 256) :
    run p = fromFile w b := by
  funext r
  unfold run fromFile
  rw [← read_eq _ _ _ hb hw]
  refine Prod.ext ?_ rfl
  dsimp only
  apply Vector.ext
  intro i hi
  rw [Vector.getElem_map, Vector.getElem_ofFn]
  exact score_eq hp _ ⟨i, hi⟩

def images (data : List Row) (h : data.length = 1797) : Images :=
  fun i => pixels (data[i.val]'(by omega)).1

def original (data : List Row) (h : data.length = 1797) (w : Weights) (b : ByteArray) :
    List (Sample 9) :=
  List.ofFn fun i : Fin 1797 =>
    (Vector.ofFn (onnxCodes (images data h) w b i), (data[i.val]'(by omega)).2)

theorem original_eq (data : List Row) (h : data.length = 1797)
    (hb : b.size = 40) (hw : ∀ j, (w j).size = 256) :
    original data h w b = data.map (fromFile w b) := by
  unfold original
  apply List.ext_getElem (by rw [List.length_ofFn, List.length_map, h])
  intro i hi hj
  rw [List.getElem_ofFn, List.getElem_map, codes_eq, read_eq _ _ _ hb hw]
  rfl

theorem tally_rows (data : List (Sample 9)) :
    (tally (half 0 0) data).rows = data.length := by
  induction data with
  | nil => rfl
  | cons r rs ih =>
    rcases r with ⟨scores, label⟩
    rw [tally, List.length_cons]
    change 1 + (tally (half 0 0) rs).rows = _
    omega

end DigitAudit.Batch
