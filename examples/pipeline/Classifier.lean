import Checked
import Quantization
import Arrow.Buffers
import SafeTensors.Rows
import SafeTensors.Frame

/-!
A ten-class integer dot and the final quantization decision.

The import Checked.lean is regenerated from JAX's actual classifier MLIR by
digits.py. Every input row is allowed. The evaluator accumulates in Int and
uses the same order on both paths. File readers supply one contiguous I32
weight row per class and the I32 bias vector. The arithmetic theorem starts
from these bytes and makes no claim about their acquisition or training.
-/

open StableHLO Quantization

namespace DigitAudit

/-- The literal checked MLIR request must lower at the expected shapes. -/
def pair : Dot.Pair [1797,64] [10,64] :=
  rewrite.lower.toOption.get (by decide +kernel)

def block := Dot.Geometry.mk [] [1797] [10] [64]
theorem geometry : pair.geometry = block := by rfl

abbrev Image := Vector Int 64
abbrev Images := Fin 1797 → Image
abbrev Weights := Fin 10 → ByteArray

def activations (x : Images) : Tensor [1797,64] Int :=
  fun i => (x i.head).get i.tail.head

def i32 (data : ByteArray) (i : Nat) : Int :=
  Arrow.WordWidth.w32.value true data i

def matrix (w : Weights) : Tensor [10,64] Int :=
  fun i => i32 (w i.head) i.tail.head.val

def atIndex (r : Fin 1797) (j : Fin 10) : Index [1797,10] :=
  Index.cons r (Index.cons j Index.scalar)

def coord (k : Fin 64) : Index [64] :=
  Index.cons k Index.scalar

theorem aligned (x : Images) (w : Weights) (r : Fin 1797) (j : Fin 10) (k : Fin 64) :
    Dot.argument pair.after (activations x) (matrix w) (atIndex r j) (coord k) =
      ((x r).get k, i32 (w j) k.val) := by
  rfl

theorem pair_ok : rewrite.lower = .ok pair := by rfl

def reduce : Dot.Evaluator block Int Int Int :=
  fun _ f => Fin.foldl 64 (fun acc k => acc + (f (coord k)).1 * (f (coord k)).2) 0

def dot (x : Image) (w : ByteArray) : Int :=
  Fin.foldl 64 (fun acc k => acc + x.get k * i32 w k.val) 0

/-- Use the certificate to replace the original dot evaluation with a
direct row dot, for arbitrary activations, weights and output positions. -/
theorem original_eq (x : Images) (w : Weights) (r : Fin 1797) (j : Fin 10) :
    Dot.evaluate pair.before reduce (activations x) (matrix w) (atIndex r j) =
      dot (x r) (w j) := by
  obtain ⟨p,hp,h⟩ := checked
  rw [pair_ok] at hp
  cases hp
  exact (congrFun ((h Int Int (activations x) (matrix w)).2 Int reduce) (atIndex r j)).trans rfl

theorem fold_le (xs : List UInt8) :
    xs.foldr (fun b m => b.toNat + 256 * m) 0 = SafeTensors.decodeLE xs := by
  induction xs <;> simp_all [SafeTensors.decodeLE]

/-- The Arrow signed word reader and Safetensors' little-endian decoder
agree wherever the four bytes are present. -/
theorem i32_eq (data : ByteArray) (i : Nat) (h : i * 4 + 4 ≤ data.size) :
    i32 data i =
      (BitVec.ofNat 32 (SafeTensors.decodeLE ((data.data.toList.drop (i*4)).take 4))).toInt := by
  have bound := Arrow.loadLE_lt data (i*4) 4
  have eq := Arrow.loadLE_digits data (i*4) 4 h
  rw [fold_le] at eq
  rw [← eq]
  let n := Arrow.loadLE data (i * 4) 4
  change (if true && decide (2^31 ≤ n) then (n : Int) - (2^32 : Nat) else (n : Int)) = _
  simp only [Bool.true_and, decide_eq_true_eq, BitVec.toInt_eq_toNat_cond, BitVec.toNat_ofNat]
  rw [Nat.mod_eq_of_lt (show Arrow.loadLE data (i * 4) 4 < 2 ^ 32 from bound)]
  split <;> split <;> omega

def bias : SafeTensors.Tensor := ⟨"bias", .I32, [10], 0, 40⟩
def weight : SafeTensors.Tensor := ⟨"weight", .I32, [10,64], 40, 2600⟩

theorem metadata : SafeTensors.validate [bias, weight] 2600 = none := by
  rw [SafeTensors.validate, SafeTensors.byOffset, List.mergeSort_pair]
  decide +kernel

def rowRange (d : SafeTensors.Tensor) (header row : Nat) : Option (Nat × Nat) := do
  let span ← (d.selectRows row 1).toOption
  span.httpRange? (d.fileOffsets header).1

/-- Inclusive first-axis row addresses in the Rust writer's payload order. -/
theorem addresses (header : Nat) (j : Fin 10) :
    rowRange weight header j.val = some (header + 48 + 256 * j.val, header + 303 + 256 * j.val) ∧
    rowRange bias header j.val = some (header + 8 + 4 * j.val, header + 11 + 4 * j.val) := by
  have hk : j.val + 1 ≤ 10 := j.isLt
  simp [rowRange, SafeTensors.Tensor.selectRows, weight, bias, hk, SafeTensors.Tensor.byteCount,
    SafeTensors.Tensor.fileOffsets, SafeTensors.BitSpan.httpRange?, Except.toOption, Option.bind]
  omega

def logit (x : Image) (w : Weights) (b : ByteArray) : Fin 10 → Int :=
  fun j => dot x (w j) + i32 b j.val

def codes (scores : Fin 10 → Int) : Fin 10 → Int :=
  fun j => quantize (scores j) 16384 0

def onnxCodes (x : Images) (w : Weights) (b : ByteArray) (r : Fin 1797) : Fin 10 → Int :=
  codes (fun j => Dot.evaluate pair.before reduce (activations x) (matrix w) (atIndex r j)
    + i32 b j.val)

def decision (x : Image) (w : Weights) (b : ByteArray) :=
  ArgMax.audit (half 0 0) (codes (logit x w b))

theorem codes_eq (x : Images) (w : Weights) (b : ByteArray) (r : Fin 1797) :
    onnxCodes x w b r = codes (logit (x r) w b) := by
  have h :
      (fun j => Dot.evaluate pair.before reduce (activations x) (matrix w) (atIndex r j)
        + i32 b j.val) = logit (x r) w b := by
    funext j
    exact congrArg (· + i32 b j.val) (original_eq x w r j)
  exact congrArg codes h

theorem deploy (x : Images) (w : Weights) (b : ByteArray) (r : Fin 1797) :
    (decision (x r) w b).corrected =
      ArgMax.first (fun i => (half 0 0).onnx (onnxCodes x w b r i)) := by
  rw [codes_eq]
  have ok : (half 0 0).Legal := half_legal (by decide) (by decide)
  obtain ⟨a, _, c, _, _⟩ := ArgMax.audit_spec ok (codes (logit (x r) w b))
  exact c.trans a

/-- Reference decoder over four consecutive bytes of a Safetensors row. -/
def signedLE (data : ByteArray) (i : Nat) : Int :=
  (BitVec.ofNat 32 (SafeTensors.decodeLE ((data.data.toList.drop (i*4)).take 4))).toInt

def fileLogit (x : Image) (w : Weights) (b : ByteArray) : Fin 10 → Int :=
  fun j =>
    Fin.foldl 64 (fun acc k => acc + x.get k * signedLE (w j) k.val) 0 +
      signedLE b j.val

theorem read_eq (x : Image) (w : Weights) (b : ByteArray)
    (hb : b.size = 40) (hw : ∀ j, (w j).size = 256) :
    logit x w b = fileLogit x w b := by
  funext j
  have h (k : Fin 64) : i32 (w j) k.val = signedLE (w j) k.val :=
    i32_eq _ _ (by rw [hw j]; omega)
  have h' : i32 b j.val = signedLE b j.val := i32_eq _ _ (by omega)
  unfold logit fileLogit dot
  simp only [h, h']

/-- Read from selected I32 rows after absorbing the weight transpose.
Repairing the final half-scale edge reproduces the first winner from the
original dot with a common exact evaluator and the Arrow word reader. -/
theorem deploy_from_file (x : Images) (w : Weights) (b : ByteArray) (r : Fin 1797)
    (hb : b.size = 40) (hw : ∀ j, (w j).size = 256) :
    (ArgMax.audit (half 0 0) (codes (fileLogit (x r) w b))).corrected =
      ArgMax.first (fun i => (half 0 0).onnx (onnxCodes x w b r i)) := by
  rw [← read_eq _ _ _ hb hw]
  exact deploy x w b r

end DigitAudit
