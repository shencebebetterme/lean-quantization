import Quantization.Linear.Matrix
import Quantization.Linear.PackedSums
import Quantization.Linear.Bytes

/-!
# Recode signed weight tensors as unsigned bytes

Each byte flips its sign bit. Applying the same change to the weight zero
point preserves every centered term. The original and transformed kernels
may partition the K dimension differently.
-/

namespace Quantization.Linear

open Radix

namespace SignFlip

def mask (n : Nat) := ((1 <<< (8*n)) - 1) / 255 * 128

private theorem rep_spec (n : Nat) : ∃ u, (1 <<< (8*n)) = u * 255 + 1 := by
  induction n with
  | zero => exact ⟨0, rfl⟩
  | succ n ih =>
    obtain ⟨u, hu⟩ := ih
    refine ⟨u * 256 + 1, ?_⟩
    rw [Nat.mul_succ, Nat.shiftLeft_add, hu, Nat.shiftLeft_eq]
    omega

theorem mask_succ (n : Nat) : mask (n+1) = 128 + 256 * mask n := by
  obtain ⟨u, hu⟩ := rep_spec n
  rw [mask, mask, Nat.mul_succ 8 n, Nat.shiftLeft_add, hu, Nat.shiftLeft_eq]
  omega

theorem mask_lt (n : Nat) : mask n < 2^(8*n) := by
  induction n with
  | zero => decide
  | succ n ih =>
    rw [mask_succ, Nat.mul_succ, Nat.pow_add]
    omega

theorem byte_mask {i n : Nat} (h : i < n) : byte (mask n) i = 128 := by
  induction n generalizing i with
  | zero => omega
  | succ n ih =>
    rw [mask_succ]
    cases i with
    | zero => simp [byte]
    | succ i =>
      rw [byte_succ, Nat.add_mul_div_left _ _ (by decide : 0 < 256), show 128/256 = 0 by rfl,
          Nat.zero_add]
      exact ih (by omega)

def value (c : Code) (data i : Nat) : Int := c.decode (BitVec.ofNat 8 (byte data i))

theorem u8_value (data i : Nat) : value .u8 data i = (byte data i : Int) := by
  rw [value, Code.decode, BitVec.toNat_ofNat, Nat.mod_eq_of_lt (show byte data i < 2^8
    from Nat.mod_lt _ (by decide))]

def Exact (n source target : Nat) : Prop :=
  ∀ i < n, value .u8 target i = value .s8 source i + 128

theorem flip_exact (source n : Nat) : Exact n source (source ^^^ mask n) := by
  intro i hi
  have hz : byte (source ^^^ mask n) i = byte source i ^^^ 128 := by
    rw [byte, Nat.shiftRight_xor_distrib, show 256 = 2^8 by rfl, Nat.xor_mod_two_pow]
    exact congrArg (fun x => byte source i ^^^ x) (byte_mask hi)
  rw [u8_value, hz]
  exact rebased_eq .s8 source i

/-- One equality checks every byte. The length hypotheses exclude an
    unmatched high part and are checked on the literal buffers. -/
theorem flip_iff {source target n : Nat} (hs : source < 2^(8*n)) (ht : target < 2^(8*n)) :
    target = source ^^^ mask n ↔ Exact n source target := by
  constructor
  · intro h
    rw [h]
    exact flip_exact _ _
  · intro h
    apply eq_of_bytes ht (Nat.xor_lt_two_pow hs (mask_lt n))
    intro i hi
    have e := (h i hi).trans (flip_exact source n i hi).symm
    rw [u8_value, u8_value] at e
    omega

theorem reject {n source target i : Nat} (hi : i < n)
    (h : value .u8 target i ≠ value .s8 source i + 128) : ¬Exact n source target :=
  fun good => h (good i hi)

def check (n source target : Nat) : Bool :=
  decide (source < 1 <<< (8*n) ∧ target < 1 <<< (8*n) ∧ target = source ^^^ mask n)

theorem check_exact {n source target : Nat} (h : check n source target = true) :
    Exact n source target := by
  simp only [check, decide_eq_true_eq, Nat.shiftLeft_eq, Nat.one_mul] at h
  exact (flip_iff h.1 h.2.1).mp h.2.2

end SignFlip

structure Recode where
  index : Nat
  activation : Code
  k : Nat
  n : Nat
  zeros : Nat
  signedB : Nat
  signedZ : Nat
  unsignedB : Nat
  unsignedZ : Nat

namespace Recode

variable (p : Recode)

/-- The integer matrix product has no fused bias. -/
def shape (b : Code) : Shape :=
  ⟨p.activation, b, p.k, p.n, ⟨p.activation.lo, p.activation.hi⟩, ⟨b.lo, b.hi⟩, ⟨0,0⟩⟩

def zeroIndex (j : Fin p.n) : Nat := if p.zeros = 1 then 0 else j.val

def matrix (raw : Nat) : Matrix p.k p.n :=
  fun i j => BitVec.ofNat 8 (byte raw (i.val*p.n + j.val))

def oldZ (j : Fin p.n) := SignFlip.value .s8 p.signedZ (p.zeroIndex j)
def newZ (j : Fin p.n) := SignFlip.value .u8 p.unsignedZ (p.zeroIndex j)

def valid : Bool :=
  decide ((p.shape .s8).Safe ∧ (p.shape .u8).Safe ∧ (p.zeros = 1 ∨ p.zeros = p.n)) &&
  SignFlip.check (p.k*p.n) p.signedB p.unsignedB &&
  SignFlip.check p.zeros p.signedZ p.unsignedZ

structure Codes : Prop where
  weights : SignFlip.Exact (p.k*p.n) p.signedB p.unsignedB
  points : SignFlip.Exact p.zeros p.signedZ p.unsignedZ
  layout : p.zeros = 1 ∨ p.zeros = p.n

theorem Codes.weight {p : Recode} (h : p.Codes) (i : Fin p.k) (j : Fin p.n) :
    Code.u8.decode (p.matrix p.unsignedB i j) = Code.s8.decode (p.matrix p.signedB i j) + 128 :=
  h.weights _ (offset_lt i j)

theorem Codes.zero {p : Recode} (h : p.Codes) (j : Fin p.n) : p.newZ j = p.oldZ j + 128 := by
  have := h.layout
  exact h.points (p.zeroIndex j) (by unfold zeroIndex; split <;> omega)

theorem Codes.centered {p : Recode} (h : p.Codes) (i : Fin p.k) (j : Fin p.n) :
    Code.u8.decode (p.matrix p.unsignedB i j) - p.newZ j =
      Code.s8.decode (p.matrix p.signedB i j) - p.oldZ j := by
  rw [h.weight, h.zero]
  omega

theorem Codes.cache {p : Recode} (h : p.Codes) (j : Fin p.n) :
    packColumn .u8 (p.matrix p.unsignedB) (p.newZ j) j =
    packColumn .s8 (p.matrix p.signedB) (p.oldZ j) j := by
  let zero : Matrix 1 p.k := fun _ _ => 0
  have hn := (p.shape .u8).packColumn_eq zero (p.matrix p.unsignedB) (fun _ => 0)
    p.newZ (fun _ => 0) 0 j
  have ho := (p.shape .s8).packColumn_eq zero (p.matrix p.signedB) (fun _ => 0)
    p.oldZ (fun _ => 0) 0 j
  simp only [shape, centeredCol_eq, Shape.lanes, Shape.channel, List.map_map,
    Shape.lane, Function.comp_def, h.centered] at hn ho
  exact hn.trans ho.symm

theorem Codes.matmul {p : Recode} (h : p.Codes) {m : Nat} (A : Matrix m p.k)
    (az : Fin m → Int) (i : Fin m) (j : Fin p.n) :
    (p.shape .u8).matmul A (p.matrix p.unsignedB) az p.newZ (fun _ => 0) i j =
    (p.shape .s8).matmul A (p.matrix p.signedB) az p.oldZ (fun _ => 0) i j := by
  simp only [Shape.matmul, reference, dot, Shape.channel, Shape.lanes, shape, List.map_map,
    Function.comp_def, Shape.lane, h.centered]

/-- Both widened i32 kernels implement the original exact dot, for any
    two (possibly different) permutations of disjoint tiles. -/
def Equivalent : Prop :=
  ∀ {m : Nat} (A : Matrix m p.k) (az : Fin m → Int),
    (∀ i, p.activation.contains (az i)) →
    ∀ oldTiles newTiles : List (List (Fin p.k)),
    oldTiles.flatten.Perm (List.finRange p.k) → newTiles.flatten.Perm (List.finRange p.k) →
    ∀ (i : Fin m) (j : Fin p.n),
      let s := p.shape .s8
      let t := p.shape .u8
      let B := p.matrix p.signedB
      let C := p.matrix p.unsignedB
      let bias := fun _ => (0 : Int)
      let expected := s.matmul A B az p.oldZ bias i j
      AllPartials (s.channel az p.oldZ bias i j) (s.lanes A B i j) ∧
      AllPartials (t.channel az p.newZ bias i j) (t.lanes A C i j) ∧
      (s.deploy A B az p.oldZ bias oldTiles i j).toInt = expected ∧
      (t.deploy A C az p.newZ bias newTiles i j).toInt = expected

def Correct : Prop :=
  p.Codes ∧ (∀ j, packColumn .u8 (p.matrix p.unsignedB) (p.newZ j) j =
    packColumn .s8 (p.matrix p.signedB) (p.oldZ j) j) ∧ p.Equivalent

theorem sound {q : Recode} (h : q.valid = true) : q.Correct := by
  simp only [valid, Bool.and_eq_true, decide_eq_true_eq] at h
  obtain ⟨⟨⟨hs, ht, hz⟩, hw⟩, hp⟩ := h
  have codes : q.Codes := ⟨SignFlip.check_exact hw, SignFlip.check_exact hp, hz⟩
  refine ⟨codes, codes.cache, ?_⟩
  intro m A az ha left right hl hr i j
  have u := hs.verified A (q.matrix q.signedB) az q.oldZ (fun _ => 0) ha
    (fun _ => Code.s8.decode_valid _) (fun _ => ⟨Int.le_refl _, Int.le_refl _⟩) left hl i j
  have v := ht.verified A (q.matrix q.unsignedB) az q.newZ (fun _ => 0) ha
    (fun _ => Code.u8.decode_valid _) (fun _ => ⟨Int.le_refl _, Int.le_refl _⟩) right hr i j
  exact ⟨u.1, v.1, u.2, v.2.trans (codes.matmul A az i j)⟩

end Recode
end Quantization.Linear
