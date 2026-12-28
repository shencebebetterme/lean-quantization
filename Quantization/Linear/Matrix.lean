import Quantization.Linear.Bounds

/-!
# Lowering a byte matrix product

Rows stand for any outer/batch coordinates already fixed by the caller.
The rank-two B matrix is shared across all such rows. Its orientation here
is K×N, after any model-side transpose.
-/

namespace Quantization.Linear

abbrev Matrix (m n : Nat) := Fin m → Fin n → BitVec 8

theorem offset_lt {m n : Nat} (i : Fin m) (j : Fin n) : i.val * n + j.val < m * n := by
  have := Nat.mul_le_mul_right n i.isLt
  rw [Nat.succ_mul] at this
  omega

/-- The binary interface has exactly K*N bytes in row-major order. -/
def rowMajor (m n : Nat) (bytes : ByteArray) (h : bytes.size = m*n) : Matrix m n :=
  fun i j => (bytes.get (i.val * n + j.val) (by rw [h]; exact offset_lt i j)).toBitVec

def packColumn {k n : Nat} (b : Code) (B : Matrix k n) (bz : Int) (j : Fin n) : Word :=
  ((List.finRange k).map fun t => w32 (b.decode (B t j))).sum - w32 k * w32 bz

theorem cast_sum {α : Type} (xs : List α) (f : α → Int) :
    (xs.map fun i => w32 (f i)).sum = w32 (xs.map f).sum := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    rw [List.map_cons, List.sum_cons, ih, List.map_cons, List.sum_cons]
    exact (BitVec.ofInt_add _ _).symm

namespace Shape

variable (s : Shape) {m : Nat}
    (A : Matrix m s.k) (B : Matrix s.k s.n)
    (az : Fin m → Int) (bz bias : Fin s.n → Int)
    (tiles : List (List (Fin s.k))) (i : Fin m) (j : Fin s.n)

def channel : Params := ⟨s.a, s.b, az i, bz j, bias j⟩

def lane (t : Fin s.k) : Lane := (s.a.decode (A i t), s.b.decode (B t j))

def lanes : List Lane := (List.finRange s.k).map (s.lane A B i j)

def tiled : List (List Lane) := tiles.map (List.map (s.lane A B i j))

def matmul : Int :=
  reference (s.channel az bz bias i j) (s.lanes A B i j)

def deploy : Word :=
  kernel (s.channel az bz bias i j) (s.tiled A B tiles i j) (packColumn s.b B (bz j) j)

theorem packColumn_eq :
    packColumn s.b B (bz j) j =
      w32 (centeredCol (s.channel az bz bias i j) (s.lanes A B i j)) := by
  rw [packColumn, cast_sum _ (fun t => s.b.decode (B t j)), centeredCol, w32_sub]
  simp only [lanes, col, List.length_map, List.length_finRange, List.map_map]
  exact congrArg (fun x => _ - x) (BitVec.ofInt_mul _ _).symm

theorem tiled_perm (hp : tiles.flatten.Perm (List.finRange s.k)) :
    (s.tiled A B tiles i j).flatten.Perm (s.lanes A B i j) := by
  rw [tiled, ← List.map_flatten]
  exact hp.map _

theorem lanes_typed : Typed (s.channel az bz bias i j) (s.lanes A B i j) := by
  intro t ht
  obtain ⟨u, _, rfl⟩ := List.mem_map.mp ht
  exact ⟨s.a.decode_valid (A i u), s.b.decode_valid (B u j)⟩

/-- The generated shape certificate proves this property for arbitrary
    bytes and every reduction tree made of disjoint K tiles. -/
def Verified (shape : Shape) : Prop :=
  ∀ {rows : Nat} (X : Matrix rows shape.k) (W : Matrix shape.k shape.n)
    (a₀ : Fin rows → Int) (b₀ c : Fin shape.n → Int),
    (∀ r, shape.az.has (a₀ r)) → (∀ t, shape.bz.has (b₀ t)) → (∀ t, shape.bias.has (c t)) →
    ∀ partition : List (List (Fin shape.k)), partition.flatten.Perm (List.finRange shape.k) →
    ∀ r t, AllPartials (shape.channel a₀ b₀ c r t) (shape.lanes X W r t) ∧
      (shape.deploy X W a₀ b₀ c partition r t).toInt = shape.matmul X W a₀ b₀ c r t

theorem Safe.verified {shape : Shape} (h : shape.Safe) : shape.Verified := by
  intro rows X W a₀ b₀ c ha hb hc partition hp r t
  rw [deploy, shape.packColumn_eq X W a₀ b₀ c r t]
  exact h.correct ⟨rfl, rfl, ha r, hb t, hc t⟩
    (shape.lanes_typed X W a₀ b₀ c r t) (by simp [lanes])
    (shape.tiled_perm X W partition r t hp)

/-- Bound a dynamic reduction axis. The bound must hold for each actual
    invocation. A new B slice may be supplied for each batch coordinate. -/
def Family (shape : Shape) : Prop :=
  ∀ k n, 0 < k → k ≤ shape.k → 0 < n → ({shape with k := k, n := n} : Shape).Verified

theorem Safe.narrow {shape : Shape} (h : shape.Safe) {k n : Nat} (hk : 0 < k)
    (hle : k ≤ shape.k) (hn : 0 < n) : ({shape with k := k, n := n} : Shape).Safe := by
  obtain ⟨_, _, ha, hb, hc, h₁, h₂, h₃⟩ := h
  refine ⟨hk, hn, ha, hb, hc, ?_⟩
  have hlim : ({shape with k := k, n := n} : Shape).limit ≤ shape.limit :=
    Nat.mul_le_mul_right _ (Nat.mul_le_mul_right _ hle)
  dsimp only
  omega

theorem Safe.family {shape : Shape} (h : shape.Safe) : shape.Family :=
  fun _ _ hk hle hn => (h.narrow hk hle hn).verified

end Shape
end Quantization.Linear
