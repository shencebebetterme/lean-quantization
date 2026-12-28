import Quantization.Pair.OrderGraph

/-!
# Two weights require quadratically many columns in the worst case

Consider 2m rows whose forbidden edges form a complete bipartite graph
with two independent sets of size m ≥ 3. Every column using at most two
values can witness at most one forbidden edge. The two values may vary
by column. The resulting m² lower bound is tight. With three weights,
exactly m columns suffice and this is optimal even allowing all 256 bytes.
-/

namespace Quantization.Order.Cover.Graph

open Assignment Pair

def TwoValues (w : ByteArray) (m n : Nat) : Prop :=
  ∀ c < n, ∃ a b : Int, ∀ i < 2*m, weight w n i c = a ∨ weight w n i c = b

def Opposite (w : ByteArray) (m n : Nat) : Prop :=
  (∀ i < m, ∀ j < m, i ≠ j → SafeAt w n i j) ∧
  (∀ i < m, ∀ j < m, i ≠ j → SafeAt w n (m+i) (m+j)) ∧
  ∀ i < m, ∀ j < m, ¬SafeAt w n i (m+j)

variable {m n i j u v c : Nat} {w : ByteArray} {a b x y t : Int}

private theorem either (hx : x = a ∨ x = b) (hy : y = a ∨ y = b) (ht : t = a ∨ t = b)
    (ne : x ≠ y) : t = x ∨ t = y := by omega

private theorem third (hm : 3 ≤ m) (i u : Nat) : ∃ t < m, i ≠ t ∧ u ≠ t := by
  by_cases p : i ≠ 0 ∧ u ≠ 0
  · exact ⟨0, by omega, p⟩
  by_cases q : i ≠ 1 ∧ u ≠ 1
  · exact ⟨1, by omega, q⟩
  exact ⟨2, by omega, by omega⟩

/-- A conflict between distinct symbols would force a second row on
each side to repeat its side's symbol. Both symbols would be individually
safe with themselves, which makes their mutual sum safe too. -/
private theorem equal_symbols {x y : Nat → Int} (hm : 3 ≤ m)
    (left : ∀ i < m, x i = a ∨ x i = b) (right : ∀ j < m, y j = a ∨ y j = b)
    (ls : ∀ i < m, ∀ u < m, i ≠ u → Safe (x i) (x u))
    (rs : ∀ j < m, ∀ v < m, j ≠ v → Safe (y j) (y v))
    (hi : i < m) (hj : j < m) (bad : ¬ Safe (x i) (y j)) : x i = y j := by
  by_cases eq : x i = y j
  · exact eq
  obtain ⟨u, hu, ne, _⟩ := third hm i i
  obtain ⟨v, hv, diff, _⟩ := third hm j j
  have p := either (left i hi) (right j hj) (left u hu) eq
  have q := either (left i hi) (right j hj) (right v hv) eq
  have l := ls i hi u hu ne
  have r := rs j hj v hv diff
  unfold Safe at *
  omega

private theorem unique_symbol {x : Nat → Int} (hm : 3 ≤ m)
    (values : ∀ i < m, x i = a ∨ x i = b)
    (safe : ∀ i < m, ∀ u < m, i ≠ u → Safe (x i) (x u))
    (hi : i < m) (hu : u < m) (p : ¬ Safe (x i) (x i)) (q : ¬ Safe (x u) (x u)) :
    i = u := by
  by_cases h : i = u
  · exact h
  have ne : x i ≠ x u := fun eq => p (eq.symm ▸ safe i hi u hu h)
  obtain ⟨t, ht, it, ut⟩ := third hm i u
  rcases either (values i hi) (values u hu) (values t ht) ne with l|r
  · exact False.elim (p (l ▸ safe i hi t ht it))
  · exact False.elim (q (r ▸ safe u hu t ht ut))

theorem one_edge (hm : 3 ≤ m) (two : TwoValues w m n) (shape : Opposite w m n)
    (hc : c < n) (hi : i < m) (hj : j < m) (hu : u < m) (hv : v < m)
    (p : ¬Safe (weight w n i c) (weight w n (m+j) c))
    (q : ¬Safe (weight w n u c) (weight w n (m+v) c)) : i = u ∧ j = v := by
  let x := fun i => weight w n i c
  let y := fun j => weight w n (m+j) c
  obtain ⟨a, b, values⟩ := two c hc
  have left : ∀ i < m, x i = a ∨ x i = b := fun i hi => values i (by omega)
  have right : ∀ j < m, y j = a ∨ y j = b := fun j hj => values (m+j) (by omega)
  have ls : ∀ i < m, ∀ u < m, i ≠ u → Safe (x i) (x u) :=
    fun i hi u hu h => shape.1 i hi u hu h c hc
  have rs : ∀ j < m, ∀ v < m, j ≠ v → Safe (y j) (y v) :=
    fun j hj v hv h => shape.2.1 j hj v hv h c hc
  have l := equal_symbols hm left right ls rs hi hj p
  have r := equal_symbols hm left right ls rs hu hv q
  change ¬Safe (x i) (y j) at p
  change ¬Safe (x u) (y v) at q
  exact ⟨unique_symbol hm left ls hi hu (l.symm ▸ p) (r.symm ▸ q),
    unique_symbol hm right rs hj hv (l ▸ p) (r ▸ q)⟩

private theorem capacity {k : Nat} (r : Nat → Nat → Prop)
    (all : ∀ t < k, ∃ c < n, r t c)
    (uniq : ∀ t < k, ∀ u < k, ∀ c < n, r t c → r u c → t = u) : k ≤ n := by
  have witness (t : Nat) : ∃ c, t < k → c < n ∧ r t c := by
    by_cases h : t < k
    · obtain ⟨c, hc⟩ := all t h
      exact ⟨c, fun _ => hc⟩
    exact ⟨0, fun lo => False.elim (h lo)⟩
  let f := fun t => Classical.choose (witness t)
  have nodup : ((List.range k).map f).Nodup := by
    apply List.pairwise_map.mpr
    apply List.Pairwise.imp_of_mem _ List.nodup_range
    intro x y hx hy ne eq
    replace hx := List.mem_range.mp hx
    replace hy := List.mem_range.mp hy
    have first := Classical.choose_spec (witness x) hx
    have second := Classical.choose_spec (witness y) hy
    unfold f at eq
    rw [← eq] at second
    exact ne (uniq x hx y hy _ first.1 first.2 second.2)
  have sub : (List.range k).map f ⊆ List.range n := by
    intro j hj
    obtain ⟨t, ht, rfl⟩ := List.mem_map.mp hj
    exact List.mem_range.mpr (Classical.choose_spec (witness t) (List.mem_range.mp ht)).1
  simpa using nodup.length_le_of_subset sub

private theorem conflict (h : ¬SafeAt w n i j) :
    ∃ c < n, ¬Safe (weight w n i c) (weight w n j c) := by
  apply Classical.byContradiction
  exact fun none => h fun c hc => Classical.byContradiction fun bad => none ⟨c, hc, bad⟩

theorem quadratic (hm : 3 ≤ m) (two : TwoValues w m n) (shape : Opposite w m n) :
    m*m ≤ n := by
  have lt : ∀ t < m*m, t/m < m ∧ t%m < m :=
    fun t h => ⟨Nat.div_lt_of_lt_mul h, Nat.mod_lt t (by omega)⟩
  apply capacity (fun t c => ¬Safe (weight w n (t/m) c) (weight w n (m+t%m) c))
  · exact fun t ht => conflict (shape.2.2 _ (lt t ht).1 _ (lt t ht).2)
  · intro x hx y hy c hc a b
    obtain ⟨p, q⟩ := one_edge hm two shape hc (lt x hx).1 (lt x hx).2
      (lt y hy).1 (lt y hy).2 a b
    rw [← Nat.div_add_mod x m, p, q, Nat.div_add_mod]

/-- The binary upper bound uses one column per cross pair. -/
def binary (m : Nat) : ByteArray :=
  let n := m*m
  ⟨(Array.range (2*m*n)).map fun t =>
    let i := t / n
    let c := t % n
    if i = c/m ∨ i = m+c%m then 127 else 0⟩

theorem binary_size : (binary m).size = 2*m*(m*m) := by
  simp [binary, ByteArray.size]

theorem binary_read (hi : i < 2*m) (hc : c < m*m) :
    weight (binary m) (m*m) i c = if i = c/m ∨ i = m+c%m then 127 else 0 := by
  rw [weight_eq binary_size hi hc, ByteArray.getElem_eq_getElem_data]
  have offset : (i*(m*m)+c)/(m*m) = i := by
    rw [Nat.add_comm, Nat.add_mul_div_right _ _ (by omega), Nat.div_eq_of_lt hc, Nat.zero_add]
  have rem : (i*(m*m)+c)%(m*m) = c := by
    rw [Nat.mul_comm i (m*m), Nat.mul_add_mod, Nat.mod_eq_of_lt hc]
  simp only [binary, Array.getElem_map, Array.getElem_range, offset, rem]
  split <;> rfl

theorem tight : TwoValues (binary m) m (m*m) ∧ Opposite (binary m) m (m*m) := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro c hc
    refine ⟨127, 0, fun i hi => ?_⟩
    rw [binary_read hi hc]
    split <;> simp
  · intro i hi j hj ne c hc
    rw [binary_read (by omega) hc, binary_read (by omega) hc]
    unfold Safe
    split <;> split <;> omega
  · intro i hi j hj ne c hc
    have := Nat.div_lt_of_lt_mul hc
    rw [binary_read (by omega) hc, binary_read (by omega) hc]
    unfold Safe
    split <;> split <;> omega
  · intro i hi j hj safe
    have upper : i*m+j < m*m := by
      have bound := Nat.mul_le_mul_right m hi
      rw [Nat.succ_mul] at bound
      omega
    have div : (i*m+j)/m = i := by
      rw [Nat.add_comm, Nat.add_mul_div_right _ _ (by omega), Nat.div_eq_of_lt hj, Nat.zero_add]
    have rem : (i*m+j)%m = j := by
      rw [Nat.mul_comm i m, Nat.mul_add_mod, Nat.mod_eq_of_lt hj]
    have conflict := safe _ upper
    rw [binary_read (by omega) upper, binary_read (by omega) upper, div, rem] at conflict
    simp [Safe] at conflict

/-! ### Exact dimension when all signed byte values are allowed -/

private def across (m i j : Nat) := if i < m then m+j else j

private theorem within (shape : Opposite w m n) (hi : i < 2*m) (hj : j < 2*m)
    (side : i < m ↔ j < m) (ne : i ≠ j) : SafeAt w n i j := by
  by_cases h : i < m
  · exact shape.1 i h j (side.mp h) ne
  have a := shape.2.1 (i-m) (by omega) (j-m) (by omega) (by omega)
  rwa [Nat.add_sub_of_le (by omega : m ≤ i), Nat.add_sub_of_le (by omega : m ≤ j)] at a

private theorem across_bad (shape : Opposite w m n) (hi : i < 2*m) (hj : j < m) :
    ¬SafeAt w n i (across m i j) := by
  unfold across
  split
  · exact shape.2.2 i (by omega) j hj
  · intro safe
    apply shape.2.2 j hj (i-m) (by omega)
    rw [Nat.add_sub_of_le (by omega : m ≤ i)]
    intro c hc
    simpa [Safe, Int.add_comm] using safe c hc

/-- A row with two conflicting neighbors in a column must be the
strict minimum or strict maximum of that column. -/
private theorem extreme {z : Int} (hy : S8 y) (ht : S8 t)
    (a : ¬Safe x y) (b : ¬Safe x t) (c : Safe y t)
    (other : Safe x z ∨ Safe y z ∨ Safe t z) :
    (x < 0 → x < z) ∧ (0 ≤ x → z < x) := by
  unfold S8 Safe at *
  omega

private def Peak (w : ByteArray) (m n i slot : Nat) : Prop :=
  ∀ j < 2*m, i ≠ j →
    if slot % 2 = 0 then weight w n i (slot/2) < weight w n j (slot/2)
    else weight w n j (slot/2) < weight w n i (slot/2)

/-- If fewer than m columns existed, each row would need to witness
two cross edges in at least one column. -/
private theorem need_peak (shape : Opposite w m n) (short : n < m) (hi : i < 2*m) :
    ∃ slot < 2*n, Peak w m n i slot := by
  apply Classical.byContradiction
  intro none
  apply Nat.not_le_of_gt short
  apply capacity (fun j c => ¬Safe (weight w n i c) (weight w n (across m i j) c))
  · exact fun j hj => conflict (across_bad shape hi hj)
  intro u hu v hv c hc a b
  by_cases eq : u = v
  · exact eq
  let l := across m i u
  let r := across m i v
  have hl : l < 2*m := by unfold l across; split <;> omega
  have hr : r < 2*m := by unfold r across; split <;> omega
  have sl : l < m ↔ ¬i < m := by unfold l across; split <;> omega
  have sr : r < m ↔ ¬i < m := by unfold r across; split <;> omega
  have ne : l ≠ r := by unfold l r across; split <;> omega
  have paired := within shape hl hr (sl.trans sr.symm) ne c hc
  have compare (j : Nat) (hj : j < 2*m) (diff : i ≠ j) :=
    extreme (z := weight w n j c) (weight_s8 w n l c) (weight_s8 w n r c) a b paired (by
      by_cases side : i < m ↔ j < m
      · exact Or.inl (within shape hi hj side diff c hc)
      by_cases left : l = j
      · exact Or.inr (Or.inr (within shape hr hj (by omega) (by omega) c hc))
      · exact Or.inr (Or.inl (within shape hl hj (by omega) left c hc)))
  apply False.elim
  apply none
  by_cases sign : weight w n i c < 0
  · refine ⟨2*c, by omega, fun j hj diff => ?_⟩
    rw [ite_eq_left (by omega : 2*c%2 = 0), show 2*c/2 = c by omega]
    exact (compare j hj diff).1 sign
  · refine ⟨2*c+1, by omega, fun j hj diff => ?_⟩
    rw [ite_eq_right (by omega : ¬(2*c+1)%2 = 0), show (2*c+1)/2 = c by omega]
    exact (compare j hj diff).2 (by omega)

/-- There are at most two strict extrema in each column. -/
theorem minimum (shape : Opposite w m n) : m ≤ n := by
  by_cases short : n < m
  · have enough : 2*m ≤ 2*n := by
      apply capacity (Peak w m n)
      · exact fun _ hi => need_peak shape short hi
      intro i hi j hj slot _ a b
      by_cases eq : i = j
      · exact eq
      have x := a j hj eq
      have y := b i hi (Ne.symm eq)
      split at x <;> split at y <;> omega
    omega
  omega

/-- One column per left vertex. Its right neighbors all carry 2. -/
def ternary (m : Nat) : ByteArray :=
  ⟨(Array.range (2*m*m)).map fun t =>
    if t/m = t%m then 127 else if t/m < m then 0 else 2⟩

theorem ternary_size : (ternary m).size = 2*m*m := by
  simp [ternary, ByteArray.size]

theorem ternary_read (hi : i < 2*m) (hc : c < m) :
    weight (ternary m) m i c = if i = c then 127 else if i < m then 0 else 2 := by
  rw [weight_eq ternary_size hi hc, ByteArray.getElem_eq_getElem_data]
  have offset : (i*m+c)/m = i := by
    rw [Nat.add_comm, Nat.add_mul_div_right _ _ (by omega), Nat.div_eq_of_lt hc, Nat.zero_add]
  have rem : (i*m+c)%m = c := by
    rw [Nat.mul_comm i m, Nat.mul_add_mod, Nat.mod_eq_of_lt hc]
  simp only [ternary, Array.getElem_map, Array.getElem_range, offset, rem]
  split <;> first | rfl | split <;> rfl

theorem linear (m : Nat) : ∃ w : ByteArray, w.size = 2*m*m ∧ Opposite w m m ∧
    ∀ i < 2*m, ∀ c < m, weight w m i c = 0 ∨ weight w m i c = 2 ∨
      weight w m i c = 127 := by
  refine ⟨ternary m, ternary_size, ⟨?_, ?_, ?_⟩, ?_⟩
  · intro i hi j hj ne c hc
    rw [ternary_read (by omega) hc, ternary_read (by omega) hc]
    simp only [ite_eq_left hi, ite_eq_left hj, Safe]
    split <;> split <;> omega
  · intro i hi j hj ne c hc
    rw [ternary_read (by omega) hc, ternary_read (by omega) hc]
    simp [Safe, show m+i ≠ c by omega, show m+j ≠ c by omega,
      show ¬m+i < m by omega, show ¬m+j < m by omega]
  · intro i hi j hj safe
    have a := safe i hi
    rw [ternary_read (by omega) hi, ternary_read (by omega) hi] at a
    simp [Safe, show m+j ≠ i by omega, show ¬m+j < m by omega] at a
  · intro i hi c hc
    rw [ternary_read hi hc]
    split
    · simp
    · split <;> simp

end Quantization.Order.Cover.Graph
