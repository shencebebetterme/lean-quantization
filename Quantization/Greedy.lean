import Quantization.Pair.Head

/-!
# Greedy decoding from captured binary32 rows

Each row contains all vocabulary logits at the position used for one
generation decision. Check the earliest maximum of the exact dyadic
values, including ties between signed zeros. The first stop token or
the length limit must end the trace. Constructing the rows and passing
the chosen tokens and KV cache back to the decoder are external steps.
-/

namespace Quantization.Greedy

structure Config where
  vocab : Nat
  budget : Nat
  eosA : Nat
  eosB : Nat

def qwen : Config := ⟨151936, 16, 151643, 151645⟩

def Fits (c : Config) (logits : ByteArray) (tokens : Array Nat) : Prop :=
  0 < c.vocab ∧ c.eosA < c.vocab ∧ c.eosB < c.vocab ∧
  0 < tokens.size ∧ tokens.size ≤ c.budget ∧ logits.size = tokens.size * c.vocab * 4

instance (c : Config) (a : ByteArray) (t : Array Nat) : Decidable (Fits c a t) := by
  unfold Fits
  infer_instance

def word (c : Config) (a : ByteArray) (r j : Nat) : Nat :=
  Head.le32 a ((r * c.vocab + j) * 4)

def score (c : Config) (a : ByteArray) (r j : Nat) : Int :=
  Head.decode32 (word c a r j)

def Stops (c : Config) (r token : Nat) : Prop :=
  token = c.eosA ∨ token = c.eosB ∨ r + 1 = c.budget

instance (c : Config) (r t : Nat) : Decidable (Stops c r t) := by
  unfold Stops
  infer_instance

def checkRow (c : Config) (a : ByteArray) (rows r token : Nat) : Bool :=
  let best := score c a r token
  decide (token < c.vocab ∧ (r + 1 = rows ↔ Stops c r token)) &&
  (List.range c.vocab).all fun j =>
    let u := word c a r j
    let v := Head.decode32 u
    decide (Head.finite32 u ∧ v ≤ best ∧ (j < token → v < best))

def check (c : Config) (a : ByteArray) (tokens : Array Nat) : Bool :=
  decide (Fits c a tokens) &&
  (List.range tokens.size).all fun r => checkRow c a tokens.size r (tokens.getD r 0)

structure Verdict (c : Config) (a : ByteArray) (rows r token : Nat) : Prop where
  inRange : token < c.vocab
  terminal : r + 1 = rows ↔ Stops c r token
  finite : ∀ j < c.vocab, Head.finite32 (word c a r j)
  maximal : ∀ j < c.vocab, score c a r j ≤ score c a r token
  first : ∀ j < token, score c a r j < score c a r token

variable {c : Config} {a : ByteArray} {t u : Array Nat} {rows r token : Nat}

theorem row_iff : checkRow c a rows r token = true ↔ Verdict c a rows r token := by
  simp only [checkRow, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true, List.mem_range]
  constructor
  · rintro ⟨⟨ht, he⟩, h⟩
    exact ⟨ht, he, fun j hj => (h j hj).1, fun j hj => (h j hj).2.1,
      fun j hj => (h j (Nat.lt_trans hj ht)).2.2 hj⟩
  · intro h
    exact ⟨⟨h.inRange, h.terminal⟩, fun j hj => ⟨h.finite j hj, h.maximal j hj, h.first j⟩⟩

/-- Acceptance is equivalent to the full file and generation contracts. -/
theorem check_iff : check c a t = true ↔
    Fits c a t ∧ ∀ r < t.size, Verdict c a t.size r (t.getD r 0) := by
  simp only [check, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true, List.mem_range, row_iff]

/-- None of the default bytes of the total reader are used on a valid row. -/
theorem offset_lt (h : Fits c a t) (hr : r < t.size) {j : Nat} (hj : j < c.vocab) :
    (r * c.vocab + j) * 4 + 3 < a.size := by
  have hsize := h.2.2.2.2.2
  have := Head.matrix_lt hr hj
  omega

/-- The streaming comparison certifies the same token as the recursive
    first-index specification, without computing it on a large vocabulary. -/
theorem Verdict.argmax (h : Verdict c a rows r token) {n : Nat} (hn : c.vocab = n + 1) :
    (ArgMax.first (n := n) fun j => score c a r j.val).val = token := by
  let f : Fin (n + 1) → Int := fun j => score c a r j.val
  let w := ArgMax.first f
  have ht : token < n + 1 := hn ▸ h.inRange
  have hw : w.val < c.vocab := hn.symm ▸ w.isLt
  have hv := ArgMax.first_spec f ⟨token, ht⟩
  change score c a r token ≤ score c a r w.val ∧
    (token < w.val → score c a r token < score c a r w.val) at hv
  change w.val = token
  exact Nat.le_antisymm (Nat.le_of_not_lt fun he => Int.not_lt.mpr (h.maximal _ hw) (hv.2 he))
    (Nat.le_of_not_lt fun he => Int.not_lt.mpr hv.1 (h.first _ he))

/-- For fixed logit bytes, no second token sequence can be accepted. -/
theorem unique (ht : check c a t = true) (hu : check c a u = true) : t = u := by
  obtain ⟨ft, vt⟩ := check_iff.mp ht
  obtain ⟨fu, vu⟩ := check_iff.mp hu
  have size : t.size = u.size := Nat.eq_of_mul_eq_mul_right ft.1
    (Nat.eq_of_mul_eq_mul_right (by decide : 0 < 4)
      (ft.2.2.2.2.2.symm.trans fu.2.2.2.2.2))
  apply Array.ext size
  intro i hi hi'
  have hn : c.vocab = c.vocab - 1 + 1 := by have := ft.1; omega
  have he := ((vt i hi).argmax hn).symm.trans ((vu i hi').argmax hn)
  simpa [Array.getD, hi, hi'] using he

end Quantization.Greedy
