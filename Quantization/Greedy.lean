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

namespace Quantization.Greedy.Rows

/-!
## Streaming teacher-forced rows

A block has one little-endian signed 32-bit prediction per vocabulary row.
Rows are independent. A token that would stop generation has no special
meaning here. The inner loop uses bounded word operations, with comparisons
proved equivalent to those on exact integers in units of 2⁻¹⁴⁹.
-/

@[inline] def read (a : @& ByteArray) (i : USize) (h : i.toNat+3 < a.size) : UInt32 :=
  have next (offset : USize) (small : offset.toNat ≤ 3) : (i+offset).toNat < a.size := by
    rw [USize.toNat_add]
    exact Nat.lt_of_le_of_lt (Nat.mod_le _ _) (by omega)
  (a.uget i (by omega)).toUInt32 + 256 * ((a.uget (i+1) (next _ (by simp))).toUInt32 +
    256 * ((a.uget (i+2) (next _ (by simp))).toUInt32 +
      256 * (a.uget (i+3) (next _ (by simp))).toUInt32))

/-- A monotone key with both encodings of zero at 2³¹. -/
@[inline] def rank (u : UInt32) := if u < 0x80000000 then 0x80000000 + u else 0 - u
@[inline] def good (u best : UInt32) (earlier : Bool) : Bool :=
  decide (u % 0x80000000 < 0x7f800000) &&
    (if earlier then decide (rank u < best) else decide (rank u ≤ best))

private theorem prev {base stop : USize} (h : base < stop)
    (aligned : ∃ n : Nat, stop.toNat = base.toNat + 4*n) :
    (stop-4).toNat + 4 = stop.toNat := by
  obtain ⟨n, hn⟩ := aligned
  have gap := USize.lt_iff_toNat_lt.mp h
  have enough : (4:USize) ≤ stop := USize.le_iff_toNat_le.mpr (by simp; omega)
  rw [USize.toNat_sub_of_le _ _ enough]
  simp
  omega

/-- Inspect the half-open interval in reverse, one word per tail call. -/
def scan (a : @& ByteArray) (base winner : USize) (best : UInt32)
    (stop : USize) (bound : stop.toNat ≤ a.size)
    (aligned : ∃ n : Nat, stop.toNat = base.toNat + 4*n) : Bool :=
  if h : base < stop then
    have step := prev h aligned
    let u := read a (stop-4) (by omega)
    good u best (decide (stop-4 < winner)) && scan a base winner best (stop-4) (by omega)
      (by have gap := USize.lt_iff_toNat_lt.mp h; obtain ⟨n, hn⟩ := aligned; exact ⟨n-1, by omega⟩)
  else true
termination_by stop.toNat
decreasing_by omega

def row (a : ByteArray) (base vocab winner : Nat) : Bool :=
  if h : winner < vocab ∧ base + 4*vocab ≤ a.size ∧ a.size < USize.size then
    let s := USize.ofNatLT base (by omega)
    let t := USize.ofNatLT (base+4*winner) (by omega)
    let e := USize.ofNatLT (base+4*vocab) (by omega)
    scan a s t (rank (read a t (by simp only [t, USize.toNat_ofNatLT]; omega))) e
      (by simp only [e, USize.toNat_ofNatLT]; omega)
      ⟨vocab, by simp only [s,e, USize.toNat_ofNatLT]⟩
  else false

def Fits (a pred : ByteArray) (vocab rows : Nat) : Prop :=
  0 < vocab ∧ vocab ≤ 2^31 ∧ 0 < rows ∧ a.size = rows*vocab*4 ∧
    pred.size = rows*4 ∧ a.size < USize.size

instance (a pred : ByteArray) (vocab rows : Nat) : Decidable (Fits a pred vocab rows) := by
  unfold Fits
  infer_instance

def check (a pred : ByteArray) (vocab rows : Nat) : Bool :=
  decide (Fits a pred vocab rows) &&
    (List.range rows).all fun i => row a (i*vocab*4) vocab (Head.le32 pred (i*4))

private def mag (m : Nat) : Nat :=
  if m/2^23 = 0 then m%2^23 else (2^23 + m%2^23) <<< (m/2^23-1)

/-- Append 29 zero fraction bits, retaining the exponent field. This
    reuses the exact order proof for 52-bit significand fractions. -/
private theorem scale (m : Nat) : Score.units (m*2^29) = mag m * 2^29 := by
  unfold Score.units mag
  rw [show Score.bin = 2^23*2^29 by decide, Nat.mul_div_mul_right _ _ (by decide),
    Nat.mul_mod_mul_right, Nat.shiftLeft_eq]
  by_cases h : m < 2^23
  · rw [ite_eq_left (by omega), Nat.div_eq_of_lt h, ite_eq_left rfl, Nat.mod_eq_of_lt h]
  · rw [ite_eq_right (by omega), ite_eq_right (by omega), ← Nat.add_mul, Nat.mul_right_comm]

private theorem mag_lt (x y : Nat) : mag x < mag y ↔ x < y := by
  have h := Score.units_lt_iff (x*2^29) (y*2^29)
  rw [scale, scale] at h
  omega

private theorem mag_zero (m : Nat) : mag m = 0 ↔ m = 0 := by
  have h := mag_lt 0 m
  rw [show mag 0 = 0 by decide] at h
  omega

private theorem rank_nat (u : UInt32) :
    (rank u).toNat = if u.toNat < 2^31 then 2^31+u.toNat%2^31 else 2^31-u.toNat%2^31 := by
  have := u.toNat_lt
  unfold rank
  split
  · rename_i h
    have := UInt32.lt_iff_toNat_lt.mp h
    simp only [UInt32.toNat_add, UInt32.toNat_ofNat] at *
    split <;> omega
  · rename_i h
    rw [UInt32.lt_iff_toNat_lt] at h
    simp only [UInt32.toNat_sub, UInt32.toNat_ofNat] at *
    split <;> omega

theorem rank_le (u v : UInt32) :
    rank u ≤ rank v ↔ Head.decode32 u.toNat ≤ Head.decode32 v.toNat := by
  have dec (b : UInt32) : Head.decode32 b.toNat =
      if b.toNat < 2^31 then (mag (b.toNat%2^31) : Int) else -(mag (b.toNat%2^31) : Int) := rfl
  rw [UInt32.le_iff_toNat_le, rank_nat, rank_nat, dec, dec]
  have hu := mag_zero (u.toNat%2^31)
  have hv := mag_zero (v.toNat%2^31)
  have huv := mag_lt (u.toNat%2^31) (v.toNat%2^31)
  have hvu := mag_lt (v.toNat%2^31) (u.toNat%2^31)
  split <;> split <;> omega

theorem rank_lt (u v : UInt32) :
    rank u < rank v ↔ Head.decode32 u.toNat < Head.decode32 v.toNat := by
  rw [← Int.not_le, ← rank_le, UInt32.lt_iff_toNat_lt, UInt32.le_iff_toNat_le]
  omega

theorem finite_iff (u : UInt32) : u % 0x80000000 < 0x7f800000 ↔ Head.finite32 u.toNat := by
  have := u.toNat_lt
  simp only [UInt32.lt_iff_toNat_lt, UInt32.toNat_mod, UInt32.toNat_ofNat, Head.finite32]
  change u.toNat % 2^31 < 255 * 2^23 ↔ _
  omega

private theorem get_eq (a : ByteArray) (i : USize) (h : i.toNat < a.size) :
    (a.uget i h).toNat = Head.byte a i.toNat := by
  simp only [Head.byte, getElem?_pos a i.toNat h]
  rfl

/-- Every byte used by the unboxed reader agrees with the specification.
    The interval bounds rule out wraparound of the machine index. -/
theorem read_eq (a : ByteArray) (i : USize) (h : i.toNat+3 < a.size)
    (hs : a.size < USize.size) : (read a i h).toNat = Head.le32 a i.toNat := by
  have next (j : USize) (small : j.toNat ≤ 3) : (i+j).toNat = i.toNat+j.toNat := by
    rw [USize.toNat_add, Nat.mod_eq_of_lt (show i.toNat+j.toNat < USize.size by omega)]
  have byte (k : Nat) : Head.byte a k < 256 := UInt8.toNat_lt _
  have b0 := byte i.toNat
  have b1 := byte (i.toNat+1)
  have b2 := byte (i.toNat+2)
  have b3 := byte (i.toNat+3)
  simp only [read, UInt32.toNat_add, UInt32.toNat_mul, UInt32.toNat_ofNat,
    UInt8.toNat_toUInt32, get_eq, next 1 (by simp), next 2 (by simp), next 3 (by simp),
    Head.le32]
  simp
  omega

private theorem good_iff (u v : UInt32) (i w : USize) :
    good u (rank v) (decide (i < w)) = true ↔
      Head.finite32 u.toNat ∧ Head.decode32 u.toNat ≤ Head.decode32 v.toNat ∧
      (i.toNat < w.toNat → Head.decode32 u.toNat < Head.decode32 v.toNat) := by
  simp only [good, Bool.and_eq_true, decide_eq_true_eq, USize.lt_iff_toNat_lt, finite_iff]
  apply and_congr_right
  intro _
  split <;> simp only [decide_eq_true_eq, rank_lt, rank_le] <;> omega

private theorem scan_iff (a : ByteArray) (base winner : USize) (best : UInt32)
    (n : Nat) (hs : a.size < USize.size) (stop : USize) (bound : stop.toNat ≤ a.size)
    (aligned : ∃ k : Nat, stop.toNat = base.toNat + 4*k)
    (len : stop.toNat = base.toNat + 4*n) :
    scan a base winner (rank best) stop bound aligned = true ↔
      ∀ j < n, let u := Head.le32 a (base.toNat + 4*j)
               Head.finite32 u ∧ Head.decode32 u ≤ Head.decode32 best.toNat ∧
                 (base.toNat + 4*j < winner.toNat → Head.decode32 u < Head.decode32 best.toNat) := by
  induction n generalizing stop with
  | zero =>
    have gap : ¬ base < stop := by rw [USize.lt_iff_toNat_lt]; omega
    rw [scan, dite_eq_right gap]
    simp
  | succ n ih =>
    have gap : base < stop := USize.lt_iff_toNat_lt.mpr (by omega)
    have step := prev gap aligned
    have eq : (stop-4).toNat = base.toNat + 4*n := by omega
    rw [scan, dite_eq_left gap]
    dsimp only
    rw [Bool.and_eq_true, ih (stop-4) _ _ eq, good_iff, read_eq _ _ _ hs, eq,
      Nat.forall_lt_succ_right, and_comm]

private theorem row_iff (a : ByteArray) (base vocab winner : Nat)
    (bound : base + 4*vocab ≤ a.size) (hs : a.size < USize.size) :
    row a base vocab winner = true ↔
      winner < vocab ∧ ∀ j < vocab, let u := Head.le32 a (base + 4*j)
                                    let best := Head.decode32 (Head.le32 a (base + 4*winner))
                                    Head.finite32 u ∧ Head.decode32 u ≤ best ∧
                                      (j < winner → Head.decode32 u < best) := by
  unfold row
  split
  · rename_i h
    dsimp only
    rw [scan_iff _ _ _ _ vocab hs _ _ _ (by simp only [USize.toNat_ofNatLT]),
      read_eq _ _ _ hs]
    simp only [USize.toNat_ofNatLT, h.1, true_and, Nat.add_lt_add_iff_left,
      Nat.mul_lt_mul_left (by decide : 0 < 4)]
  · rename_i h
    simp [show ¬ winner < vocab by omega]

/-- A row is accepted exactly when every cell is finite and the claim
    equals the recursively specified earliest maximum. -/
theorem row_argmax (a : ByteArray) (base n winner : Nat)
    (bound : base + 4*(n+1) ≤ a.size) (hs : a.size < USize.size) :
    row a base (n+1) winner = true ↔
      (∀ j < n+1, Head.finite32 (Head.le32 a (base+4*j))) ∧
      (ArgMax.first (n := n) fun j => Head.decode32 (Head.le32 a (base+4*j.val))).val = winner := by
  rw [row_iff _ _ _ _ bound hs]
  let f : Fin (n+1) → Int := fun j => Head.decode32 (Head.le32 a (base+4*j.val))
  let w := ArgMax.first f
  constructor
  · rintro ⟨ht, h⟩
    refine ⟨fun j hj => (h j hj).1, ?_⟩
    have hv := ArgMax.first_spec f ⟨winner, ht⟩
    have hw := (h w.val w.isLt).2
    change w.val = winner
    exact Nat.le_antisymm (Nat.le_of_not_lt fun he => Int.not_lt.mpr hw.1 (hv.2 he))
      (Nat.le_of_not_lt fun he => Int.not_lt.mpr hv.1 (hw.2 he))
  · rintro ⟨finite, rfl⟩
    exact ⟨w.isLt, fun j hj => ⟨finite j hj, ArgMax.first_spec f ⟨j, hj⟩⟩⟩

variable {a pred : ByteArray} {vocab rows n : Nat}

/-- Both raw buffers are read within their true extents. The fallback
    zero of the total byte specification cannot affect any accepted cell. -/
theorem offset_lt (h : Fits a pred vocab rows) {i j : Nat}
    (hi : i < rows) (hj : j < vocab) :
    i*4+3 < pred.size ∧ (i*vocab+j)*4+3 < a.size := by
  obtain ⟨_, _, _, ha, hp, _⟩ := h
  have := Head.matrix_lt hi hj
  omega

/-- Full equivalence for any positive vocabulary, including every byte
    of each logit and prediction, with no generation stopping condition. -/
theorem check_iff : check a pred (n+1) rows = true ↔
    Fits a pred (n+1) rows ∧ ∀ i < rows,
      (∀ j < n+1, Head.finite32 (Head.le32 a ((i*(n+1)+j)*4))) ∧
      (ArgMax.first (n := n) fun j =>
        Head.decode32 (Head.le32 a ((i*(n+1)+j.val)*4))).val = Head.le32 pred (i*4) := by
  simp only [check, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true, List.mem_range]
  apply and_congr_right
  intro h
  apply forall_congr'
  intro i
  apply forall_congr'
  intro hi
  have bound : i*(n+1)*4 + 4*(n+1) ≤ a.size := by
    have := (offset_lt h hi (Nat.lt_succ_self n)).2
    omega
  rw [row_argmax _ _ _ _ bound h.2.2.2.2.2]
  simp only [Nat.add_mul, Nat.mul_comm 4]

/-- One block supplied by the external file reader. -/
structure Block where
  logits : ByteArray
  ids : ByteArray
  rows : Nat

def join (x y : Block) : Block := ⟨x.logits ++ y.logits, x.ids ++ y.ids, x.rows+y.rows⟩

/-- Used only in the specification. The executable never concatenates the files. -/
def flatten : List Block → Block
  | [] => ⟨ByteArray.empty, ByteArray.empty, 0⟩
  | x :: xs => join x (flatten xs)

def cells (x : Block) (n i : Nat) (j : Fin (n+1)) : Nat :=
  Head.le32 x.logits ((i*(n+1)+j.val)*4)

def Decision {n : Nat} (f : Fin (n+1) → Nat) (id : Nat) : Prop :=
  (∀ j, Head.finite32 (f j)) ∧ (ArgMax.first fun j => Head.decode32 (f j)).val = id

/-- No machine-word bound is imposed on the logical concatenation. -/
structure Correct (n : Nat) (x : Block) : Prop where
  logits : x.logits.size = x.rows*(n+1)*4
  ids : x.ids.size = x.rows*4
  decisions : ∀ i < x.rows, Decision (cells x n i) (Head.le32 x.ids (i*4))

private theorem left {a b : ByteArray} {i : Nat} (h : i+3 < a.size) :
    Head.le32 (a ++ b) i = Head.le32 a i := by
  have byte (k : Nat) (hk : k < a.size) : Head.byte (a ++ b) k = Head.byte a k := by
    have hl : k < (a ++ b).size := by rw [ByteArray.size_append]; omega
    simp only [Head.byte, getElem?_pos (a ++ b) k hl, getElem?_pos a k hk, ByteArray.getElem_append_left hk]
  rw [Head.le32, Head.le32, byte i (by omega), byte (i+1) (by omega),
    byte (i+2) (by omega), byte (i+3) h]

private theorem right {a b : ByteArray} {i : Nat} (h : i+3 < b.size) :
    Head.le32 (a ++ b) (a.size+i) = Head.le32 b i := by
  have byte (k : Nat) (hk : k < b.size) : Head.byte (a ++ b) (a.size+k) = Head.byte b k := by
    have hr : a.size + k < (a ++ b).size := by rw [ByteArray.size_append]; omega
    simp only [Head.byte, getElem?_pos (a ++ b) (a.size+k) hr, getElem?_pos b k hk,
      ByteArray.getElem_append_right (Nat.le_add_right a.size k)]
    simp
  simp only [Head.le32, Nat.add_assoc, byte i (by omega), byte (i+1) (by omega),
    byte (i+2) (by omega), byte (i+3) h]

private theorem Correct.bounds {x : Block} {n i : Nat} (h : Correct n x) (hi : i < x.rows) :
    i*4+3 < x.ids.size ∧ ∀ j < n+1, (i*(n+1)+j)*4+3 < x.logits.size := by
  rw [h.ids, h.logits]
  refine ⟨by omega, fun j hj => ?_⟩
  have := Head.matrix_lt hi hj
  omega

theorem Correct.join {x y : Block} {n : Nat} (hx : Correct n x) (hy : Correct n y) :
    Correct n (Rows.join x y) := by
  constructor
  · simp only [Rows.join, ByteArray.size_append, hx.logits, hy.logits, Nat.add_mul]
  · simp only [Rows.join, ByteArray.size_append, hx.ids, hy.ids, Nat.add_mul]
  intro i hi
  change i < x.rows + y.rows at hi
  by_cases small : i < x.rows
  · obtain ⟨hp, ha⟩ := hx.bounds small
    have eq : cells (Rows.join x y) n i = cells x n i := by
      funext j
      exact left (ha _ j.isLt)
    rw [eq]
    change Decision _ (Head.le32 (x.ids ++ y.ids) _)
    rw [left hp]
    exact hx.decisions i small
  · obtain ⟨r, rfl⟩ := Nat.exists_eq_add_of_le (Nat.le_of_not_lt small)
    have hr : r < y.rows := by omega
    obtain ⟨hp, ha⟩ := hy.bounds hr
    have eq : cells (Rows.join x y) n (x.rows+r) = cells y n r := by
      funext j
      simp only [cells, Rows.join, Nat.add_mul, Nat.add_assoc]
      rw [← hx.logits]
      simpa only [Nat.add_mul] using right (a := x.logits) (ha _ j.isLt)
    rw [eq]
    change Decision _ (Head.le32 (x.ids ++ y.ids) _)
    rw [Nat.add_mul, ← hx.ids, right hp]
    exact hy.decisions r hr

/-- Checking successive blocks establishes exact first-index decisions over
    the two ordered concatenations, including rows at each block boundary. -/
theorem stream {n : Nat} {xs : List Block}
    (h : ∀ x ∈ xs, check x.logits x.ids (n+1) x.rows = true) :
    Correct n (flatten xs) := by
  induction xs with
  | nil =>
    exact ⟨by simp [flatten], by simp [flatten], fun _ hi => (Nat.not_lt_zero _ hi).elim⟩
  | cons x xs ih =>
    obtain ⟨fit, valid⟩ := check_iff.mp (h x (List.mem_cons_self ..))
    apply Correct.join _ (ih fun y hy => h y (List.mem_cons_of_mem _ hy))
    exact ⟨fit.2.2.2.1, fit.2.2.2.2.1, fun i hi =>
      ⟨fun j => (valid i hi).1 j.val j.isLt, (valid i hi).2⟩⟩

/-- Changing block boundaries cannot change the number of predictions
    or any accepted token when the full sequence of logit bytes is fixed. -/
theorem stream_unique {n : Nat} {xs ys : List Block}
    (hx : ∀ x ∈ xs, check x.logits x.ids (n+1) x.rows = true)
    (hy : ∀ y ∈ ys, check y.logits y.ids (n+1) y.rows = true)
    (he : (flatten xs).logits = (flatten ys).logits) :
    (flatten xs).rows = (flatten ys).rows ∧ ∀ i < (flatten xs).rows,
      Head.le32 (flatten xs).ids (i*4) = Head.le32 (flatten ys).ids (i*4) := by
  have p := stream hx
  have q := stream hy
  have eq : (flatten xs).rows = (flatten ys).rows := by
    apply Nat.eq_of_mul_eq_mul_right (Nat.succ_pos n)
    apply Nat.eq_of_mul_eq_mul_right (by decide : 0 < 4)
    rw [← p.logits, ← q.logits, he]
  refine ⟨eq, fun i hi => ?_⟩
  have w := (p.decisions i hi).2
  have v := (q.decisions i (eq ▸ hi)).2
  have rows : cells (flatten xs) n i = cells (flatten ys) n i := by
    funext j
    simp only [cells, he]
  rw [rows] at w
  exact w.symm.trans v

end Quantization.Greedy.Rows
