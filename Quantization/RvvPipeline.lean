import Quantization.Audit

/-!
RV64V rescaling, including the observable saturation flag.

Model the arithmetic of one active lane in `examples/rvv/rescale.s` at
fixed widths. The inputs have already been loaded. `roundoff` supplies
the signed rounding rule for vssra and the shift-zero vnclip steps just
saturate. Theorems below also describe how to accumulate vxsat across
chunks. They make no claims about address calculation or instruction decode.
-/

namespace Quantization.RvvPipeline

inductive Path where
  | rne
  | rnu
  | repaired
  deriving Repr, DecidableEq

/-- The second component is a saturation event. It contributes to vxsat
    even if two different computations produce identical output bytes. -/
def narrow {w : Nat} (k : Nat) (x : BitVec w) : BitVec k × Bool :=
  let y := clip (-(2 ^ (k - 1))) (2 ^ (k - 1) - 1) x.toInt
  (BitVec.ofInt k y, x.toInt != y)

/-- Three signed zero-shift vnclip instructions, with sticky saturation. -/
def pack (x : BitVec 64) : BitVec 8 × Bool :=
  let (a, sa) := narrow 32 x
  let (b, sb) := narrow 16 a
  let (c, sc) := narrow 8 b
  (c, sa || sb || sc)

/-- Narrowing in stages preserves both the result and the saturation event.
    This holds even when the first two instructions already saturated. -/
theorem pack_eq (x : BitVec 64) : pack x = narrow 8 x := by
  simp only [pack, narrow]
  have h32 := clip_bounds (by decide : (-2 ^ (32 - 1) : Int) ≤ 2 ^ (32 - 1) - 1) x.toInt
  rw [BitVec.toInt_ofInt_eq_self (by decide) h32.1 (by omega)]
  let a := clip (-2 ^ (32 - 1)) (2 ^ (32 - 1) - 1) x.toInt
  have h16 := clip_bounds (by decide : (-2 ^ (16 - 1) : Int) ≤ 2 ^ (16 - 1) - 1) a
  rw [BitVec.toInt_ofInt_eq_self (by decide) h16.1 (by omega)]
  apply Prod.ext
  · apply congrArg (BitVec.ofInt 8)
    unfold a clip
    omega
  · apply Bool.eq_iff_iff.mpr
    simp only [Bool.or_eq_true, bne_iff_ne]
    unfold a clip
    omega

/-- vsext.vf8 followed by vsub.vx and vmul.vx, all arithmetic at SEW=64. -/
def product (x iz : BitVec 8) (m : Int) : BitVec 64 :=
  (x.signExtend 64 - iz.signExtend 64) * BitVec.ofInt 64 m

theorem product_eq (x iz : BitVec 8) (m : Int) :
    product x iz m = BitVec.ofInt 64 ((x.toInt - iz.toInt) * m) := by
  have ext (b : BitVec 8) : b.signExtend 64 = BitVec.ofInt 64 b.toInt := by
    rw [← BitVec.toInt_signExtend_of_le (x := b) (v := 64) (by decide), BitVec.ofInt_toInt]
  rw [product, ext x, ext iz, BitVec.sub_eq_add_neg, ← BitVec.ofInt_neg,
      ← BitVec.ofInt_add, ← BitVec.ofInt_mul]
  rfl

/-- Three variants of vssra. In the third path vand, vmseq and masked vadd
    repair exactly one residue class of the 64-bit product. -/
def shifted (path : Path) (p : BitVec 64) (s : Nat) : BitVec 64 :=
  let mode := if path = .rne then Mode.rne else Mode.rnu
  let r := BitVec.ofInt 64 (roundoff mode p.toInt (s % 64))
  if path = .repaired ∧ maskedLow p (s + 1) = 2 ^ (s - 1) then
    r + BitVec.ofInt 64 (-1)
  else r

/-- The intended unbounded integer result before adding the zero point. -/
def target (path : Path) (n : Int) (s : Nat) : Int :=
  match path with
  | .rne | .repaired => nearestEven n (2 ^ s)
  | .rnu => nearestUp n (2 ^ s)

theorem shifted_eq (path : Path) {v m : Int} {s : Nat} (h : Valid32 v m s) :
    shifted path (BitVec.ofInt 64 (v * m)) s =
      BitVec.ofInt 64 (target path (v * m) s) := by
  have ⟨h₀, h₁⟩ := product_bounds h
  have hs := h.2.2.2.2.1
  have hu := h.2.2.2.2.2.1
  have ht := evenTie_mask (v * m) (by omega : 0 < s) hu
  have hp : (BitVec.ofInt 64 (v * m)).toInt = v * m :=
    BitVec.toInt_ofInt_eq_self (by decide) (by omega) (by omega)
  cases path <;>
    simp [shifted, hp, Nat.mod_eq_of_lt (by omega : s < 64), roundoff_eq, target, ← ht]
  have hd := delta (v * m) (pow2_pos s)
  split
  · change BitVec.ofInt 64 _ + BitVec.ofInt 64 (-1) = _
    rw [← BitVec.ofInt_add]
    apply congrArg (BitVec.ofInt 64)
    rename_i htie
    rw [ite_eq_left htie] at hd
    omega
  · apply congrArg (BitVec.ofInt 64)
    rename_i htie
    rw [ite_eq_right htie] at hd
    omega

/-- The active lane in the instruction probe. The input and both zero
    points are signed bytes. Addition and multiplication wrap at 64 bits. -/
def lane (p : Params) (path : Path) (x : BitVec 8) : BitVec 8 × Bool :=
  let prod := product x (BitVec.ofInt 8 p.iz) p.m
  pack (shifted path prod p.s + BitVec.ofInt 64 p.oz)

/-- Direct mathematical specification, before narrowing, paired with the
    event "saturation changed the unbounded integer result". -/
def observe (y : Int) : BitVec 8 × Bool :=
  (BitVec.ofInt 8 (clip (-128) 127 y), y != clip (-128) 127 y)

theorem lane_eq {p : Params} (hp : p.Legal) (path : Path) (x : BitVec 8) :
    lane p path x = observe (target path (p.product x.toInt) p.s + p.oz) := by
  have hx : Int8Value x.toInt := by
    have h₀ := BitVec.le_toInt x
    have h₁ := BitVec.toInt_lt (x := x)
    unfold Int8Value
    omega
  have hi : (BitVec.ofInt 8 p.iz).toInt = p.iz :=
    BitVec.toInt_ofInt_eq_self (by decide) hp.2.1.1 (by have := hp.2.1.2; omega)
  have h := hp.2.2.2 x.toInt hx
  have hb := Params.result_fits hp hx
  dsimp at hb
  rw [applyScale32_eq _ _ hp.shift.1] at hb
  have hd := delta (p.product x.toInt) (pow2_pos p.s)
  have hr :
      (BitVec.ofInt 64 (target path (p.product x.toInt) p.s + p.oz)).toInt =
        target path (p.product x.toInt) p.s + p.oz := by
    unfold Params.product at *
    apply BitVec.toInt_ofInt_eq_self (by decide)
    all_goals cases path <;> simp only [target] <;> omega
  simp only [lane, product_eq, hi, shifted_eq path h, ← BitVec.ofInt_add, pack_eq]
  unfold Params.product at *
  rw [narrow, hr]
  rfl

/-- A vector step propagates a sticky input flag. Only active lanes are supplied. -/
def run (p : Params) (path : Path) (sat : Bool) (xs : List (BitVec 8)) :
    List (BitVec 8) × Bool :=
  let ys := xs.map (lane p path)
  (ys.map Prod.fst, sat || ys.any Prod.snd)

theorem run_append (p : Params) (path : Path) (sat : Bool) (xs ys : List (BitVec 8)) :
    run p path sat (xs ++ ys) =
      let left := run p path sat xs
      let right := run p path left.2 ys
      (left.1 ++ right.1, right.2) := by
  simp [run, Bool.or_assoc]

/-- The mask repair preserves all signed result bytes and the final flag,
    even with an already-set flag, for any number of active lanes. -/
theorem repair_preserves_flag {p : Params} (hp : p.Legal) (sat : Bool)
    (xs : List (BitVec 8)) :
    run p .repaired sat xs = run p .rne sat xs := by
  have he : lane p .repaired = lane p .rne := by
    funext x
    rw [lane_eq hp, lane_eq hp]
    rfl
  simp only [run, he]

/-- All 256 bytes agree on this parameter set. Only RNU saturates, at +127. -/
def flagCase : Params := ⟨1073741824, 38, -1, 127⟩

theorem flagCase_legal : flagCase.Legal := (Params.valid_iff _).mp (by decide)

theorem flagCase_lane (x : BitVec 8) :
    lane flagCase .rne x = (127#8, false) ∧
    lane flagCase .rnu x = (127#8, x.toInt == 127) := by
  rw [lane_eq flagCase_legal, lane_eq flagCase_legal]
  have hl := BitVec.le_toInt x
  have hu := BitVec.toInt_lt (x := x)
  have he : target .rne (flagCase.product x.toInt) flagCase.s = 0 := by
    unfold target Params.product flagCase nearestEven
    dsimp
    split <;> omega
  have hn : target .rnu (flagCase.product x.toInt) flagCase.s =
      if x.toInt = 127 then 1 else 0 := by
    unfold target Params.product flagCase nearestUp
    dsimp
    split <;> omega
  rw [he, hn]
  by_cases hx : x.toInt = 127
  · rw [ite_eq_left hx, hx]
    decide
  · rw [ite_eq_right hx, beq_eq_false_iff_ne.mpr hx]
    decide

/-- Two quantizations can disagree on a one-unit step exactly at an endpoint
    of the saturation range even when the stored bytes are identical. -/
theorem observe_step (y : Int) :
    observe y ≠ observe (y + 1) ↔ -129 ≤ y ∧ y ≤ 127 := by
  have hob (a : Int) : (observe a).1.toInt = clip (-128) 127 a := by
    have hb := clip_bounds (by decide : (-128 : Int) ≤ 127) a
    exact BitVec.toInt_ofInt_eq_self (by decide) hb.1 (by omega)
  have heq (a b : Int) : observe a = observe b ↔
      clip (-128) 127 a = clip (-128) 127 b ∧
      ((a ≠ clip (-128) 127 a) ↔ (b ≠ clip (-128) 127 b)) := by
    rw [Prod.ext_iff, ← BitVec.toInt_inj, hob, hob, Bool.eq_iff_iff]
    simp only [observe, bne_iff_ne]
  rw [Ne, heq]
  unfold clip
  omega

/-- Exact condition for substituting the RNU lane for RNE when the client
    observes the output byte and the saturation event. -/
theorem mismatch_with_flag {p : Params} (hp : p.Legal) (x : BitVec 8) :
    lane p .rne x ≠ lane p .rnu x ↔
      evenTie (p.product x.toInt) (2 ^ p.s) ∧
      -129 ≤ p.product x.toInt / 2 ^ p.s + p.oz ∧
      p.product x.toInt / 2 ^ p.s + p.oz ≤ 127 := by
  rw [lane_eq hp, lane_eq hp]
  let n := p.product x.toInt
  let d := (2 : Int) ^ p.s
  change observe (nearestEven n d + p.oz) ≠ observe (nearestUp n d + p.oz) ↔ _
  have hd := delta n (show 0 < d from pow2_pos p.s)
  by_cases h : evenTie n d
  · have he : nearestEven n d = n / d := by
      unfold evenTie at h
      unfold nearestEven
      dsimp
      split <;> omega
    rw [ite_eq_left h, he] at hd
    rw [he, show nearestUp n d + p.oz = n / d + p.oz + 1 by omega, observe_step]
    exact (and_iff_right h).symm
  · rw [ite_eq_right h] at hd
    rw [show nearestUp n d = nearestEven n d by omega]
    exact iff_of_false (by simp) (fun he => h he.1)


/-- Inputs that distinguish the two paths when vxsat is observable. -/
def witnesses (p : Params) : List Int :=
  bytes.filter fun i =>
    let x := BitVec.ofInt 8 i
    lane p .rne x != lane p .rnu x

def accept (p : Params) : Bool := p.valid && (witnesses p).isEmpty

theorem witnesses_empty (p : Params) :
    witnesses p = [] ↔ ∀ x, lane p .rne x = lane p .rnu x := by
  simp [witnesses, List.filter_eq_nil_iff, mem_bytes]
  constructor
  · intro h x
    have hx : Int8Value x.toInt := by
      have h₀ := BitVec.le_toInt x
      have h₁ := BitVec.toInt_lt (x := x)
      unfold Int8Value
      omega
    simpa only [BitVec.ofInt_toInt] using h x.toInt hx
  · exact fun h i _ => h (BitVec.ofInt 8 i)

/-- Exhaustion of all signed bytes decides replacement on *all* finite inputs
    and either incoming vxsat value. Singleton inputs suffice for necessity. -/
theorem accept_iff (p : Params) :
    accept p = true ↔ p.Legal ∧ ∀ sat xs, run p .rne sat xs = run p .rnu sat xs := by
  rw [accept, Bool.and_eq_true, Params.valid_iff, List.isEmpty_iff, witnesses_empty]
  refine and_congr_right fun _ => ⟨?_, ?_⟩
  · intro h sat xs
    rw [run, run, funext h]
  · intro h x
    have hx := h false [x]
    simpa [run, Prod.ext_iff] using hx

/-- The byte-only gate accepts the 1/256 example, while the flag-aware
    replacement gate rejects it. Both gates start from legal parameters. -/
theorem flagCase_verdict :
    flagCase.accept = true ∧ accept flagCase = false := by
  constructor
  · rw [Params.accept_iff]
    refine ⟨flagCase_legal, ?_⟩
    intro x hx
    apply Decidable.byContradiction
    intro hn
    have bad := (Params.mismatch_iff flagCase_legal x).mp hn
    unfold Int8Value at hx
    simp only [evenTie, Params.product, flagCase] at bad
    omega
  · apply Bool.eq_false_iff.mpr
    intro h
    rw [accept, Bool.and_eq_true, List.isEmpty_iff, witnesses_empty] at h
    have h₁ := h.2 127#8
    have ⟨he, hu⟩ := flagCase_lane 127#8
    rw [he, hu] at h₁
    exact (by decide : (127#8, false) ≠ (127#8, (127#8).toInt == 127)) h₁

end Quantization.RvvPipeline
