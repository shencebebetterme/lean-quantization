import Quantization.Choice

/-!
# Two ARC rows discriminate the eight tested ORT configurations

Qwen2.5 on ORT 1.24.4 CPU. Bool true means **disabled**, in order
SimplifiedLayerNormFusion, MatMulScaleFusion and DivMulFusion.
The left side of each record is ORT_DISABLE_ALL, the right ORT_ENABLE_ALL
with the indicated passes disabled. The fields recode/raw in the shared
type mean left/right. Neither input model has modified weights here.
The examples were selected after inspecting all 3,548 rows. See PASSES.md.
-/

namespace PassWitness

open Quantization Choice

def radius : Nat := 2^147  -- 1/4 in score units

/-- ARC-Challenge 616, TIMSS_2003_4_pg82. -/
def loss : Bool → Bool → Bool → Nat
  | false, false, false => 0xff7fffff419c700c41a92571419ef261419918faff7fffff419981fe41a39ad741a2ca6541a8d6f702000003
  | true, false, false => 0xff7fffff4196192a41a06f05419892ed419bdfa8ff7fffff419981fe41a39ad741a2ca6541a8d6f702000003
  | false, true, false => 0xff7fffff41918cba4196a8a2418fdc14418ba2d4ff7fffff419981fe41a39ad741a2ca6541a8d6f702000003
  | true, true, false => 0xff7fffff4192db42419c51a84194e1ec4191761bff7fffff419981fe41a39ad741a2ca6541a8d6f702000003
  | false, false, true => 0xff7fffff419f08e341ad13aa419bb3b141a233c6ff7fffff419981fe41a39ad741a2ca6541a8d6f702000003
  | true, false, true => 0xff7fffff419f08e341ad13aa419bb3b141a233c6ff7fffff419981fe41a39ad741a2ca6541a8d6f702000003
  | false, true, true => 0xff7fffff419981fe41a39ad741a2ca6541a8d6f7ff7fffff419981fe41a39ad741a2ca6541a8d6f700000003
  | true, true, true => 0xff7fffff419981fe41a39ad741a2ca6541a8d6f7ff7fffff419981fe41a39ad741a2ca6541a8d6f700000003

/-- ARC-Easy 2301, Mercury_7176103. -/
def gain : Bool → Bool → Bool → Nat
  | false, false, false => 0xff7fffff4163fb7e417ef74241845c5641a75fd0ff7fffff4189025841888c3a4194b751416a4f6900010003
  | true, false, false => 0xff7fffff4189481c4188b2dc4182b00e41b66655ff7fffff4189025841888c3a4194b751416a4f6900010003
  | false, true, false => 0xff7fffff417b2c12417baa1a4186902d419b4c2eff7fffff4189025841888c3a4194b751416a4f6900010003
  | true, true, false => 0xff7fffff415fd327415bb13e417d11784195c829ff7fffff4189025841888c3a4194b751416a4f6900010003
  | false, false, true => 0xff7fffff418c1487418fbaf04189577341b8ed67ff7fffff4189025841888c3a4194b751416a4f6900010003
  | true, false, true => 0xff7fffff418c1487418fbaf04189577341b8ed67ff7fffff4189025841888c3a4194b751416a4f6900010003
  | false, true, true => 0xff7fffff4189025841888c3a4194b751416a4f69ff7fffff4189025841888c3a4194b751416a4f6901010003
  | true, true, true => 0xff7fffff4189025841888c3a4194b751416a4f69ff7fffff4189025841888c3a4194b751416a4f6901010003

theorem checked (n s d : Bool) :
    Valid radius (loss n s d) ∧ Valid radius (gain n s d) := by
  rw [← check_iff, ← check_iff]
  cases n <;> cases s <;> cases d <;> decide +kernel

/-- Preserving the two decisions is equivalent to disabling *both* scale
and reciprocal fusion. The other six policies exchange which question
is correct. Independently perturbing each answer score by at most 1/4
in either direction leaves the result unchanged. -/
theorem robust (n s d : Bool) (a b : Score.Row)
    (ha : Allowed radius (loss n s d) a)
    (hb : Allowed radius (gain n s d) b) :
    (a.label, b.label) = (0, 0) ∧ (a.recode, b.recode) = (0, 1) ∧
    (a.raw, b.raw) = (if s && d then (0, 1) else (2, 0)) ∧
    (a.recode = a.raw ∧ b.recode = b.raw ↔ s = true ∧ d = true) := by
  have h := checked n s d
  rw [h.1.eq_recorded ha, h.2.eq_recorded hb]
  cases n <;> cases s <;> cases d <;> decide +kernel

def count (n s d : Bool) := n.toNat + s.toNat + d.toNat

/-- The unique least-cardinality disabling set. -/
theorem minimum (n s d : Bool) :
    ((recompute (loss n s d)).recode = (recompute (loss n s d)).raw ∧
     (recompute (gain n s d)).recode = (recompute (gain n s d)).raw ∧
     count n s d ≤ 2) ↔ n = false ∧ s = true ∧ d = true := by
  have h := checked n s d
  rw [h.1.recompute_eq, h.2.recompute_eq]
  cases n <;> cases s <;> cases d <;> decide +kernel

end PassWitness
