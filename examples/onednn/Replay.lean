import Quantization.Pair.Scalar

/-!
Replay a captured MiniLM query row. A row or column is a little-endian
natural number whose low 384 bytes are read in increasing K order.
The signed interpretation applies only to weights. Machine-code bytes below
identify two observed instruction sequences. We model their arithmetic here.
-/

namespace OneDNN
open Quantization.Pair

def u (v : Nat) : Int := ↑(v % 256)
def s (v : Nat) : Int := if u v < 128 then u v else u v - 256

theorem u_ok (v : Nat) : U8 (u v) := by unfold U8 u; omega
theorem s_ok (v : Nat) : S8 (s v) := by unfold S8 s u; split <;> omega

structure Totals where
  column : Int
  raw : Int
  centered : Int
  clipped : Int
  primary : Int
  residual : Int

/-- Read two source bytes and two weights at a time. The primary dot has
its own zero-point compensation. So does the one-term residual. -/
def scan (z : Int) : Nat → Nat → Nat → Totals
  | 0, _, _ => ⟨0, 0, 0, 0, 0, 0⟩
  | n+1, a, w =>
    let x := u a
    let y := u (a / 256)
    let b := s w
    let c := s (w / 256)
    let r := scan z n (a / 65536) (w / 65536)
    let d := excess b c
    ⟨b + c + r.column,
     x*b + y*c + r.raw,
     (x-z)*b + (y-z)*c + r.centered,
     madd x y b c + r.clipped,
     madd x y b (c-d) - z*(b+c-d) + r.primary,
     (y-z)*d + r.residual⟩

theorem centered_eq (z : Int) (n a w : Nat) :
    let t := scan z n a w
    t.raw - z*t.column = t.centered ∧ t.primary + t.residual = t.centered := by
  induction n generalizing a w with
  | zero => simp [scan]
  | succ n ih =>
    have h := ih (a/65536) (w/65536)
    have r := sparse_madd (u_ok a) (u_ok (a/256)) (s_ok w) (s_ok (w/256))
    simp only [scan, Int.mul_add, Int.mul_sub, Int.sub_mul]
    omega

/-- The two oneDNN calls split *both* the source and its zero point.
The high call consumes 0 or 1, and its output is scaled by 128. -/
def splitPair (z x y b c : Int) :=
  madd (x%128) (y%128) b c - (z%128)*(b+c) +
    128 * (madd (x/128) (y/128) b c - (z/128)*(b+c))

theorem distribute128 (x b : Int) :
    x%128*b + 128*(x/128*b) = x*b := by
  rw [← Int.mul_assoc, ← Int.add_mul, Int.emod_add_mul_ediv]

theorem splitPair_eq {x y b c : Int} (z : Int) (hx : U8 x) (hy : U8 y)
    (hb : S8 b) (hc : S8 c) : splitPair z x y b c = (x-z)*b + (y-z)*c := by
  unfold splitPair
  unfold U8 at hx hy
  rw [half_madd (by unfold Half; omega) (by unfold Half; omega) hb hc,
      half_madd (by unfold Half; omega) (by unfold Half; omega) hb hc]
  simp only [Int.sub_mul, Int.mul_add, Int.mul_sub]
  have h₁ := distribute128 x b
  have h₂ := distribute128 y c
  have h₃ := distribute128 z b
  have h₄ := distribute128 z c
  omega

def splitDot (z : Int) : Nat → Nat → Nat → Int
  | 0, _, _ => 0
  | n+1, a, w =>
    splitPair z (u a) (u (a/256)) (s w) (s (w/256)) + splitDot z n (a/65536) (w/65536)

theorem splitDot_eq (z : Int) (n a w : Nat) :
    splitDot z n a w = (scan z n a w).centered := by
  induction n generalizing a w with
  | zero => rfl
  | succ n ih =>
    rw [splitDot, splitPair_eq z (u_ok _) (u_ok _) (s_ok _) (s_ok _), ih, scan]

structure Values where
  direct : Int
  uncentered : Int
  primary : Int
  corrected : Int
  split : Int
  deriving DecidableEq, Inhabited

structure Observation where
  ort : Int
  avx2 : Values
  vnni : Values
  deriving DecidableEq, Inhabited

/-- Compare every returned value, including the two independent split-input
outputs, to the indicated integer expression. -/
def replay (z : Int) (a w : Nat) : Observation :=
  let t := scan z 192 a w
  let off := z*t.column
  let q := t.primary + t.residual
  ⟨t.centered, ⟨t.clipped - off, t.clipped, t.primary, q, t.centered⟩,
              ⟨t.raw - off, t.raw, t.primary, q, t.centered⟩⟩

def Restored (o : Observation) : Prop :=
  o.vnni.direct = o.ort ∧ o.avx2.corrected = o.ort ∧ o.vnni.corrected = o.ort ∧
    o.avx2.split = o.ort ∧ o.vnni.split = o.ort

theorem restored (z : Int) (a w : Nat) : Restored (replay z a w) := by
  obtain ⟨h, e⟩ := centered_eq z 192 a w
  exact ⟨h, e, e, rfl, rfl⟩

structure Live where
  code : List Nat
  activations : List Int
  weights : List Int
  before : Int
  intermediates : List Int
  after : Int
  deriving DecidableEq

/-- The sampled lane is a four-byte dot at K = 96, after 48 previous pairs.
For AVX2 we observe two signed words, then their widened sum. -/
def live (a w : Nat) : Live × Live :=
  let pre := scan 0 48 a w
  let x := a / 256^96
  let b := w / 256^96
  let xs := [u x, u (x/256), u (x/65536), u (x/16777216)]
  let bs := [s b, s (b/256), s (b/65536), s (b/16777216)]
  let p := madd (u x) (u (x/256)) (s b) (s (b/256))
  let q := madd (u (x/65536)) (u (x/16777216)) (s (b/65536)) (s (b/16777216))
  (⟨[0xc4,0xe2,0x65,0x04,0xf0, 0xc5,0xc5,0xf5,0xf6, 0xc5,0x3d,0xfe,0xc6],
    xs, bs, pre.clipped, [p, q, p+q], pre.clipped + (p+q)⟩,
   ⟨[0x62,0x72,0x7d,0x48,0x50,0xf6], xs, bs, pre.raw, [], pre.raw + (scan 0 2 x b).raw⟩)

end OneDNN
