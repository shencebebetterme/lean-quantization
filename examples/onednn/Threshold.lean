import Quantization.Linear.Kernel
import Quantization.Pair.Head
import Quantization.Rounding

/-!
# An attention score at a dynamic quantization threshold

All decoded numbers use units of 2⁻¹⁴⁹. The replay rounds an exact integer
ratio to the nearest 24-significand-bit grid with ties to even and a minimum
step of one such unit. It models finite values without overflow. For the six
unmasked positions we evaluate two rational polynomials explicitly. Neither a
real exponential nor a claim about ORT's implementation enters the theorem.
-/

namespace OneDNN.Threshold
open Quantization Quantization.Head Quantization.Linear

def unit : Int := 2^149

/-- Round a value given in 2⁻¹⁴⁹ units. The denominator must be positive. -/
def rounded (n d : Int) : Int :=
  let step : Int := 2 ^ ((n.natAbs / d.natAbs).log2 - 23)
  nearestEven n (d*step) * step

/-- The error is at most half a grid step. Midpoints select an even grid index. -/
theorem rounded_bound (n : Int) {d : Int} (hd : 0 < d) :
    let step : Int := 2 ^ ((n.natAbs / d.natAbs).log2 - 23)
    let err := 2 * (rounded n d * d - n)
    let den := d * step
    (-den ≤ err ∧ err ≤ den ∧ (err = -den ∨ err = den → nearestEven n den % 2 = 0)) := by
  have hs : 0 < (2 : Int) ^ ((n.natAbs / d.natAbs).log2 - 23) := Int.pow_pos (by decide)
  dsimp only [rounded]
  rw [Int.mul_assoc, Int.mul_comm _ d]
  exact nearestEven_spec n (Int.mul_pos hd hs)

def mul (x y : Int) := rounded (x*y) unit

def inner (xs ys : List Int) :=
  (xs.zip ys).foldl (fun a p => rounded (p.1*p.2 + a*unit) unit) 0

def beta := decode32 0x3eb504f3
def alpha := decode32 0x3dffffff

theorem scale_product : mul beta beta = alpha := by decide +kernel

/-- Two placements of the scale on the same 64-element operands. -/
def scores (q k : List Int) : Int × Int :=
  (mul alpha (inner q k), inner (q.map (mul beta)) (k.map (mul beta)))

/-- Horner form of the degree-n exponential polynomial in x/unit. -/
def series (x : Int) (i : Nat) : Nat → Int × Int
  | 0 => (1, 1)
  | n+1 =>
    let (a,b) := series x (i+1) n
    let d := b*(i+1 : Int)*unit
    (d+x*a, d)

def weights (n : Nat) (xs : List Int) : List Int :=
  let m := xs.foldl max 0
  xs.map fun x =>
    let (a,b) := series (x-m) 0 n
    rounded (a*unit) b

/-- Adjacent binary32 additions for the six nonzero weights. -/
def sum6 : List Int → Int
  | [a,b,c,d,e,f] =>
    let add := fun x y => rounded (x+y) 1
    add (add (add a b) (add c d)) (add e f)
  | _ => 0

def softmax (n : Nat) (xs : List Int) : List Int :=
  let ws := weights n xs
  let inv := rounded (unit*unit) (sum6 ws)
  ws.map (mul inv)

def baseline := [0x43bf4c64, 0x43bfe0df, 0x43c09744, 0x43bf91a1, 0x43c1876f, 0x43c1a2c8]
def separate := [0x43bf4c63, 0x43bfe0e0, 0x43c09743, 0x43bf91a2, 0x43c18770, 0x43c1a2c8]
def isolated := baseline.set 1 separate[1]!
def values := [0xbcea175f, 0xbb89f167, 0xbcae325a, 0xbcbc4c12, 0x3bc665f0, 0x3cbc88c9]

theorem one_step :
    separate[1]! = baseline[1]! + 1 ∧
    decode32 separate[1]! - decode32 baseline[1]! = 2^134 := by decide +kernel

def observed :=
  [[0x3b99d87c, 0x3c75612b, 0x3d7f0d6d, 0x3c041f43, 0x3ed02ab6, 0x3f00e01c],
   [0x3b99d877, 0x3c75630e, 0x3d7f0d65, 0x3c041f3f, 0x3ed02ab0, 0x3f00e018],
   [0x3b99d6d8, 0x3c756263, 0x3d7f0ab4, 0x3c041feb, 0x3ed02bbe, 0x3f00dfbe]]

def contexts := [0x3c4a3199, 0x3c4a3191, 0x3c4a317e]
def scale := decode32 0x3af8da8f
def code (x : Int) := clip 0 255 (nearestEven x scale + 94)

set_option maxRecDepth 8192
set_option maxHeartbeats 8000000

theorem probabilities :
    let xs := [baseline, isolated, separate].map (List.map decode32)
    xs.map (softmax 29) = observed.map (List.map decode32) ∧
    xs.map (softmax 30) = observed.map (List.map decode32) := by decide +kernel

theorem context :
    observed.map (fun ps => inner (ps.map decode32) (values.map decode32)) =
      contexts.map decode32 := by decide +kernel

theorem crossing :
    0 < scale ∧ 2 * decode32 contexts[0]! - 13*scale = 77 * 2^116 ∧
    13*scale - 2 * decode32 contexts[1]! = 51 * 2^116 ∧
    (contexts.map decode32).map code = [101, 100, 100] ∧
    (contexts.map decode32).map (fun x =>
      clip 0 255 (nearestEven (rounded (x*unit) scale) unit + 94)) = [101, 100, 100] :=
  by decide +kernel

theorem chain (n : Nat) (h : n = 29 ∨ n = 30) :
    let xs := [baseline, isolated, separate].map (List.map decode32)
    ((xs.map (softmax n)).map (fun ps => inner ps (values.map decode32))).map code =
      [101, 100, 100] := by
  have hprob : ([baseline, isolated, separate].map (List.map decode32)).map (softmax n) =
      observed.map (List.map decode32) := by
    rcases h with rfl | rfl
    · exact probabilities.1
    · exact probabilities.2
  dsimp only
  rw [hprob, List.map_map]
  change (observed.map (fun ps => inner (ps.map decode32) (values.map decode32))).map code = _
  rw [context]
  exact crossing.2.2.2.1

/-- All choices for the five distinct score pairs. The causal diagonal agrees. -/
def choose (mask : Nat) : List Nat :=
  ((baseline.zip separate).zipIdx).map fun ((a,b), i) => if mask.testBit i then b else a

def grid := (List.range 32).map fun mask => (choose mask).map decode32

def recorded := [
  0x3c4a3199, 0x3c4a319f, 0x3c4a3191, 0x3c4a3197,
  0x3c4a31de, 0x3c4a31e4, 0x3c4a31d6, 0x3c4a31db,
  0x3c4a3190, 0x3c4a3196, 0x3c4a3188, 0x3c4a318e,
  0x3c4a31d5, 0x3c4a31db, 0x3c4a31cc, 0x3c4a31d2,
  0x3c4a3145, 0x3c4a314b, 0x3c4a313d, 0x3c4a3144,
  0x3c4a318b, 0x3c4a3191, 0x3c4a3182, 0x3c4a3187,
  0x3c4a313c, 0x3c4a3142, 0x3c4a3134, 0x3c4a313a,
  0x3c4a3181, 0x3c4a3188, 0x3c4a3178, 0x3c4a317e]

theorem combinations :
    grid.map (fun xs => inner (softmax 30 xs) (values.map decode32)) = recorded.map decode32 ∧
    (recorded.map decode32).countP (fun x => code x == 100) = 20 ∧
    (recorded.map decode32).countP (fun x => code x == 101) = 12 := by decide +kernel

/-- The integer output change is independent of all the other lanes and
    of the activation zero point. -/
theorem projection (p : Linear.Params) (left right : List Lane) (x w : Int) :
    reference p (left ++ (x,w) :: right) - reference p (left ++ (x-1,w) :: right)
      = w - p.bz := by
  simp only [reference, dot, List.map_append, List.sum_append, List.map_cons, List.sum_cons]
  rw [show x - 1 - p.az = x - p.az - 1 by omega, Int.sub_mul (x - p.az) 1, Int.one_mul]
  omega

end OneDNN.Threshold
