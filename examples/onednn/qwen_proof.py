"""Bind Qwen observations to captured bytes and replay both CPU instruction paths."""

from operator import index

from certificate import HERE, kernel_check, live, record

# Fixed input length, center, dot position, K tile origins and instruction
# encodings. Independent runs supply the observed register and memory values.
CASES = {
    "prefill": (896, 201, 684, 384, 512, [197, 21, 254, 238], [98, 98, 125, 72, 80, 223]),
    "down": (4864, 253, 2244, 1920, 2048, [197, 21, 254, 238], [98, 98, 125, 72, 80, 196]),
    "decode": (896, 149, 424, 384, 0, [197, 29, 254, 230], [98, 2, 125, 72, 80, 242]),
}
AVX = [196, 226, 101, 4, 241, 197, 197, 245, 246]

DEFINITIONS = """
namespace OneDNN.Qwen
set_option maxRecDepth 32768
set_option maxHeartbeats 12000000

def dot (n : Nat) (z : Int) (a w : Nat) : Observation :=
  let t := scan z n a w
  let off := z*t.column
  let q := t.primary + t.residual
  ⟨t.centered, ⟨t.clipped-off, t.clipped, t.primary, q, t.centered⟩,
                ⟨t.raw-off, t.raw, t.primary, q, t.centered⟩⟩

theorem repaired (n : Nat) (z : Int) (a w : Nat) :
    Restored (dot n z a w) ∧ (dot n z a w).avx2.split = splitDot z n a w ∧
      (dot n z a w).vnni.split = splitDot z n a w := by
  obtain ⟨h, e⟩ := centered_eq z n a w
  have s := (splitDot_eq z n a w).symm
  exact ⟨⟨h, e, e, rfl, rfl⟩, s, s⟩

def step (a w k i j : Nat) (avx vnni : List Nat) : Live × Live :=
  let x := a / 256^k
  let b := w / 256^k
  let xs := [u x, u (x/256), u (x/65536), u (x/16777216)]
  let bs := [s b, s (b/256), s (b/65536), s (b/16777216)]
  let p := (scan 0 1 x b).clipped
  let q := (scan 0 1 (x/65536) (b/65536)).clipped
  let before := (scan 0 ((k-i)/2) (a/256^i) (w/256^i)).clipped
  let full := (scan 0 ((k-j)/2) (a/256^j) (w/256^j)).raw
  (⟨avx, xs, bs, before, [p,q,p+q], before + (p+q)⟩,
   ⟨vnni, xs, bs, full, [], full + (scan 0 2 x b).raw⟩)

def explains (o : Observation) (t : Live × Live) : Bool :=
  o.avx2.direct - o.ort == (t.1.after-t.1.before) - (t.2.after-t.2.before)

structure Store where
  code : List Nat
  byteOffset : Nat
  prior : Int
  updates : List Int
  deriving DecidableEq

def compensated (a w k : Nat) : Int :=
  let t := scan 253 (k/2) a w
  t.clipped - 253*t.column

def stores (a w : Nat) : Store × Store :=
  let dst := 4 * (25*896 + 62)
  let values := [3072,4096].map fun k => (scan 0 (k/2) a w).raw
  (⟨[196,161,126,127,68,27,32], dst, compensated a w 1920, [compensated a w 2304]⟩,
   ⟨[98,65,124,72,17,70,59], dst, (scan 0 1024 a w).raw,
     values ++ [(scan 253 2432 a w).centered]⟩)
"""

STORES = """
def watch := stores a_down w_down
theorem writes : watch = recorded := by decide +kernel
theorem final_values :
    recorded.1.prior = o_down.ort ∧ recorded.1.updates = [o_down.avx2.direct] ∧
    o_down.ort = 6 ∧ o_down.avx2.direct = 1140 ∧
    o_down.avx2.primary = 6 ∧ recorded.2.updates.getLast! = 6 ∧
    observed_down.1.activations = [253,253,253,253] ∧
    observed_down.1.weights = [-2,4,-7,-127] := by decide +kernel
end OneDNN.Qwen
"""


def word(xs, length):
    if xs.nbytes != length:
        raise ValueError("wrong number of captured bytes")
    return hex(int.from_bytes(xs.tobytes(), "little"))


def store(trace):
    t = trace["store"]
    code = list(map(index, t["code"]))
    updates = list(map(index, t["changes"]))
    return f"⟨{code}, {index(t['destination_byte_offset'])}, {index(t['prior'])}, {updates}⟩"


def source(witnesses):
    if [item[0] for item in witnesses] != list(CASES):
        raise ValueError("need both prefill sites and the first decode observation")
    parts = [(HERE / "Replay.lean").read_text(), DEFINITIONS]
    roots = ["repaired", "writes", "final_values"]
    for key, case, (x, t), (y, v) in witnesses:
        n, z, k, i, j, add, vnni = CASES[key]
        row, col = t["row"], t["column"]
        a, b = word(case.a[row], n), word(case.b[:, col], n)
        o = f"⟨{index(case.expected[row,col])}, {record(x[:,col])}, {record(y[:,col])}⟩"
        parts.append(f"""
def a_{key} : Nat := {a}
def w_{key} : Nat := {b}
def o_{key} : Observation := {o}
def observed_{key} : Live × Live := ({live(t)}, {live(v)})
theorem result_{key} :
    a_{key} < 256^{n} ∧ w_{key} < 256^{n} ∧
    dot {n//2} {z} a_{key} w_{key} = o_{key} := by decide +kernel
theorem trace_{key} :
    step a_{key} w_{key} {k} {i} {j} {AVX + add} {vnni} = observed_{key} ∧
    explains o_{key} observed_{key} = true := by decide +kernel
""")
        roots.extend((f"result_{key}", f"trace_{key}"))
        if key == "down":
            parts.append(f"def recorded : Store × Store := ({store(t)}, {store(v)})")
    parts.append(STORES)
    return "\n".join(parts), [f"OneDNN.Qwen.{r}" for r in roots]


def prove(witnesses, artifacts):
    program, roots = source(witnesses)
    return kernel_check(program, roots, artifacts, "the three Qwen dots and the output watchpoint")
