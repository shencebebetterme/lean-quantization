"""Render and check the per-channel MobileNet certificate with only the Python standard library."""

import csv
import gzip
import hashlib
from io import StringIO
from pathlib import Path


HERE = Path(__file__).resolve().parent
DIGEST = "9514c4ae1c2e6c64ca4b9fe3338b4baeb9c2f8d574c6ed56f01a53e85aaaa4db"
HEADER = ("tensor", "channel", "input_bits", "weight_bits", "output_bits", "bias", "m", "r")


def measure(model, layers):
    """Raw scale bits and signed biases, plus the multipliers used by the translator."""
    from network import Conv

    tensors = model.subgraphs[0].tensors

    def bits(i):
        return int(tensors[i].quantization.scale.view("uint32")[0])

    out = StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(HEADER)
    for layer in layers:
        op = layer.op
        if not isinstance(op, Conv):
            continue
        source, dest = bits(layer.inputs[0]), bits(layer.output)
        params = zip(op.weight_scales.view("uint32"), op.bias, op.scales, strict=True)
        for i, (weight, bias, scale) in enumerate(params):
            writer.writerow((layer.output, i, source, int(weight), dest, int(bias),
                             scale.m, scale.s - 31))
    return out.getvalue().encode("ascii")


def recorded():
    with gzip.open(HERE / "channels.csv.gz", "rb") as stream:
        raw = stream.read(2_000_000)
    if hashlib.sha256(raw).hexdigest() != DIGEST:
        raise ValueError("per-channel CSV digest mismatch")
    return raw


def tables(raw):
    """Channel 0 occupies the least significant 100 bits of each natural number."""
    reader = csv.reader(StringIO(raw.decode("ascii")), strict=True)
    if tuple(next(reader)) != HEADER:
        raise ValueError("bad channel table header")
    groups = {}
    for row in reader:
        tensor, channel, x, w, y, b, m, r = map(int, row)
        if not (110 <= tensor <= 173 and all(0 <= n < 1 << 32 for n in (x, w, y))
                and -(1 << 31) <= b < 1 << 31 and 0 <= m < 1 << 31 and 0 <= r <= 31):
            raise ValueError("entry cannot be encoded")
        expected_x, expected_y, words = groups.setdefault(tensor, (x, y, []))
        if (x, y, channel) != (expected_x, expected_y, len(words)):
            raise ValueError("inconsistent channel or shared activation scale")
        words.append(w | ((b + (1 << 31)) << 32) | (m << 64) | (r << 95))
    if len(groups) != 53 or sum(len(words) for _, _, words in groups.values()) != 18057:
        raise ValueError("incomplete convolution metadata")
    return groups


def render(raw):
    """Keep one kernel proof per operator and combine them without native evaluation."""
    source = (HERE / "Calibration.lean").read_text(encoding="utf-8")
    lines = [source, "namespace MobileNet.Calibration",
             "open Quantization Quantization.Lite Quantization.Lite.Graph", "",
             "set_option maxRecDepth 16384", "set_option maxHeartbeats 8000000", "",
             "def actual : Catalog"]
    for slot, (x, y, words) in tables(raw).items():
        payload = "".join(f"{n:025x}" for n in reversed(words))
        lines.append(f"  | {slot} => ⟨{x}, {y}, 0x{payload}⟩")
    lines += ["  | _ => ⟨0, 0, 0⟩", ""]
    for i in range(64):
        lines.append(f"private theorem op{i} : accepts actual program[{i}] = true := by decide +kernel")
    lines += ["", "theorem all_checked : program.all (accepts actual) = true := by"]
    for i in range(64):
        lines += ["  refine step ?_ ?_", f"  · exact op{i}"]
    lines.append("""  rfl

theorem all_scales {f : Filter} (hf : Stage.conv f ∈ program) {i : Nat}
    (hi : i < f.conv.channels) :
    let t := actual f.dst
    normal t.inputBits ∧ normal t.outputBits ∧ Good f t (entry t.data i) :=
  checked_channel all_checked hf hi

theorem prepared {f : Filter} (hf : Stage.conv f ∈ program) {i : Nat}
    (hi : i < f.conv.channels) :
    let t := actual f.dst
    let n := entry t.data i
    ∀ err : Int, -denominator t ≤ 32768 * err ∧ 32768 * err ≤ denominator t →
      nearestUp (numerator t n + err) (denominator t) = (decodeScale n).m := by
  intro t n err he
  exact ((all_scales hf hi).2.2.2.2.2.2.exact he).2.2

theorem binary64_prepared {f : Filter} (hf : Stage.conv f ∈ program) {i : Nat}
    (hi : i < f.conv.channels) :
    let t := actual f.dst
    let n := entry t.data i
    nearestUp (nearestEven (numerator t n * 4194304) (denominator t)) 4194304 =
      (decodeScale n).m :=
  (all_scales hf hi).2.2.2.2.2.2.binary64_grid.2.2

theorem calibrated_graph (w : Weights) {a b : Memory} (h : a 109 = b 109)
    (t : Target) (schedule : Option Schedule) :
    Agrees (program.map Stage.out)
      (run (parameters actual w) (.tosa t schedule) program a)
      (run (parameters actual w) .source program b) :=
  all_layers (covers all_checked w) h t schedule

end MobileNet.Calibration
""")
    return "\n".join(lines)
