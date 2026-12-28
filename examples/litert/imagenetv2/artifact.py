"""Read the two literal first-layer compiler inputs and cross-check an optional live export."""

import argparse
from decimal import Decimal
from hashlib import sha256
import json
from pathlib import Path
import re
import struct

from corpus import SPLITS, check
from protocol import HERE
from thresholds import thresholds


ROOT = HERE / "evidence" / "stem"
# Hash the complete tosa-opt output including its final blank line.
MLIR = {
    "mixed": "39ad519d2e36604be5b4656a9882737137ff45a46a4f9ad5c3b1255d802a2f2d",
    "integer": "a4918b639a27dcb642bd39b2b7124473b28401608bb0dbb90ef03d03867d57f9",
}
TABLE = "275c254ac4122735ef7a5d8d7449c7975f321d170461affbb656bb85b13cd36e"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def canonical(name):
    raw = (ROOT / f"{name}.mlir").read_bytes() + b"\n"
    check(sha256(raw).hexdigest() == MLIR[name], f"{name}: compiler input changed")
    return raw


def constant(src, index, shape):
    """Specific to the two pinned Arm tool outputs. Unsupported syntax fails closed."""
    tensor = f"tensor<{shape}>"
    line = re.compile(rf"^    %{index} = tosa.const  values\(dense<(.+)> : {tensor}\)"
                      rf" : \(\) -> {tensor}$", re.M)
    matches = line.findall(src)
    check(len(matches) == 1, f"%{index}: expected one dense {tensor} constant")
    value = json.loads(matches[0], parse_float=Decimal)
    if isinstance(value, str) and value.startswith("0x"):
        return bytes.fromhex(value[2:])
    return value


def extract(mixed, integer, channels):
    """Read both graphs separately, including the signs and decimal scale spellings."""
    weights = constant(mixed, 1, "32x3x3x3xi8")
    biases = constant(mixed, 2, "32xi32")
    check(weights == constant(integer, 1, "32x3x3x3xi8") and len(weights) == 864 and
          biases == constant(integer, 2, "32xi32") and len(biases) == 32,
          "different convolution constants")
    scales = constant(mixed, 6, "1x1x1x32xf32")[0][0][0]
    mult = constant(integer, 6, "32xi32")
    shifts = constant(integer, 7, "32xi8")
    offsets = constant(integer, 14, "1x1x1x32xi32")[0][0][0]
    table = constant(integer, 16, "1x8224x1xi32")
    check(len(table) == 32896 and sha256(table).hexdigest() == TABLE, "different lookup data")
    rows = list(struct.iter_unpack("<257i", table))
    filters = struct.iter_unpack("<27b", weights)
    literals = []
    for i, entry in enumerate(zip(channels, filters, biases, scales, mult, shifts, offsets,
                                  rows, strict=True)):
        channel, w, z, scale, m, s, off, values = entry
        bits, num, den, expected_m, expected_s, lo, hi = channel
        check(off == 257 * i and m == expected_m and s == expected_s, f"Q31 or offset drift at {i}")
        check(struct.pack("<f", scale) == struct.pack("<I", bits), f"binary32 drift at {i}")
        check(list(values) == thresholds(num, den, m, s), f"wrong threshold at {i}")
        check(lo == z + sum(min(-127 * v, 128 * v) for v in w) and
              hi == z + sum(max(-127 * v, 128 * v) for v in w), f"accumulator bounds drift at {i}")
        literals.append((list(w), z, *scale.as_integer_ratio(), m, s, off))
    payloads = {
        "common": (weights, struct.pack("<32i", *biases)),
        "mixed": (struct.pack("<32f", *scales),),
        "integer": (struct.pack("<32i", *mult), bytes(shifts), struct.pack("<32i", *offsets), table),
    }
    return literals, list(map(list, rows)), payloads


def inputs():
    return extract(canonical("mixed").decode("ascii"), canonical("integer").decode("ascii"),
                   read(ROOT / "channels.json"))


def verify(name, directory, program):
    if name not in MLIR:
        return
    for split in SPLITS:
        target = read(ROOT / f"{split}.json")["tosa_sha256"][name]
        check(sha256(program).hexdigest() == target, f"{name}: changed TOSA graph")
    check(program == (directory / "model.tosa").read_bytes(), f"{name}: changed compiler source")
    check(canonical(name) == (directory / "model.mlir").read_bytes(), f"{name}: changed MLIR")
    _, _, payloads = inputs()
    for payload in payloads["common"] + payloads[name]:
        check(program.count(payload) == 1, f"{name}: serialized constant missing or repeated")


def generate(path):
    """Recheck all printed integer fields and rational decimal values in the kernel."""
    literals, rows, _ = inputs()
    params = ",\n  ".join("⟨" + ", ".join(map(str, values)) + "⟩" for values in literals)
    groups = "\n\n".join(f"def row{i} : List Int := {row}" for i, row in enumerate(rows))
    values = ", ".join(f"row{i}" for i in range(len(rows)))
    path.write_text(f"""import Lookup

namespace MobileNet.ImageNetV2.Compiled

open Quantization.Lite MobileNet.ImageNetV2.Lookup
set_option maxRecDepth 16384
set_option maxHeartbeats 8000000

def literals : List Literal := [
  {params}]

{groups}

def data : List (List Int) := [{values}]

theorem parameters : (List.range 32).all (check literals) = true := by decide +kernel

theorem table : data = Threshold.channels.map row := by decide +kernel

theorem deployed (src : Graph.Tensor) (p : Graph.Point) (hp : layer.out.has p) :
    ∃ r, literals[p.channel]? = some r ∧ Agreement data r (window r src p) :=
  pointwise table parameters src p hp

end MobileNet.ImageNetV2.Compiled
""", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, help="compare both MLIR and TOSA files from this run")
    parser.add_argument("--lean", type=Path, help="write the specialized proof to Compiled.lean")
    args = parser.parse_args()
    if args.lean and (args.lean.exists() or args.lean.name != "Compiled.lean"):
        parser.error("--lean needs a fresh Compiled.lean file")
    inputs()
    if args.run:
        for name in MLIR:
            root = args.run / name
            verify(name, root, (root / "model.tosa").read_bytes())
    if args.lean:
        generate(args.lean)
    print("Verified 2 MLIR modules, 32 filters, 32 scale pairs and 8,224 int32 thresholds.")


if __name__ == "__main__":
    main()
