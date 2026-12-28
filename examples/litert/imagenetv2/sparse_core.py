"""Read and validate the three 32-element constants in the sparse MLIR."""

from hashlib import sha256

import artifact
from corpus import check
from catalog import corrections


def sparse(params, rows):
    """Two exceptional accumulator values and one correction direction per channel."""
    keys = [[] for _ in params]
    shifts = [0] * len(params)
    for i, x, change in corrections(params, rows):
        check(len(keys[i]) < 2 and shifts[i] in (0, change), "needs a wider correction table")
        keys[i].append(x)
        shifts[i] = change
    # 2^30 is strictly above every legal accumulator in this layer.
    first, second = zip(*[(row + [1 << 30, 1 << 30])[:2] for row in keys], strict=True)
    return list(first), list(second), shifts


GUEST = "3b783f052a163a91c484d717c4c46828e4b342d986e16f2b731e83952cbf305f"
MLIR = "4a6939bce1b35e351223bc69b1b6a0532b8539dc2f0157325f4d9d4348bc9cfc"
TOSA = "bd55ab5e06fb6ccabeadc70f663e0d10f003305c0694f267b556a06e2bd0f305"


def canonical():
    raw = (artifact.ROOT / "sparse.mlir").read_bytes() + b"\n"
    check(sha256(raw).hexdigest() == MLIR, "different sparse compiler input")
    check(raw.splitlines()[2:16] == artifact.canonical("integer").splitlines()[2:16],
          "different convolution or Q31 candidate")
    return raw


def constants():
    src = canonical().decode("ascii")
    literals = tuple(artifact.constant(src, i, "1x1x1x32xi32")[0][0][0] for i in (14, 15, 16))
    params, rows, _ = artifact.inputs()
    check(literals == sparse(params, rows), "sparse constants disagree with the model")
    return literals


def generate(path):
    entries = ",\n  ".join(f"⟨{a}, {b}, {d}⟩" for a, b, d in zip(*constants(), strict=True))
    path.write_text(f"""import Sparse
import Catalog
import Sweep

namespace MobileNet.ImageNetV2.Specialized

open Quantization.Lite Compiled Catalog Disagreements

def table : List Sparse.Entry := [
  {entries}]

theorem size : table.length * 3 * 4 = 384 := by decide

theorem checked : (List.range 32).all (Sparse.check literals keys table) = true :=
  by decide +kernel

theorem deployed (src : Graph.Tensor) (p : Graph.Point) (hp : Lookup.layer.out.has p) :
    ∃ e r, table[p.channel]? = some e ∧ literals[p.channel]? = some r ∧
    Sparse.Correct e r (acc r src p) :=
  Sparse.pointwise parameters exhaustive checked src p hp

theorem activation (src : Graph.Tensor) :
    Sparse.tensor literals (some table) src = Sparse.tensor literals none src :=
  Sparse.activation parameters exhaustive checked src

theorem suffix {{α : Type}} (run : Graph.Tensor → α) (src : Graph.Tensor) :
    run (Sparse.tensor literals (some table) src) = run (Sparse.tensor literals none src) :=
  congrArg run (activation src)

end MobileNet.ImageNetV2.Specialized
""", encoding="utf-8")
