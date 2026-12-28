"""Emit literal UCI features and a proof of all first-quantizer codes from file bytes."""
from operator import index
from pathlib import Path
from struct import unpack


def batch_source(path: Path, features, labels) -> str:
    """Keep data in the finite profile. Only validated integer literals reach Lean."""
    raw = path.read_bytes()
    prefix = 8 + int.from_bytes(raw[:8], "little")
    if len(raw) != prefix + 2600:
        raise ValueError("expected exactly 650 signed I32 parameters")
    words = unpack("<650i", raw[prefix:])
    if not all(-(2**22) <= value <= 0 for value in words[:10]):
        raise ValueError("unexpected class biases")
    if not all(0 <= value <= 8192 for value in words[10:]):
        raise ValueError("unexpected centroid coefficients")
    if len(features) != 1797 or len(labels) != len(features):
        raise ValueError("expected the complete UCI test set")

    lines = [
        "import BatchBounds", "import Observed", "import Cohort", "",
        "-- UCI Optdigits features, labels and fitted parameters. See ../NOTICE.txt.",
        "namespace DigitAudit.Batch", "open DigitAudit.Example", "",
        "set_option maxRecDepth 8192", "set_option maxHeartbeats 8000000", "",
        "def params : Parameters := #v[",
    ]
    lines.append(",\n".join(f"  (#v{list(words[k:k+64])}, {words[j]})"
                            for j, k in enumerate(range(10, 650, 64))) + "]")
    # A separate theorem per class bounds the memory needed by checker caches.
    lines += [""] + [f"theorem coeff{j} : MatchesAt params weights biases {j} := by decide +kernel"
                     for j in range(10)]
    lines += ["", "theorem coefficients_ok : Matches params weights biases := by",
              "  intro j", "  match j with"]
    lines += [f"  | ⟨{j},_⟩ => exact coeff{j}" for j in range(10)]
    lines += ["  | ⟨_+10,h⟩ => omega", "",
              "theorem bounded : Bounded params := by decide +kernel", ""]
    chunks = []
    for i in range(0, len(features), 16):
        name = f"part{i}"
        chunks.append(name)
        rows = []
        for row, label in zip(features[i:i+16], labels[i:i+16], strict=True):
            pixels = list(map(index, row))
            digit = index(label)
            if len(pixels) != 64 or any(not 0 <= x <= 16 for x in pixels) or not 0 <= digit < 10:
                raise ValueError("out-of-profile input or label")
            rows.append(f"  (#v{pixels}, {digit})")
        lines += [f"def {name} : List Row := [", ",\n".join(rows) + "]",
                  f"theorem {name}_valid : valid {name} = true := by decide +kernel",
                  f"theorem {name}_ok : {name}.map (run params) = Optdigits.block{i} :=",
                  "  by decide +kernel", ""]
    lines += ["def examples : List Row :=", "  " + " ++\n  ".join(chunks), "",
              "theorem valid_inputs : valid examples = true := by",
              "  simp only [examples, valid_append, Bool.true_and,",
              "    " + ",\n    ".join(name+"_valid" for name in chunks) + "]", "",
              "theorem verified : examples.map (run params) = Optdigits.cohort := by",
              "  simp only [examples, Optdigits.cohort, List.map_append,",
              "    " + ",\n    ".join(name+"_ok" for name in chunks) + "]",
              "", "end DigitAudit.Batch", ""]
    return "\n".join(lines)
