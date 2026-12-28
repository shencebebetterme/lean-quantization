#!/usr/bin/env python3
"""Check raw board dumps against the published LiteRT bytes. NPY files use optional NumPy."""

import argparse
import base64
import hashlib
import json
import math
from pathlib import Path


REPORT = Path(__file__).with_name("results.json")
RGB = (1, 224, 224, 3)
LOGITS = (1, 1, 1, 1001)
SCORES = (1, 1001)


def digest(values):
    return hashlib.sha256(values).hexdigest()


def tensor(path, shape, dtype=None):
    """Raw bytes use the declared order. Check NPY metadata when present."""
    count = math.prod(shape)
    if path.suffix == ".npy":
        try:
            import numpy as np
        except ImportError as error:
            raise ValueError("NPY files need NumPy. Raw dumps use only the standard library.") from error
        if path.stat().st_size > count + 4096:
            raise ValueError(f"{path}: oversized NPY file")
        values = np.load(path, allow_pickle=False, mmap_mode="r")
        if not isinstance(values, np.ndarray) or values.shape != shape:
            raise ValueError(f"{path}: expected an array of shape {shape}")
        if values.dtype.name not in ("int8", "uint8") or (dtype and values.dtype.name != dtype):
            raise ValueError(f"{path}: unexpected dtype {values.dtype}")
        return values.tobytes(order="C"), values.dtype.name
    with path.open("rb") as stream:
        data = stream.read(count + 1)
    if len(data) != count:
        raise ValueError(f"{path}: expected {count} raw bytes in shape {shape}")
    return data, dtype


def identify(report, path):
    raw, dtype = tensor(path, RGB)
    key = digest(raw)
    for name, case in report["cases"].items():
        if key == case["rgb_sha256"] and dtype in (None, "uint8"):
            return name, 0
        if key == case["input_sha256"] and dtype in (None, "int8"):
            return name, 109
    raise ValueError("input differs from the two published images or has the wrong signedness")


def compare(reference, name, data):
    expected = base64.b64decode(reference[name + "_b64"], validate=True)
    if len(expected) != 1001 or digest(expected) != reference[name + "_sha256"]:
        raise ValueError(f"inconsistent {name} oracle")

    def decode(blob):
        if name == "scores":
            return list(blob)
        return [x if x < 128 else x - 256 for x in blob]

    before, after = decode(expected), decode(data)
    changed = [i for i, (a, b) in enumerate(zip(before, after, strict=True)) if a != b]
    result = {
        "reference_first_max": before.index(max(before)),
        "observed_first_max": after.index(max(after)),
        "changed": len(changed),
        "max_abs_delta": max((abs(after[i] - before[i]) for i in changed), default=0),
    }
    if changed:
        i = changed[0]
        result["first_difference"] = {"index": i, "expected": before[i], "observed": after[i]}
    return result


def body(report, reference, folder):
    hashes = reference["layer_sha256"]
    layout = report["body"]["layout"]
    if len(layout) != len(hashes) or len(layout) != 64 or hashes[-1] != reference["logits_sha256"]:
        raise ValueError("inconsistent reference layer manifest")
    changed = []
    aggregate = hashlib.sha256()
    for i, ((op, h, w, c), expected) in enumerate(zip(layout, hashes, strict=True), 1):
        slot = 109 + i
        files = [folder / f"{slot}.{ext}" for ext in ("bin", "npy")]
        paths = [p for p in files if p.is_file()]
        if len(paths) != 1:
            raise ValueError(f"expected exactly one of {files[0]}, {files[1]}")
        data, _ = tensor(paths[0], (1, h, w, c), "int8")
        aggregate.update(data)
        if digest(data) != expected:
            changed.append({"operator": i, "kind": op, "tensor": slot, "nhwc": [1, h, w, c]})
    result = {"checked_layers": 64, "changed_layers": len(changed)}
    if changed:
        result["first_difference"] = changed[0]
    return data, aggregate.hexdigest(), result


def audit(report, input_file, *, logits=None, scores=None, trace=None):
    if not (logits or scores or trace) or (trace and logits):
        raise ValueError("supply --logits or --trace, optionally with --scores, or only --scores")
    name, slot = identify(report, input_file)
    case = report["cases"][name]
    reference = case["source"]
    result = {"case": name, "input_tensor": slot}
    fingerprints = {}
    if trace:
        data, fingerprints["activations_sha256"], result["body"] = body(report, reference, trace)
    elif logits:
        data, _ = tensor(logits, LOGITS, "int8")
    if trace or logits:
        result["logits"] = compare(reference, "logits", data)
        fingerprints["logits_sha256"] = digest(data)
    if scores:
        data, _ = tensor(scores, SCORES, "uint8")
        result["scores"] = compare(reference, "scores", data)
        fingerprints["scores_sha256"] = digest(data)

    def matches(mode):
        return all(case[mode][field] == value for field, value in fingerprints.items())

    if trace:
        same = fingerprints["activations_sha256"] == reference["activations_sha256"]
        if same != (result["body"]["changed_layers"] == 0):
            raise ValueError("inconsistent reference layer or aggregate digest")
    result["matches_reference"] = matches("source")
    if not result["matches_reference"]:
        result["matching_controls"] = [m for m in ("probe", "first", "single") if matches(m)]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="actual RGB or signed input bytes")
    parser.add_argument("--logits", type=Path, help="signed output of operator 64")
    parser.add_argument("--scores", type=Path, help="final 1,001 unsigned output codes")
    parser.add_argument("--trace", type=Path, help="directory of all 64 signed body outputs by tensor ID")
    args = parser.parse_args()
    try:
        report = json.loads(REPORT.read_text(encoding="utf-8"))
        result = audit(report, args.input, logits=args.logits, scores=args.scores, trace=args.trace)
    except (OSError, ValueError, KeyError, EOFError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2))
    return 0 if result["matches_reference"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
