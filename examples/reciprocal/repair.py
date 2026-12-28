#!/usr/bin/env python3
"""Restore BF16 half peaks in a Qwen INT8 export, using only integer operations."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import onnx

from graphs import require, digest, write
from weights import BF, EXPORT, TOTAL, matrices, pinned

# Bit f selects 63 instead of 64 for a peak significand 128+f.
# Little endian order. The table is independent of the model.
TABLE = bytes.fromhex("00803f0000800f000080030000000000")


def code(peak):
    """Positive magnitude to use at exactly half of the BF16 peak."""
    require(9 <= peak >> 7 <= 254, "unsupported peak exponent")
    f = peak & 127
    return 64 - ((TABLE[f >> 3] >> (f & 7)) & 1)


def apply(bf, candidate):
    """bf has shape [output, input]. The ONNX matrix is transposed."""
    require(bf.dtype == np.dtype("<u2") and candidate.dtype == np.int8 and
            bf.T.shape == candidate.shape, "projection layout")
    magnitude = bf & 0x7fff
    peak = int(magnitude.max())
    value = code(peak)
    row, col = np.nonzero(magnitude == peak-128)
    repaired = candidate.copy()
    repaired[col, row] = np.where(bf[row, col] >> 15, -value, value)
    return repaired, len(row), int((repaired != candidate).sum()), value, peak

def restore(source, candidate, output):
    pinned(source, BF)
    require(candidate.stat().st_size == EXPORT["bytes"], "unexpected model length")
    model = onnx.load(candidate, load_external_data=False)
    require(all(not t.external_data for t in model.graph.initializer), "external data unsupported")
    init = {t.name: t for t in model.graph.initializer}
    codes = Counter()
    seen = set()
    scanned = edits = touched = 0
    # Only the signed half-peak code is replaced. Preserve every other model byte.
    for name, weight, bf, _, _, stored in matrices(model, source):
        require(name not in seen, "duplicate projection")
        seen.add(name)
        repaired, count, changed, value, _ = apply(bf, stored)
        codes[value] += count
        scanned += stored.size
        edits += changed
        if changed:
            touched += 1
            init[weight].raw_data = repaired.tobytes()
    require(len(seen) == 168 and scanned == TOTAL, "incomplete graph")
    blob = model.SerializeToString()
    require(digest(blob) == EXPORT["sha256"], "result differs from pinned export")
    if output:
        with output.open("xb") as f:
            f.write(blob)
    return dict(weights=scanned, half_peaks=sum(codes.values()), magnitudes=dict(codes),
                edits=edits, projections_changed=touched, restored_sha256=digest(blob))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("candidate", type=Path)
    p.add_argument("--source", required=True, type=Path)
    p.add_argument("--output", type=Path, help="write the restored ONNX file to a fresh path")
    p.add_argument("--report", type=Path)
    args = p.parse_args()
    result = restore(args.source, args.candidate, args.output)
    print(result)
    if args.report:
        write(args.report, result)
