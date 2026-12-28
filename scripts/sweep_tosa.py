"""Replay the signed-byte sweep in a separate process.

Arm's native serializer writes version notices directly to stdout for each
call. Keeping the process separate preserves the parent CLI's JSON stream.
"""

import argparse
import math
from pathlib import Path

import numpy as np
from tosa_tools import tosa_reference_model as ref

from tosa_graph import checked_mlir


def probes(shape):
    """Cycle through every signed input, then reverse all positions."""
    n = math.prod(shape)
    ramp = np.resize(np.arange(-128, 128, dtype=np.int8), n * ((255 + n) // n))
    return np.concatenate((ramp, ramp[::-1])).reshape(-1, *shape)


def observe(frames, run):
    outputs = []
    for frame in frames:
        x = np.asarray(frame)
        y, = run(x)
        if y.shape != x.shape or y.dtype != np.int8:
            raise ValueError(f"unexpected output {y.shape} {y.dtype}, expected {x.shape} int8")
        outputs.append(y.reshape(-1))
    return np.concatenate(outputs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("graph", type=Path)
    parser.add_argument("output", type=Path, help="new directory for MLIR and signed int8 results")
    parser.add_argument("dimensions", type=int, nargs="*", help="input shape, omit for scalar")
    args = parser.parse_args()
    if any(d <= 0 for d in args.dimensions):
        parser.error("all dimensions must be positive")
    args.output.mkdir()
    checked_mlir(args.graph, args.output / "target.mlir")
    binary = args.graph.read_bytes()

    def run(x):
        values, status = ref.run(binary, [x])
        if status != ref.GraphStatus.TOSA_VALID:
            raise ValueError(f"TOSA reference model returned {status}")
        return values

    values = observe(probes(args.dimensions), run)
    np.save(args.output / "observed.npy", values, allow_pickle=False)


if __name__ == "__main__":
    main()
