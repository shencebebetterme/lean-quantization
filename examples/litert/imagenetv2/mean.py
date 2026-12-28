"""Exercise every attainable int8 global-average sum using LiteRT, Arm TOSA and IREE CPU."""

import argparse
import copy
from hashlib import sha256
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import flatbuffers
import numpy as np
from tosa_tools import tosa_serializer as ser

from cpu import Aligned, average, compile_program, cpu
from capture import model_files
from experiment import equal
from lowering import I8, I32, Lowering, run_graph
from network import check, interpreter


SHAPE = (1, 7, 7, 1280)
HEIGHT = SHAPE[1] * SHAPE[2]
WIDTH = SHAPE[-1]
TOTAL = 255 * HEIGHT + 1
DIGEST = "ac799f22ba5847017d92242f996a1cb1b0577d249e78b425b256621befad3311"


def isolate(model):
    """Retain the original operator, tensors and quantization metadata for op 63."""
    tail = copy.copy(model)
    graph = copy.copy(model.subgraphs[0])
    op = graph.operators[63]
    graph.inputs = op.inputs[:1]
    graph.outputs = op.outputs
    graph.operators = [op]
    tail.subgraphs = [graph]
    tail.signatureDefs = []
    builder = flatbuffers.Builder(0)
    builder.Finish(tail.Pack(builder), file_identifier=b"TFL3")
    return bytes(builder.Output())


class Pool(Aligned):
    """Start the same lowering at the 7×7 feature map instead of the RGB input."""

    def __init__(self, optimized):
        self.mode = "portable"
        self.optimized = optimized
        self.graph = ser.TosaSerializer(targetMajor=1, targetMinor=0, targetPatch=2, targetDraft=False)
        self.values = {171: self.graph.addPlaceholder(list(SHAPE), I8, name="input")}
        self.shapes = {171: SHAPE}
        self.zero = self.const([0], I32)

    def requantize(self, layer, x, scales, oz=None):
        if self.optimized:
            return super().requantize(layer, x, scales, oz)
        return Lowering.requantize(self, layer, x, scales, oz)


def batches():
    """Distribute k among 49 bytes before subtracting 128 from each one."""
    for start in range(0, TOTAL, WIDTH):
        k = np.minimum(np.arange(WIDTH) + start, TOTAL - 1)
        q, r = np.divmod(k, HEIGHT)
        grid = (q + (np.arange(HEIGHT)[:, None] < r) - 128).astype(np.int8)
        equal(grid.astype(np.int64).sum(0), k - 128 * HEIGHT, "input sum construction")
        yield k, grid.reshape(SHAPE), min(WIDTH, TOTAL - start)


def expected(k, optimized):
    # Both closed forms are proved in CPU.lean.
    a, b = (1729680256, 44556238848) if optimized else (1729680244, 36507222016)
    offset = np.minimum(255, (k * a + b) // 68719476736)
    return (offset - 128).reshape(1, 1, 1, WIDTH).astype(np.int8)


def check_all(cache, offline, directory):
    model, _, layers, _ = model_files(cache, offline)
    data = isolate(model)
    rows = []
    profiles = (
        ("reference", interpreter(data), layers[62]),
        ("builtin", cpu(data), average(layers, model.subgraphs[0].tensors)),
    )
    for name, runtime, layer in profiles:
        optimized = name == "builtin"
        program = Pool(optimized).serialize([layer], taps=True)
        graph, runners = compile_program(directory / name, program)
        outputs = []
        for k, grid, count in batches():
            runtime.set_tensor(171, grid)
            runtime.invoke()
            measured = runtime.get_tensor(172)
            equal(measured, expected(k, optimized), f"{name}: closed form vs LiteRT")
            observed, = run_graph(graph, runners, grid, 1)
            equal(measured, observed, f"{name}: compiled vs LiteRT")
            outputs.append(measured.reshape(-1)[:count])
        rows.append(np.concatenate(outputs))
    result = np.stack(rows, axis=1)
    delta = result[:, 1].astype(np.int16) - result[:, 0].astype(np.int16)
    check(result.shape == (TOTAL, 2) and set(delta) == {0, 1}
          and np.count_nonzero(delta) == 1188, "mean coverage or discrepancy changed")
    check(sha256(result.tobytes()).hexdigest() == DIGEST, "mean digest drift")
    print(f"{TOTAL:,} distinct sums, {np.count_nonzero(delta):,} changed by +1")
    print(f"Interleaved reference and builtin int8 SHA-256 {DIGEST}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    parser.add_argument("--cache", type=Path, default=cache / "lean-quantization" / "coral")
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    with TemporaryDirectory() as tmp:
        check_all(args.cache, args.offline, Path(tmp))


if __name__ == "__main__":
    main()
