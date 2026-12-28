#!/usr/bin/env python3
"""Compare actual ONNX and TOSA decisions on all ordered pairs of signed bytes."""
import argparse
import csv
import io
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import onnx
from onnx import TensorProto, helper
import onnxruntime as ort
from tosa_tools import tosa_reference_model as ref

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from inspect_onnx import inspect_model
from make_example import make_model
from tosa_graph import checked_mlir, tosa_graph


def source():
    model = make_model()
    for port in (model.graph.input[0], model.graph.output[0]):
        port.CopyFrom(helper.make_tensor_value_info(port.name, TensorProto.INT8, [256, 256, 2]))
    edge = inspect_model(model)["edges"][0]
    model.graph.node.append(helper.make_node(
        "ArgMax", ["y"], ["winner"], axis=2, keepdims=0, select_last_index=0))
    model.graph.output[0].CopyFrom(helper.make_tensor_value_info(
        "winner", TensorProto.INT64, [256, 256]))
    onnx.checker.check_model(model, full_check=True)
    return model, edge


def run(folder):
    """Store both target graphs, the source model and all changed decisions."""
    model, edge = source()
    path = folder / "source.onnx"
    path.write_bytes(model.SerializeToString())
    codes = np.arange(-128, 128, dtype=np.int8)
    pairs = np.stack(np.meshgrid(codes, codes, indexing="ij"), axis=2)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
    expected = sess.run(None, {"x": pairs})[0]
    # Independent check including ties, for exactly representable half-integers.
    np.testing.assert_array_equal(expected, np.rint(pairs / 2).argmax(axis=2), strict=True)
    winners = [expected]
    for repair, name in [(False, "direct"), (True, "corrected")]:
        graph = tosa_graph(list(pairs.shape), edge["channels"], False, repair=repair, argmax=True)
        path = folder / f"{name}.tosa"
        path.write_bytes(graph)
        checked_mlir(path, path.with_suffix(".mlir"))
        result, status = ref.run(graph, [pairs])
        if status != ref.GraphStatus.TOSA_VALID or len(result) != 1:
            raise ValueError(f"invalid {name} graph, status {status}")
        if result[0].dtype != np.int32 or result[0].shape != expected.shape:
            raise ValueError("unexpected TOSA index type or output shape")
        # ONNX emits i64 and TOSA emits i32. Both only represent 0 and 1 here.
        winners.append(result[0].astype(np.int64))
    np.testing.assert_array_equal(winners[0], winners[2], strict=True)
    actual = [(int(a) - 128, int(b) - 128, *(int(w[a, b]) for w in winners))
              for a, b in np.argwhere(winners[0] != winners[1])]
    proc = subprocess.run(["lake", "env", "lean", "--run", HERE / "Rows.lean"], cwd=ROOT,
                          check=True, text=True, stdout=subprocess.PIPE)
    witness = [tuple(map(int, row)) for row in csv.reader(io.StringIO(proc.stdout))]
    if len(witness) != 191 or witness != actual or (1, 2, 1, 0, 1) not in witness:
        raise ValueError("runtime decisions differ from the complete Lean witness list")
    with (folder / "changed.csv").open("w", newline="") as fp:
        writer = csv.writer(fp)
        writer.writerow(["a", "b", "onnx", "direct", "corrected"])
        writer.writerows(actual)
    print("ArgMax [1, 2]  ONNX 1  direct 0  corrected 1")
    print(f"All {expected.size:,} ordered pairs  {len(witness)} direct changes  0 corrected changes")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="write artifacts in a new directory")
    args = parser.parse_args()
    if args.output:
        args.output.mkdir(parents=True)
        run(args.output)
    else:
        with tempfile.TemporaryDirectory() as tmp:
            run(Path(tmp))


if __name__ == "__main__":
    main()
