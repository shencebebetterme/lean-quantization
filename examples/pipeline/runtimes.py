#!/usr/bin/env python3
"""Check the same trace with the Rust, Arrow, StableHLO, ONNX and TOSA runtimes."""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

from demo import HERE, QUANT, require


def data_path(case, root):
    import pyarrow as pa
    from safetensors.numpy import load_file
    from jax.interpreters.mlir import make_ir_context
    from jaxlib.mlir import ir
    from jaxlib.mlir.dialects import stablehlo
    sys.path.insert(0, str(root / "lean-stablehlo/tools"))
    import check_mlir

    path = case / "codes.safetensors"
    codes = load_file(path)["codes"]
    raw = path.read_bytes()
    payload = memoryview(raw)[8 + int.from_bytes(raw[:8], "little"):]
    request = json.loads((case / "slice.json").read_text())
    col = request["column"]
    buf = pa.py_buffer(payload)
    arr = pa.Array.from_buffers(pa.int8(), col["length"], [None, buf], offset=col["offset"])
    np.testing.assert_array_equal(arr.to_numpy(zero_copy_only=True), codes)
    for start, count in request["slices"]:
        arr = arr.slice(start, count)
        require(arr.buffers()[1].address == buf.address, "slice replaced the payload buffer")
    inputs = arr.to_numpy(zero_copy_only=True)
    before, after = [(HERE / name).read_text() for name in ("before.mlir", "after.mlir")]
    layout = json.loads((case / "layout.json").read_text())
    require(check_mlir.request(before, after) == layout, "MLIR attributes differ from the Lean case")
    outputs = []
    with make_ir_context(), ir.Location.unknown():
        arg = ir.DenseElementsAttr.get(inputs.reshape(layout["input"]))
        for code in (before, after):
            module = ir.Module.parse(code)
            require(module.operation.verify(), "invalid StableHLO")
            outputs.append(np.asarray(stablehlo.eval_module(module, [arg])[0]).copy())
    np.testing.assert_array_equal(outputs[0], outputs[1], strict=True)
    print("Rust reader + two PyArrow slices + two interpreted StableHLO paths agree", flush=True)
    return outputs[1].ravel()


def quantize(path):
    # A separate interpreter keeps the TOSA and JAX NumPy versions isolated.
    import onnxruntime as ort
    from tosa_tools import tosa_reference_model as ref
    sys.path.insert(0, str(QUANT / "scripts"))
    from make_example import make_model
    from inspect_onnx import inspect_model
    from tosa_graph import tosa_graph

    data = np.load(path, allow_pickle=False)
    codes = data["codes"]
    model = make_model()
    edge = inspect_model(model)["edges"][0]
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(model.SerializeToString(), opts, providers=["CPUExecutionProvider"])
    expected = sess.run(None, {"x": codes})[0]
    np.testing.assert_array_equal(expected, data["onnx"], strict=True)
    for repair, name in ((False, "tosa"), (True, "repaired_rvv")):
        binary = tosa_graph([256], edge["channels"], False, repair=repair)
        results, status = ref.run(binary, [codes])
        require(status == ref.GraphStatus.TOSA_VALID, f"TOSA status {status}")
        np.testing.assert_array_equal(results[0], data[name], strict=True)
        require(np.count_nonzero(results[0] != expected) == (0 if repair else 64), name)
    print("ONNX Runtime and Arm TOSA reference model match the Lean trace on all 256 inputs")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", type=Path)
    parser.add_argument("--workspace", type=Path, default=QUANT.parent)
    parser.add_argument("--quant-python", required=True, help="Python with the TOSA and ONNX wheels")
    args = parser.parse_args()
    values = data_path(args.case, args.workspace)
    with (args.case / "trace.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    columns = {key: np.asarray([int(row[key]) for row in rows], dtype=np.int8)
               for key in ("signed_input", "onnx", "tosa", "repaired_rvv")}
    np.testing.assert_array_equal(values, columns["signed_input"], strict=True)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "io.npz"
        np.savez(path, codes=values, **columns)
        subprocess.run([args.quant_python, __file__, "--quant-child", path], check=True)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--quant-child":
        quantize(sys.argv[2])
    else:
        main()
