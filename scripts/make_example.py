"""Build small, inspectable ONNX opset 23 graphs with no external data."""

import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def make_model(input_scale=1.0, output_scale=2.0, iz=0, oz=0, *, axis=-1):
    """Build a direct signed int8 DQ -> Q edge. Vector scales use the last axis."""
    a = np.asarray(input_scale, dtype=np.float32)
    b = np.asarray(output_scale, dtype=np.float32)
    if a.ndim > 1 or b.ndim > 1:
        raise ValueError("example scales must be scalar or vector")
    shape = [256] + list(np.broadcast_shapes(a.shape, b.shape))
    x = helper.make_tensor_value_info("x", TensorProto.INT8, shape)
    y = helper.make_tensor_value_info("y", TensorProto.INT8, shape)
    constants = [
        numpy_helper.from_array(a, "input_scale"),
        numpy_helper.from_array(np.broadcast_to(np.asarray(iz, dtype=np.int8), a.shape), "iz"),
        numpy_helper.from_array(b, "output_scale"),
        numpy_helper.from_array(np.broadcast_to(np.asarray(oz, dtype=np.int8), b.shape), "oz"),
    ]
    dq = helper.make_node("DequantizeLinear", ["x", "input_scale", "iz"], ["f"],
                          name="dequantize", **({"axis": axis} if a.ndim else {}))
    q = helper.make_node("QuantizeLinear", ["f", "output_scale", "oz"], ["y"],
                         name="quantize", **({"axis": axis} if b.ndim else {}))
    graph = helper.make_graph([dq, q], "signed_requantization", [x], [y], constants)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 23)], ir_version=11)
    onnx.checker.check_model(model, full_check=True)
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--kind", choices=["half", "identity", "channels", "third", "retune"], default="half")
    args = parser.parse_args()
    case = {
        "half": (1.0, 2.0),
        "identity": (1.0, 1.0),
        "channels": ([1.0, 2.0, 3.0, 0.5, 1.5, 0.0078125], [2.0] * 6, 13, -4),
        "third": (1.0, 3.0),
        "retune": (3.0, 256.0),
    }[args.kind]
    model = make_model(*case)
    with args.output.open("xb") as out:
        out.write(model.SerializeToString())
    print(f"Wrote {args.kind} example to {args.output}")


if __name__ == "__main__":
    main()
