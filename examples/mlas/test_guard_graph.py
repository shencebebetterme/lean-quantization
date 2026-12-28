"""Exercise all guard branches on synthetic integer inputs, without model files."""

from pathlib import Path
import tempfile
import unittest

import numpy as np
import onnx
from onnx import TensorProto as T, helper, numpy_helper

from direct import COLS, WIDTH
from direct_run import NODE
from row_guard import emit, MODES
from replay import session


def synthetic(path, pair=(-7, -127)):
    weights = np.zeros((WIDTH, COLS), dtype=np.int8)
    weights[2246:2248, 62] = pair
    weights[10, 44] = -3
    inputs = [helper.make_tensor_value_info("a", T.UINT8, [1, "sequence_length", WIDTH]),
              helper.make_tensor_value_info("z", T.UINT8, [])]
    outputs = [helper.make_tensor_value_info("result", T.INT32, [1, "sequence_length", COLS])]
    op = helper.make_node("MatMulInteger", ["a", "b", "z", "wz"], ["y"], name=NODE)
    result = helper.make_node("Identity", ["y"], ["result"])
    graph = helper.make_graph([op, result], "test", inputs, outputs, [
        numpy_helper.from_array(weights, "b"), numpy_helper.from_array(np.array(0, np.int8), "wz")])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 14)], ir_version=10)
    onnx.save(model, path)


class TestGraph(unittest.TestCase):
    def test_operators(self):
        with tempfile.TemporaryDirectory(prefix="guard-test-") as work:
            root = Path(work)
            source = root/"source.onnx"
            synthetic(source)
            for mode in MODES:
                dest = root/f"{mode}.onnx"
                emit(source, dest, mode, taps=True)
                runtime = session(dest, threads=4)
                for z in (0, 128, 244, 245, 252, 253, 255):
                    with self.subTest(mode=mode, zero=z):
                        a = np.full((1, 6, WIDTH), z, np.uint8)
                        a[0, 1, 10] = (z+1) % 256
                        a[0, 2:, 2246:2248] = [[252, 251], [0, 0], [255, 255], [253, 252]]
                        # The synthetic graph returns its two input tensors.
                        # Keep the backing arrays alive through comparison.
                        feeds = {"a": a, "z": np.array(z, np.uint8)}
                        measured = runtime.run(None, feeds)
                        y, captured, point, raw, repeated = measured
                        np.testing.assert_array_equal(captured, a, strict=True)
                        np.testing.assert_array_equal(y, repeated, strict=True)
                        self.assertEqual(int(point), z)
                        x, v = a[0, :, 2246:2248].astype("<i4").T
                        delta = np.minimum(0, 32768-7*x-127*v)
                        expected = raw.copy()
                        if mode == "row":
                            expected[(a == z).all(axis=2)] = 0
                        elif mode == "pair":
                            expected[0, :, 62] += delta*((x == z) & (v == z))
                        else:
                            expected[0, :, 62] += delta
                        np.testing.assert_array_equal(y, expected, strict=True)

    def test_wrong_pair(self):
        with tempfile.TemporaryDirectory(prefix="guard-test-") as work:
            root = Path(work)
            source = root/"source.onnx"
            synthetic(source, (-6, -127))
            with self.assertRaisesRegex(ValueError, "different signed"):
                emit(source, root/"rejected.onnx", "exact")


if __name__ == "__main__":
    unittest.main()
