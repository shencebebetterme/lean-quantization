"""Standard ONNX edits at the layer-3 Qwen2.5 integer down projection."""

import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto as T, helper, numpy_helper

from audit import check
from direct import WIDTH, COLS, digest
from direct_run import NODE
from verify import sha256

# Only "row" is unconditional. The other two controls intentionally model
# adjacent-pair clipping and must never be applied to a widening or VNNI path.
MODES = ("row", "pair", "exact")


def emit(src, dst, mode, *, taps=False, control=False):
    model = onnx.load(src)
    g = model.graph
    check([(op.domain, op.version) for op in model.opset_import if not op.domain] == [("", 14)],
          "expected ONNX operators at version 14")
    i, = [i for i, n in enumerate(g.node) if n.name == NODE]
    target = g.node[i]
    expected = ("org.leanfactory.pair", "PairRaw") if control else ("", "MatMulInteger")
    check((target.domain, target.op_type) == expected and mode in MODES, "wrong projection")
    a, b, z, wz = target.input
    y, = target.output
    table = {v.name: v for v in g.initializer}
    w = numpy_helper.to_array(table[b])
    check(w.shape == (WIDTH, COLS) and w.dtype == np.int8 and
          w[2246:2248, 62].tolist() == [-7, -127] and not numpy_helper.to_array(table[wz]).any(),
          "different signed down projection")
    names = set(table) | {key for n in g.node for key in (*n.input, *n.output)}
    check(not any(name.startswith("guard.") for name in names), "guard names already used")
    constants, edits = [], []

    def constant(name, value, dtype="<i4"):
        key = "guard."+name
        constants.append(numpy_helper.from_array(np.array(value, dtype=dtype), name=key))
        return key

    def op(kind, name, *args, final=False, **attrs):
        key = "guard."+name
        out = y if final else key
        edits.append(helper.make_node(kind, list(args), [out], name=key, **attrs))
        return out

    def centered(source):
        eq = op("Equal", "centered", source, z)
        code = op("Cast", "bits", eq, to=T.INT32)
        return op("ReduceMin", "all", code, axes=[-1], keepdims=1)

    zero = constant("zero", 0)
    raw = "guard.raw"
    target.output[0] = raw
    if mode == "row":
        mask = op("Cast", "mask", centered(a), to=T.BOOL)
        op("Where", "fixed", mask, zero, raw, final=True)
    else:
        pair = op("Gather", "pair", a, constant("indices", [2246, 2247], "<i8"), axis=-1)
        if mode == "pair":
            point = op("Cast", "point", z, to=T.INT32)
            magnitude = op("Mul", "magnitude", point, constant("factor", 134))
        else:
            lane = op("Cast", "lane", pair, to=T.INT32)
            terms = op("Mul", "terms", lane, constant("weights", [7, 127]))
            magnitude = op("ReduceSum", "magnitude", terms, constant("axis", [-1], "<i8"), keepdims=1)
        diff = op("Sub", "difference", constant("limit", 32768), magnitude)
        shift = op("Min", "shift", zero, diff)
        if mode == "pair":
            shift = op("Mul", "eligible", shift, centered(pair))
        mask = np.zeros(COLS, dtype="<i4")
        mask[62] = 1
        change = op("Mul", "change", shift, constant("column", mask))
        op("Add", "fixed", raw, change, final=True)
    g.initializer.extend(constants)
    for j, n in enumerate(edits):
        g.node.insert(i+j+1, n)
    if taps:
        for key, kind, shape in [(a, T.UINT8, [1, "sequence_length", WIDTH]), (z, T.UINT8, []),
                                 (raw, T.INT32, [1, "sequence_length", COLS]),
                                 (y, T.INT32, [1, "sequence_length", COLS])]:
            g.output.append(helper.make_tensor_value_info(key, kind, shape))
    onnx.save(model, dst)
    del model, g, target, table, w
    onnx.checker.check_model(str(dst))
    restored = onnx.load(dst)
    g = restored.graph
    if taps:
        del g.output[-4:]
    check(list(g.node[i+1:i+1+len(edits)]) == edits and list(g.initializer[-len(constants):]) == constants,
          "modified ONNX operands")
    del g.initializer[-len(constants):]
    del g.node[i+1:i+1+len(edits)]
    g.node[i].output[0] = y
    check(digest(restored.SerializeToString()) == sha256(src), "different source after deleting guard")
    return sha256(dst)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    if args.destination.exists():
        parser.error("choose a new destination")
    print(emit(args.source, args.destination, "row"))


if __name__ == "__main__":
    main()
