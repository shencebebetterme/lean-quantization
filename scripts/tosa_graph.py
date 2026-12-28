"""Serialize one isolated signed-byte TOSA 1.0.2 graph and check its MLIR."""

import subprocess

import numpy as np
from tosa_tools import tosa_serializer as serializer


def tosa_graph(shape, channels, per_channel, *, repair=False, argmax=False):
    """Build RESCALE or MaskPlan.lower, optionally followed by last-axis ARGMAX."""
    graph = serializer.TosaSerializer(targetMajor=1, targetMinor=0, targetPatch=2, targetDraft=False)
    if graph.getGraphTosaVersion().to_string() != "1.0.2":
        raise RuntimeError("wrong target TOSA version")
    i8, i32 = serializer.DType.INT8, serializer.DType.INT32
    x = graph.addPlaceholder(shape, i8, name="x")
    count = len(channels)
    if (per_channel and (not shape or shape[-1] != count)) or (not per_channel and count != 1):
        raise ValueError("inconsistent last dimension and channel count")
    iz, oz = channels[0]["input_zero_point"], channels[0]["output_zero_point"]
    if any((c["input_zero_point"], c["output_zero_point"]) != (iz, oz) for c in channels):
        raise ValueError("TOSA requires shared zero points")
    multiplier = graph.addConst([count], i32,
                                np.array([c["multiplier"] for c in channels], np.int32), name="m")
    shift = graph.addConst([count], i8, np.array([c["shift"] for c in channels], np.int8), name="s")
    input_zp = graph.addConst([1], i8, np.array([iz], np.int8), name="iz")
    output_zp = (graph.addConst([1], i32, np.array([0], np.int32), name="zero") if repair else
                 graph.addConst([1], i8, np.array([oz], np.int8), name="oz"))

    def op(kind, attr_name, args, dtype=i32, attributes=()):
        dest = graph.addIntermediate(shape, dtype)
        attr = serializer.TosaSerializerAttribute()
        getattr(attr, attr_name)(*attributes)
        graph.addOperator(kind, [t.name for t in args], [dest.name], attr)
        return dest

    def const(name, values):
        dims = [1] * len(shape)
        if isinstance(values, list):
            dims[-1] = count
        tensor = np.array(values, dtype=np.int32).reshape(dims)
        return graph.addConst(dims, i32, tensor, name=name)

    operations = serializer.Op
    result = op(operations.RESCALE, "RescaleAttribute", [x, multiplier, shift, input_zp, output_zp],
                i32 if repair else i8, (True, serializer.RoundingMode.SINGLE_ROUND, per_channel, False, False))
    if repair:
        # At most nine low bits of x are needed, so the internal 64-bit
        # RESCALE product never needs to be exposed as its own TOSA tensor.
        masks = [c["repair"]["mask"] for c in channels]
        residues = [c["repair"]["residue"] for c in channels]
        mask = const("masks", masks if per_channel else masks[0])
        residue = const("residues", residues if per_channel else residues[0])
        wide = op(operations.CAST, "CastAttribute", [x])
        field = op(operations.BITWISE_AND, "BitwiseAndAttribute", [wide, mask])
        tie = op(operations.EQUAL, "EqualAttribute", [field, residue], serializer.DType.BOOL)
        bias = op(operations.SELECT, "SelectAttribute", [tie, const("adjust", oz - 1), const("oz", oz)])
        biased = op(operations.ADD, "AddAttribute", [result, bias])
        nan_mode = (serializer.NanPropagationMode.PROPAGATE,)
        # CLAMP has no signed int32 mode in TOSA 1.0.2 PRO-INT.
        upper = op(operations.MINIMUM, "MinimumAttribute", [biased, const("hi", 127)],
                   attributes=nan_mode)
        lower = op(operations.MAXIMUM, "MaximumAttribute", [upper, const("lo", -128)],
                   attributes=nan_mode)
        result = op(operations.CAST, "CastAttribute", [lower], i8)
    if argmax:
        if not shape or shape[-1] == 0:
            raise ValueError("ARGMAX requires a nonempty last axis")
        winner = graph.addIntermediate(shape[:-1], i32)
        attr = serializer.TosaSerializerAttribute()
        attr.ArgMaxAttribute(len(shape) - 1, serializer.NanPropagationMode.PROPAGATE)
        graph.addOperator(operations.ARGMAX, [result.name], [winner.name], attr)
        result = winner
    graph.addOutputTensor(result)
    return graph.serialize()


def checked_mlir(flatbuffer, output):
    """Check the serialized graph using Arm's translator and MLIR validator."""
    text = output.with_suffix(".raw.mlir")
    subprocess.run(["tosa-translate", "--deserialize", flatbuffer, "-o", text], check=True)
    subprocess.run(["tosa-opt", "--tosa-attach-target=specification_version=1.0 profiles=pro_int level=none",
                    "--tosa-validate=strict-op-spec-alignment validate-function-signature",
                    text, "-o", output], check=True)
    text.unlink()
