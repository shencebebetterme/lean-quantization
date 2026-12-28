"""Emit and execute instrumented or single-output TOSA 1.0.2 classifier graphs."""

from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from tosa_tools import tosa_reference_model as arm
from tosa_tools import tosa_serializer as ser

from network import Add, Conv, Mean, Scale, INPUT, LOGITS, RGB, check
from probe import PROBE


MODES = ("probe", "first", "single", "double", "portable")
I8, I32 = ser.DType.INT8, ser.DType.INT32


class Lowering:
    def __init__(self, mode):
        check(mode in MODES, "unknown rounding policy")
        self.mode = mode
        self.graph = ser.TosaSerializer(targetMajor=1, targetMinor=0, targetPatch=2, targetDraft=False)
        check(self.graph.getGraphTosaVersion().to_string() == "1.0.2", "unexpected TOSA version")
        self.values = {INPUT: self.graph.addPlaceholder(list(RGB), I8, name="input")}
        self.shapes = {INPUT: RGB}
        self.zero = self.const([0], I32)

    def const(self, values, dtype):
        data = np.asarray(values, dtype=np.int8 if dtype == I8 else np.int32)
        return self.graph.addConst(list(data.shape), dtype, data)

    def op(self, attr, opcode, inputs, shape, dtype=I32, options=()):
        result = self.graph.addIntermediate(list(shape), dtype)
        attrs = ser.TosaSerializerAttribute()
        getattr(attrs, attr + "Attribute")(*options)
        self.graph.addOperator(opcode, [v.name for v in inputs], [result.name], attrs)
        return result

    def rescale(self, x, shape, scales, iz=None, oz=None, double=False):
        """A missing zero point denotes an int32 lane. An explicit zero denotes int8."""
        m = self.const([q.m for q in scales], I32)
        s = self.const([q.s for q in scales], I8)
        inputs = [x, m, s, self.zero if iz is None else self.const([iz], I8),
                  self.zero if oz is None else self.const([oz], I8)]
        rounding = ser.RoundingMode.DOUBLE_ROUND if double else ser.RoundingMode.SINGLE_ROUND
        return self.op("Rescale", ser.Op.RESCALE, inputs, shape, I32 if oz is None else I8,
                       (True, rounding, len(scales) > 1, False, False))

    def requantize(self, layer, x, scales, oz=None):
        """Quantization.Lite.Scale.lower on either profile, plus controlled substitutions."""
        shape = layer.shape
        check(all(0 <= q.m < 1 << 31 and 31 <= q.s <= 62 for q in scales), "invalid Q31 scale")
        check(len(scales) in (1, shape[-1]), "wrong number of per-axis scales")
        if (self.mode == "single" or (self.mode == "first" and layer.index == 1)
                or all(q.s == 31 for q in scales)):
            return self.rescale(x, shape, scales, oz=oz)
        if self.mode == "probe" and layer.index == 1:
            # Counterfactual intervention at one observed lane. Leave all
            # other activations, weights and downstream operations intact.
            mask = np.zeros(shape, dtype=np.bool_)
            mask[PROBE] = True
            flag = self.graph.addConst(list(shape), ser.DType.BOOL, mask)
            single = self.rescale(x, shape, scales, oz=oz)
            double = self.rescale(x, shape, scales, oz=oz, double=True)
            return self.op("Select", ser.Op.SELECT, [flag, single, double], shape, I8)
        if self.mode != "portable":
            return self.rescale(x, shape, scales, oz=oz, double=True)
        check(all(q.s > 31 for q in scales), "mixed zero and nonzero right shifts")
        high = self.rescale(x, shape, [Scale(q.m, 31) for q in scales])
        if oz != -128:  # Equality at the lower clamp makes the sign test redundant.
            shift = self.const([[[[31]]]], I32)
            sign = self.op("ArithmeticRightShift", ser.Op.ARITHMETIC_RIGHT_SHIFT,
                           [high, shift], shape, options=(False,))
            high = self.op("Add", ser.Op.ADD, [high, sign], shape)
        tail = [Scale(1 << 30, q.s - 1) for q in scales]
        return self.rescale(high, shape, tail, oz=oz)

    def conv(self, layer, op):
        src = layer.inputs[0]
        if op.depthwise:
            kind = "DepthwiseConv2d", ser.Op.DEPTHWISE_CONV2D
            kernel = op.weights.shape[:2]
        else:
            kind = "Conv2d", ser.Op.CONV2D
            kernel = op.weights.shape[1:3]
        pad = []
        for size, out, width in zip(self.shapes[src][1:3], layer.shape[1:3], kernel, strict=True):
            total = max(0, (out - 1) * op.stride + width - size)
            pad.extend((total // 2, total - total // 2))
        args = [self.values[src], self.const(op.weights, I8), self.const(op.bias, I32),
                self.const([layer.iz], I8), self.const([0], I8)]
        acc = self.op(*kind, args, layer.shape,
                      options=(pad, [op.stride] * 2, [1, 1], False, I32))
        return self.requantize(layer, acc, op.scales, layer.oz)

    def add(self, layer, op):
        def branch(index, zero_point, scale):
            shifted = self.rescale(self.values[index], layer.shape, [Scale(1 << 30, 10)],
                                   iz=zero_point)
            return self.requantize(layer, shifted, [scale])

        left = branch(layer.inputs[0], layer.iz, op.left)
        right = branch(layer.inputs[1], op.right_zp, op.right)
        acc = self.op("Add", ser.Op.ADD, [left, right], layer.shape)
        return self.requantize(layer, acc, [op.out], layer.oz)

    def mean(self, layer, op):
        src = layer.inputs[0]
        shape = list(self.shapes[src])
        acc = self.rescale(self.values[src], shape, [Scale(1 << 30, 30)], iz=layer.iz)
        for axis in (1, 2):
            shape[axis] = 1
            acc = self.op("ReduceSum", ser.Op.REDUCE_SUM, [acc], shape, options=(axis,))
        check(tuple(shape) == layer.shape, "unexpected reduced shape")
        return self.requantize(layer, acc, [op.out], layer.oz)

    def serialize(self, layers, taps):
        for layer in layers:
            kind = {Conv: self.conv, Add: self.add, Mean: self.mean}[type(layer.op)]
            y = kind(layer, layer.op)
            self.values[layer.output] = y
            self.shapes[layer.output] = layer.shape
            if taps or layer.output == LOGITS:
                self.graph.addOutputTensor(y)
        return self.graph.serialize()


def host(_module, args):
    subprocess.run(["iree-run-module", *args], check=True)


def compile_graph(directory: Path, layers, mode, taps, guest=None):
    """Pass the same serialized graph through Arm's validator and IREE."""
    directory.mkdir()
    graph = Lowering(mode).serialize(layers, taps)
    binary, raw = directory / "model.tosa", directory / "raw.mlir"
    mlir, module = directory / "model.mlir", directory / "model.vmfb"
    binary.write_bytes(graph)
    subprocess.run(["tosa-translate", "--deserialize", binary, "-o", raw], check=True)
    target = "specification_version=1.0 profiles=pro_int level=none"
    if mode in ("double", "first", "probe"):
        target += " extensions=doubleround"
    subprocess.run(["tosa-opt", f"--tosa-attach-target={target}",
                    "--tosa-validate=strict-op-spec-alignment validate-function-signature",
                    raw, "-o", mlir], check=True)
    raw.unlink()
    compiler = ["iree-compile", "--mlir-disable-threading", "--iree-input-type=tosa",
                "--iree-hal-target-backends=llvm-cpu"]
    subprocess.run([*compiler, "--iree-llvmcpu-target-cpu=generic", mlir, "-o", module], check=True)
    runners = [(module, host)]
    if guest is not None:
        from arm64 import CPU, TRIPLE
        guest_module = directory / "aarch64.vmfb"
        subprocess.run([*compiler, f"--iree-llvmcpu-target-triple={TRIPLE}",
                        f"--iree-llvmcpu-target-cpu={CPU}", mlir, "-o", guest_module], check=True)
        runners.append((guest_module, guest.invoke))
    return graph, runners


def run_graph(graph, runners, x, count):
    """Require byte equality to Arm TOSA, then pass the last runtime's outputs on to LiteRT."""
    reference, status = arm.run(graph, [x])
    check(status == arm.GraphStatus.TOSA_VALID and len(reference) == count,
          f"Arm rejected graph: {status}, {len(reference)} outputs")
    check(runners, "no compiled runtime")
    for module, launch in runners:
        with TemporaryDirectory() as tmp:
            feed = Path(tmp) / "input.npy"
            np.save(feed, x, allow_pickle=False)
            files = [Path(tmp) / f"output_{i}.npy" for i in range(count)]
            launch(module, ["--device=local-sync", f"--module={module}", "--function=main",
                            f"--input=@{feed}", *[f"--output=@{p}" for p in files]])
            values = [np.load(p, allow_pickle=False) for p in files]
        for j, (observed, expected) in enumerate(zip(values, reference, strict=True)):
            np.testing.assert_array_equal(observed, expected, strict=True,
                                          err_msg=f"{module}: IREE vs Arm, return #{j}")
    return values
