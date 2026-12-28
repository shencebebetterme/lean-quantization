"""Offload just the first convolution to IREE and rejoin the default LiteRT CPU delegate."""

import copy
from hashlib import sha256
import json

import flatbuffers
import numpy as np
from tosa_tools import tosa_serializer as ser

import artifact
import capture
from cpu import compare_activations, compile_program, cpu, tapped
from experiment import equal, observe
from lowering import I8, I32, Lowering, run_graph
from network import (INPUT, MODEL, OUTPUTS, SCORES, Scale, asset, check, images, invoke, scalar)
from protocol import STEM, WITNESS, pack
from thresholds import thresholds


def prepare(layer, tensors):
    """Read the same weight scales and evaluate explicitly rounded float32 operations."""
    sx, _ = scalar(tensors[INPUT])
    sy, _ = scalar(tensors[110])
    op = layer.op
    check(layer.index == 1 and op.weights.shape == (32, 3, 3, 3) and op.stride == 2,
          "unexpected input layer")
    check(layer.iz == -1 and layer.oz == -128 and layer.shape == (1, 112, 112, 32),
          "unexpected stem layout")
    q = op.weight_scales * np.float32(sx) / np.float32(sy)
    weights = op.weights.astype(np.int64).reshape(32, 27)
    pos = np.maximum(weights, 0).sum(1)
    neg = np.minimum(weights, 0).sum(1)
    lo = op.bias - 127 * pos + 128 * neg
    hi = op.bias + 128 * pos - 127 * neg
    check(lo.min() >= -(1 << 30) and hi.max() <= 1 << 24,
          "positive accumulator must be exact in binary32")
    table, channels = [], []
    for c, mult in enumerate(q):
        num, den = float(mult).as_integer_ratio()
        m, s = op.scales[c].m, op.scales[c].s
        row = thresholds(num, den, m, s)
        for j, bound in enumerate(row[1:-1], 1):
            if bound <= 1 << 24:
                check(np.rint(np.float32(bound - 1) * mult) < j <= np.rint(np.float32(bound) * mult),
                      "integer threshold disagrees with float32 at adjacent inputs")
        table.append(row)
        channels.append([int(mult.view(np.uint32)), num, den, m, s, int(lo[c]), int(hi[c])])
    return q, np.asarray(table, dtype=np.int32), channels


class Partition(Lowering):
    def __init__(self, name, q, table):
        super().__init__("single" if name == "single" else "portable")
        self.name, self.q, self.table = name, q, table

    def reshape(self, x, shape):
        vec = self.graph.addConst([len(shape)], ser.DType.SHAPE, np.array(shape, dtype=np.int64))
        return self.op("Reshape", ser.Op.RESHAPE, [x, vec], shape, I32)

    def requantize(self, layer, x, scales, oz=None):
        if self.name in ("single", "signed"):
            return super().requantize(layer, x, scales, oz)
        shape = layer.shape
        if self.name == "mixed":
            # A mixed target emulates the observed FP32 multiplication and ties-to-even cast.
            fmt = ser.DType.FP32
            m = self.graph.addConst([1, 1, 1, 32], fmt, self.q.reshape((1, 1, 1, 32)))
            val = self.op("Cast", ser.Op.CAST, [x], shape, fmt)
            product = self.op("Mul", ser.Op.MUL, [val, m, self.const([0], I8)], shape, fmt)
            codes = self.op("Cast", ser.Op.CAST, [product], shape, I32)
        else:
            check(self.name == "integer", "unknown cut")
            codes = self.correct(x, scales, shape, oz)
        return self.rescale(codes, shape, [Scale(1 << 30, 30)], oz=oz)

    def correct(self, x, scales, shape, oz):
        # Fold the channel into the index. All lookups are within one
        # 32 × 257 table, including the two sentinels in every channel.
        val = self.rescale(x, shape, scales, oz=oz)
        base = self.rescale(val, shape, [Scale(1 << 30, 30)], iz=oz)
        offsets = self.const((np.arange(32) * 257).reshape(1, 1, 1, 32), I32)
        indexes = self.op("Add", ser.Op.ADD, [base, offsets], shape, I32)
        lookup = self.const(self.table.reshape((1, 32 * 257, 1)), I32)
        unit = self.const([[[[1]]]], I32)

        def fetch(ix):
            flat = self.reshape(ix, [1, 401408])
            found = self.op("Gather", ser.Op.GATHER, [lookup, flat], [1, 401408, 1], I32)
            return self.reshape(found, list(shape))

        lo = fetch(indexes)
        hi = fetch(self.op("Add", ser.Op.ADD, [indexes, unit], shape, I32))
        over = self.op("GreaterEqual", ser.Op.GREATER_EQUAL, [x, hi], shape, ser.DType.BOOL)
        good = self.op("GreaterEqual", ser.Op.GREATER_EQUAL, [x, lo], shape, ser.DType.BOOL)
        plus = self.op("Add", ser.Op.ADD, [base, unit], shape, I32)
        minus = self.op("Sub", ser.Op.SUB, [base, unit], shape, I32)
        branch = self.op("Select", ser.Op.SELECT, [good, base, minus], shape, I32)
        return self.op("Select", ser.Op.SELECT, [over, plus, branch], shape, I32)


def cut(model, debug):
    tail = copy.copy(model)
    graph = copy.copy(model.subgraphs[0])
    graph.inputs = graph.operators[1].outputs
    graph.operators = graph.operators[2:]
    if debug:
        graph.outputs = np.asarray([*range(111, 175), SCORES], dtype=np.int32)
    tail.subgraphs = [graph]
    tail.signatureDefs = []
    builder = flatbuffers.Builder(0)
    builder.Finish(tail.Pack(builder), file_identifier=b"TFL3")
    return cpu(bytes(builder.Output()), default=True, taps=debug, first_output=111)


def witness(layer, q, x, measured, single):
    """Keep scalar arithmetic only. No image patch is stored."""
    where = np.flatnonzero(measured != single)
    if len(where) != 1:
        return bytes(WITNESS.size)
    lane = int(where[0])
    _, r, col, c = np.unravel_index(lane, layer.shape)
    patch = x[0, 2*r:2*r+3, 2*col:2*col+3].astype(np.int64) - layer.iz
    kernel = layer.op.weights[c, :patch.shape[0], :patch.shape[1]].astype(np.int64)
    acc = int((patch * kernel).sum() + layer.op.bias[c])
    fp = np.float32(acc) * q[c]
    source = int(measured.flat[lane])
    alt = int(single.flat[lane])
    scale = layer.op.scales[c]
    integer = (acc * scale.m + (1 << (scale.s - 1))) >> scale.s
    check(source == min(127, max(-128, int(np.rint(fp)) - 128)) and
          alt == min(127, max(-128, integer - 128)), "counterfactual lane arithmetic mismatch")
    return WITNESS.pack(lane + 1, acc, source, alt, scale.m, scale.s,
                        int(q[c].view(np.uint32)), int(fp.view(np.uint32)))


class Runner:
    def __init__(self, cache, output=None):
        model, _, layers, self.labels = capture.model_files(cache, True)
        self.layer = layers[0]
        self.q, self.table, self.channels = prepare(self.layer, model.subgraphs[0].tensors)
        self.full = cpu(asset(cache, MODEL, True), default=True)
        self.debug = cpu(tapped(model), default=True, taps=True)
        self.tail = cut(model, False)
        self.tail_debug = cut(model, True)
        if output is not None:
            from iree.runtime import load_vm_flatbuffer_file
            self.compiled = {
                name: load_vm_flatbuffer_file(str(output / name / "model.vmfb"), driver="local-sync")
                for name in STEM[1:]
            }

    def run(self, example, oracle=None):
        photo = example.read()
        rgb = images(photo)["crop"]
        base = invoke(self.full, 0, rgb)
        equal(invoke(self.debug, 0, rgb), base, "default observations changed the original scores")
        feed = self.debug.get_tensor(INPUT)
        equal(feed, (rgb.astype(np.int16) - 128).astype(np.int8), "input conversion")
        original = [self.debug.get_tensor(j) for j in OUTPUTS]
        equal(invoke(self.tail, 110, original[0]), base, "unmodified cut changed scores")
        scores = {"default": base}
        logits = {"default": original[-1]}
        stats = {"default": observe(original, base, original, base, self.labels)}
        for name in STEM[1:]:
            if oracle is not None:
                value, = run_graph(*oracle[name], feed, 1)
            else:
                value = self.compiled[name].main(feed).to_host()
            if name == "single":
                extra = witness(self.layer, self.q, feed, original[0], value)
            scores[name] = invoke(self.tail, 110, value)
            equal(invoke(self.tail_debug, 110, value), scores[name], f"{name}: default suffix taps")
            taps = [value, *(self.tail_debug.get_tensor(j) for j in OUTPUTS[1:])]
            logits[name] = taps[-1]
            stats[name] = observe(taps, scores[name], original, base, self.labels)
            if name in STEM[-2:]:
                compare_activations(taps, original, name)
                equal(scores[name], base, f"{name}: default CPU scores")
        if oracle is not None:
            return stats
        return pack(example.label, photo, rgb, stats, logits, scores, STEM) + extra


def compile_all(cache, output, examples):
    rt = Runner(cache)
    programs, oracle = {}, {}
    for name in STEM[1:]:
        print(f"Compiling the {name} partition", flush=True)
        graph = Partition(name, rt.q, rt.table).serialize([rt.layer], taps=True)
        oracle[name] = compile_program(output / name, graph, floating=(name == "mixed"))
        artifact.verify(name, output / name, graph)
        programs[name] = sha256(graph).hexdigest()
    (output / "channels.json").write_text(json.dumps(rt.channels, indent=2) + "\n", encoding="utf-8")
    return programs, {name: rt.run(items[0], oracle) for name, items in examples.items()}


if __name__ == "__main__":
    capture.main(Runner, compile_all, STEM, __doc__)
