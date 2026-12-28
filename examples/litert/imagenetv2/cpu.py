"""Match the observed optimized x86-64 LiteRT CPU contract and measure the default delegate."""

import copy
from dataclasses import replace
from hashlib import sha256
import subprocess

import flatbuffers
import numpy as np

import capture
from protocol import CPU, DIAGNOSTICS, LAYERS, pack
from experiment import equal, observe
from lowering import Lowering, host, run_graph
from network import (INPUT, LOGITS, MODEL, OUTPUTS, SCORES, Conv, Interpreter, Mean, OpResolverType,
                     Scale, asset, check, images, invoke, scalar, scale, suffix)
from probe import first_layer


def average(layers, tensors):
    """The specialized int8 4-D mean uses uncentered sums and a separately rounded bias."""
    layer = layers[62]
    check(isinstance(layer.op, Mean) and layer.index == 63, "unexpected global-average position")
    sx, ix = scalar(tensors[layer.inputs[0]])
    sy, iy = scalar(tensors[layer.output])
    shift = np.float32(ix) * np.float32(sx) / np.float32(sy)
    bias = iy - int(shift + np.copysign(np.float32(0.5), shift))
    multiplier = np.float32(sx) / (np.float32(49) * np.float32(sy))
    q = scale(float(multiplier), 1.0)
    check((bias, q) == (30, Scale(1729680256, 36)), "changed average preparation")
    return replace(layer, iz=0, oz=bias, op=Mean(q))


class Aligned(Lowering):
    """Tune the translator to the integer behavior observed on this host."""

    def requantize(self, layer, x, scales, oz=None):
        if isinstance(layer.op, Mean) or (isinstance(layer.op, Conv) and not layer.op.depthwise):
            check(all(q.s > 31 for q in scales), "both rounding operations must be present")
            # The high multiply and the second stage each round ties towards +infinity.
            high = self.rescale(x, layer.shape, [Scale(q.m, 31) for q in scales])
            tail = [Scale(1 << 30, q.s - 1) for q in scales]
            return self.rescale(high, layer.shape, tail, oz=oz)
        # The two programs differ in how depthwise convolutions and residual
        # branches preserve the ordinary LiteRT signed rounding convention.
        return super().requantize(layer, x, scales, oz)


def compiled(directory, layers, name, taps):
    extension = name == "aligned_ext"
    program = Aligned("double" if extension else "portable").serialize(layers, taps)
    return compile_program(directory, program, extension)


def compile_program(directory, program, extension=False, floating=False):
    directory.mkdir()
    binary, raw = directory / "model.tosa", directory / "raw.mlir"
    mlir, module = directory / "model.mlir", directory / "model.vmfb"
    binary.write_bytes(program)
    subprocess.run(["tosa-translate", "--deserialize", binary, "-o", raw], check=True)
    profiles = "pro_int,pro_fp" if floating else "pro_int"
    target = f"specification_version=1.0 profiles={profiles} level=none"
    if extension:
        target += " extensions=doubleround"
    subprocess.run(["tosa-opt", f"--tosa-attach-target={target}",
                    "--tosa-validate=strict-op-spec-alignment validate-function-signature",
                    raw, "-o", mlir], check=True)
    raw.unlink()
    subprocess.run(["iree-compile", "--mlir-disable-threading", "--iree-input-type=tosa",
                    "--iree-hal-target-backends=llvm-cpu", "--iree-llvmcpu-target-cpu=generic",
                    mlir, "-o", module], check=True)
    return program, [(module, host)]


def optimized_tail(model):
    """Keep the optimized reshape, softmax and final conversion unchanged."""
    tail = copy.copy(model)
    graph = copy.copy(model.subgraphs[0])
    graph.inputs = graph.operators[LAYERS].outputs
    graph.operators = graph.operators[LAYERS + 1:]
    tail.subgraphs = [graph]
    tail.signatureDefs = []
    builder = flatbuffers.Builder(0)
    builder.Finish(tail.Pack(builder), file_identifier=b"TFL3")
    return cpu(bytes(builder.Output()))


def tapped(model):
    """Add output observations to a separate copy so the default delegate stays enabled."""
    extra = copy.copy(model)
    graph = copy.copy(model.subgraphs[0])
    graph.outputs = np.asarray([*range(INPUT, LOGITS + 2), SCORES], dtype=np.int32)
    extra.subgraphs = [graph]
    extra.signatureDefs = []
    builder = flatbuffers.Builder(0)
    builder.Finish(extra.Pack(builder), file_identifier=b"TFL3")
    return bytes(builder.Output())


def cpu(data, default=False, taps=False, first_output=110):
    resolver = OpResolverType.AUTO if default else OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES
    lite = Interpreter(model_content=data, num_threads=1, experimental_op_resolver_type=resolver,
                       experimental_preserve_all_tensors=(taps and not default))
    lite.allocate_tensors()
    delegates = [op for op in lite._get_ops_details() if op["op_name"] == "DELEGATE"]
    expected = list(range(first_output, 175)) if taps else [174]
    check((len(delegates) == 1 and delegates[0]["outputs"].tolist() == expected)
          if default else not delegates, "unexpected delegate coverage")
    return lite


def compare_activations(values, expected, name):
    for i, a, b in zip(OUTPUTS, values, expected, strict=True):
        equal(a, b, f"{name} vs optimized LiteRT builtin at tensor {i}")


def rounding(acc, scales, zero):
    """Return ties-up, signed ties-away, and the exact visible negative halfway mask."""
    m = np.asarray([q.m for q in scales], dtype=np.int64)
    r = np.asarray([q.s - 31 for q in scales], dtype=np.int64)
    high = (acc * m + (1 << 30)) >> 31
    half = 1 << (r - 1)
    up = ((high + half) >> r) + zero
    signed = ((high + half - (high < 0)) >> r) + zero
    visible = (high < 0) & ((high & ((1 << r) - 1)) == half) & (-128 < up) & (up <= 127)
    a = np.clip(up, -128, 127).astype(np.int8)
    b = np.clip(signed, -128, 127).astype(np.int8)
    equal(visible, a != b, "negative tie visibility")
    return a, b, int(np.count_nonzero(visible))


def pointwise(layer, inputs):
    op = layer.op
    check(isinstance(op, Conv) and op.weights.shape[1:3] == (1, 1), "expected 1x1 convolution")
    w = op.weights[:, 0, 0, :].astype(np.int64)
    acc = (inputs.astype(np.int64) - layer.iz) @ w.T + op.bias
    return rounding(acc, op.scales, layer.oz)


def diagnostics(layers, tensors, prepared, reference, ordinary, optimized, default):
    """Per-operator comparisons, always with the same input for both proposed formulas."""
    trace = first_layer(layers[0], tensors, reference)
    sx, _ = scalar(tensors[INPUT])
    sy, _ = scalar(tensors[110])
    q = layers[0].op.weight_scales * np.float32(sx) / np.float32(sy)
    f = np.rint(trace.accumulators.astype(np.float32) * q).astype(np.int32)
    fp = np.clip(f + layers[0].oz, -128, 127).astype(np.int8)
    against_single = np.count_nonzero(default[0] != trace.single)
    against_fp = np.count_nonzero(default[0] != fp)

    equal(ordinary[0], optimized[0], "builtin stem")
    equal(ordinary[1], optimized[1], "builtin depthwise")
    up, signed, count = pointwise(layers[2], ordinary[1])
    equal(up, optimized[2], "negative ties in optimized op 3")
    equal(signed, ordinary[2], "negative ties in reference op 3")
    total = optimized[61].astype(np.int64).sum((1, 2), keepdims=True)
    up, _, mean_ties = rounding(total, [prepared.op.out], prepared.oz)
    equal(up, optimized[62], "specialized mean")
    mean = layers[62]
    _, centered, _ = rounding(total - 49 * mean.iz, [mean.op.out], mean.oz)
    against_reference = np.count_nonzero(centered != optimized[62])
    up, _, head_ties = pointwise(layers[63], optimized[62])
    equal(up, optimized[63], "optimized classifier")
    return (against_single, against_fp, count, against_reference, mean_ties, head_ties)


class Runtimes:
    def __init__(self, cache):
        data = asset(cache, MODEL, True)
        model, self.reference, self.layers, self.labels = capture.model_files(cache, True)
        self.reference_tail = suffix(model, LAYERS)
        self.tail = optimized_tail(model)
        self.tensors = model.subgraphs[0].tensors
        self.prepared = average(self.layers, self.tensors)
        self.builtin = cpu(data)
        self.builtin_taps = cpu(data, taps=True)
        self.default = cpu(data, default=True)
        self.default_taps = cpu(tapped(model), default=True, taps=True)

    def measure(self, rgb):
        scores, values = {}, {}
        for name, runtime, debug in (("builtin", self.builtin, self.builtin_taps),
                                     ("default", self.default, self.default_taps),
                                     ("reference", self.reference, self.reference)):
            scores[name] = invoke(runtime, 0, rgb)
            if debug is not runtime:
                equal(invoke(debug, 0, rgb), scores[name], f"{name}: taps vs unmodified output")
            values[name] = [debug.get_tensor(i) for i in OUTPUTS]
            tail = self.reference_tail if name == "reference" else self.tail
            equal(invoke(tail, LOGITS, values[name][-1]), scores[name],
                  f"{name}: logits vs final scores")
        feed = self.reference.get_tensor(INPUT)
        for runtime in (self.builtin_taps, self.default_taps):
            equal(runtime.get_tensor(INPUT), feed, "input conversion")
        extra = diagnostics(self.layers, self.tensors, self.prepared, self.reference,
                            values["reference"], values["builtin"], values["default"])
        stats = {name: observe(values[name], scores[name], values["builtin"], scores["builtin"],
                               self.labels) for name in values}
        suffix_changes = [np.count_nonzero(invoke(self.reference_tail, LOGITS, values[k][-1]) !=
                                           scores[k]) for k in ("builtin", "default")]
        return feed, values, scores, stats, DIAGNOSTICS.pack(*extra, *suffix_changes)


class Runner(Runtimes):
    def __init__(self, cache, output):
        from iree.runtime import load_vm_flatbuffer_file

        super().__init__(cache)
        self.programs = {
            name: load_vm_flatbuffer_file(str(output / name / "model.vmfb"), driver="local-sync")
            for mode in CPU[-2:] for name in (mode, mode + "-taps")
        }

    def run(self, example):
        photo = example.read()
        rgb = images(photo)["crop"]
        feed, values, scores, stats, extra = self.measure(rgb)
        logits = {name: taps[-1] for name, taps in values.items()}
        for name in CPU[-2:]:
            taps = [v.to_host() for v in self.programs[name + "-taps"].main(feed)]
            compare_activations(taps, values["builtin"], name)
            logits[name] = self.programs[name].main(feed).to_host()
            equal(logits[name], taps[-1], f"{name}: deployment vs taps")
            scores[name] = invoke(self.tail, LOGITS, logits[name])
            equal(scores[name], scores["builtin"], f"{name}: classifier result")
            stats[name] = observe(taps, scores[name], values["builtin"], scores["builtin"], self.labels)
        return pack(example.label, photo, rgb, stats, logits, scores, CPU) + extra


def compile_all(cache, output, examples):
    rt = Runtimes(cache)
    layers = [*rt.layers[:62], rt.prepared, *rt.layers[63:]]
    cases = {split: rt.measure(images(items[0].read())["crop"]) for split, items in examples.items()}
    programs = {}
    for mode in CPU[-2:]:
        for taps in (True, False):
            name = mode + "-taps" if taps else mode
            print(f"Compiling {name} and running Arm/IREE controls", flush=True)
            graph, runners = compiled(output / name, layers, mode, taps)
            programs[name] = sha256(graph).hexdigest()
            for split, (feed, values, scores, stats, _) in cases.items():
                out = run_graph(graph, runners, feed, LAYERS if taps else 1)
                if taps:
                    compare_activations(out, values["builtin"], f"{split}/{mode}")
                    stats[mode] = observe(out, scores["builtin"], values["builtin"],
                                          scores["builtin"], rt.labels)
                else:
                    equal(out[0], values["builtin"][-1], f"{split}/{mode}: deployment")
    return programs, {split: case[3] for split, case in cases.items()}


if __name__ == "__main__":
    capture.main(Runner, compile_all, CPU, __doc__)
