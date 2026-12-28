"""Read the pinned Coral MobileNetV2 and recover the scalar LiteRT parameters."""

import copy
from dataclasses import dataclass
from fractions import Fraction
import hashlib
from io import BytesIO
import math
from pathlib import Path
import tempfile
import time
from urllib.request import urlopen

from ai_edge_litert import schema_py_generated as schema
from ai_edge_litert.interpreter import Interpreter, OpResolverType
import flatbuffers
import numpy as np
from PIL import Image, ImageOps


REVISION = "104342d2d3480b3e66203073dac24f4e2dbb4c41"
BASE = f"https://raw.githubusercontent.com/google-coral/test_data/{REVISION}/"
MODEL = "tf2_mobilenet_v2_1.0_224_ptq.tflite"
PHOTO = "grace_hopper.bmp"
LABELS = "imagenet_labels.txt"
ASSETS = {
    MODEL: (4070174, "5d3137241276e79c86d14a74fe43581398ae0e815191d3dba45495b810840e8c"),
    PHOTO: (921738, "c43444bf3b1b1e3080551ca194bd231da4b67f20fc91454502915a6b806b614f"),
    LABELS: (21686, "b8aaeb5630c62626a7d124a05c0e14230a7ffdd2136a31d0190a4fb71c1d82f1"),
}

# The original graph re-encodes uint8 to int8 at #0, produces the
# classifier logits at #64, then reshapes, normalizes and re-encodes.
INPUT = 109
OUTPUTS = range(110, 174)
LOGITS = 173
SCORES = 176
RGB = (1, 224, 224, 3)


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def asset(directory: Path, name: str, offline: bool) -> bytes:
    size, expected = ASSETS[name]
    return verified(directory, BASE + name, size, expected, offline)


def verified(directory: Path, url: str, size: int, expected: str, offline: bool) -> bytes:
    """Verify before decoding, including cache hits. Never replace a bad cache entry."""
    name = url.rsplit("/", 1)[1]
    path = directory / name
    if path.exists():
        with path.open("rb") as stream:
            data = stream.read(size + 1)
        check(len(data) == size and sha(data) == expected, f"bad cached digest for {path}")
        return data
    check(not offline, f"missing in offline cache: {name}")
    directory.mkdir(parents=True, exist_ok=True)
    for attempt in range(3):
        try:
            with urlopen(url, timeout=120) as stream:
                data = stream.read(size + 1)
            break
        except OSError:
            if attempt == 2:
                raise
            time.sleep(1 + attempt)
    check(len(data) == size and sha(data) == expected, f"bad downloaded digest for {name}")
    with tempfile.NamedTemporaryFile(dir=directory) as tmp:
        tmp.write(data)
        tmp.flush()
        try:
            path.hardlink_to(tmp.name)
        except FileExistsError:
            return verified(directory, url, size, expected, True)
    return data


def images(photo):
    """A standard center crop and a separate full-frame control of the same photo."""
    with Image.open(BytesIO(photo)) as source:
        image = source.convert("RGB")
    crop = ImageOps.fit(image, (224, 224), method=Image.Resampling.BICUBIC)
    full = image.resize((224, 224), Image.Resampling.BILINEAR)
    return {"crop": np.array(crop)[None], "full": np.array(full)[None]}


@dataclass(frozen=True)
class Scale:
    m: int
    s: int  # TOSA shift. The corresponding LiteRT exponent is 31 - s.


def scale(numerator, denominator):
    """LiteRT QuantizeMultiplier for positive, normalized, non-underflowing inputs."""
    check(0 < numerator and 0 < denominator and math.isfinite(numerator)
          and math.isfinite(denominator), "invalid scale")
    significand, exponent = math.frexp(numerator / denominator)
    m = math.floor(significand * (1 << 31) + 0.5)
    if m == 1 << 31:
        m >>= 1
        exponent += 1
    s = 31 - exponent
    check((1 << 30) <= m < (1 << 31) and 2 <= s <= 62, "unsupported multiplier")
    # Each operand is an exact double here, including a product of two
    # binary32 scales. Check the result of the floating-point division
    # independently using the exact rational before rounding.
    q = Fraction(numerator) / Fraction(denominator) * (1 << s)
    check(2 * m - 1 <= 2 * q < 2 * m + 1, "Q31 rational cross-check failed")
    return Scale(m, s)


@dataclass
class Conv:
    weights: np.ndarray  # OHWI for regular, HWIM for depthwise
    bias: np.ndarray
    depthwise: bool
    stride: int
    scales: list[Scale]
    weight_scales: np.ndarray


@dataclass
class Add:
    left: Scale
    right: Scale
    out: Scale
    right_zp: int


@dataclass
class Mean:
    out: Scale


@dataclass
class Layer:
    index: int
    inputs: tuple[int, ...]  # activation tensor IDs
    output: int
    shape: tuple[int, ...]
    iz: int
    oz: int
    op: Conv | Add | Mean


def interpreter(data):
    lite = Interpreter(model_content=data, num_threads=1, experimental_preserve_all_tensors=True,
                       experimental_op_resolver_type=OpResolverType.BUILTIN_REF)
    lite.allocate_tensors()
    return lite


def suffix(model, after):
    """Keep the original operators and tensor IDs following a one-tensor cut."""
    tail = copy.copy(model)
    graph = copy.copy(model.subgraphs[0])
    graph.inputs = graph.operators[after].outputs
    graph.operators = graph.operators[after + 1:]
    tail.subgraphs = [graph]
    tail.signatureDefs = []
    builder = flatbuffers.Builder(0)
    builder.Finish(tail.Pack(builder), file_identifier=b"TFL3")
    return interpreter(bytes(builder.Output()))


def invoke(lite, index, x):
    lite.set_tensor(index, x)
    lite.invoke()
    return lite.get_tensor(SCORES)


def scalar(tensor):
    q = tensor.quantization
    check(len(q.scale) == len(q.zeroPoint) == 1, "per-tensor activation required")
    s, z = float(q.scale[0]), int(q.zeroPoint[0])
    check(s > 0 and math.isfinite(s) and -128 <= z <= 127, "invalid activation metadata")
    return s, z


def convolution(op, depthwise, tensor, lite):
    x, w, b = map(int, op.inputs)
    y = int(op.outputs[0])
    sx, _ = scalar(tensor[x])
    sy, zy = scalar(tensor[y])
    opt = op.builtinOptions
    check(opt.strideH == opt.strideW and opt.strideH in (1, 2)
          and opt.dilationHFactor == opt.dilationWFactor == 1
          and opt.padding == schema.Padding.SAME, "unexpected convolution geometry")
    if opt.fusedActivationFunction == schema.ActivationFunctionType.RELU6:
        check(zy == -128 and math.floor(6 / sy + 0.5) + zy == 127, "ReLU6 needs a clamp")
    else:
        check(opt.fusedActivationFunction == schema.ActivationFunctionType.NONE, "unsupported fusion")
    wt, bias = lite.get_tensor(w), lite.get_tensor(b)
    wq, bq = tensor[w].quantization, tensor[b].quantization
    channels = int(tensor[y].shape[-1])
    check(wt.dtype == np.int8 and bias.dtype == np.int32 and bias.shape == (channels,),
          "expected int8 weights and int32 bias")
    check(wq.quantizedDimension == (3 if depthwise else 0)
          and len(wq.scale) == len(wq.zeroPoint) == len(bq.scale) == len(bq.zeroPoint) == channels
          and not wq.zeroPoint.any() and not bq.zeroPoint.any(), "unsupported per-axis quantization")
    check(np.allclose(wq.scale.astype(np.float64) * sx, bq.scale, rtol=1e-6, atol=0),
          "bias scale inconsistent with input and weights")
    if depthwise:
        check(opt.depthMultiplier == 1 and wt.shape == (1, 3, 3, channels), "depth multiplier")
        wt = wt[0, ..., None]  # TFLite 1HWO -> TOSA HWIM
    else:
        check(wt.shape[0] == channels and wt.shape[3] == tensor[x].shape[3], "OHWI channels")
    scales = [scale(sx * float(s), sy) for s in wq.scale]
    check(all(q.s >= 32 for q in scales), "expected right shifts in 1..31")
    return Conv(wt, bias, depthwise, opt.strideH, scales, wq.scale)


def extract(model, lite):
    """This adapter is deliberately limited to the SHA-pinned, static integer graph."""
    check(model.version == 3 and len(model.subgraphs) == 1, "unexpected TFLite schema")
    graph = model.subgraphs[0]
    ops, tensors = graph.operators, graph.tensors
    codes = [model.operatorCodes[o.opcodeIndex].builtinCode for o in ops]
    bc = schema.BuiltinOperator
    check(len(ops) == 68 and codes[0] == bc.QUANTIZE
          and codes[65:] == [bc.RESHAPE, bc.SOFTMAX, bc.QUANTIZE], "unexpected model boundary")
    check(graph.inputs.tolist() == [0] and graph.outputs.tolist() == [SCORES]
          and ops[0].outputs.tolist() == [INPUT] and ops[65].inputs[0] == LOGITS
          and tuple(tensors[INPUT].shape) == RGB, "unexpected graph I/O")
    check(all(t.type in (schema.TensorType.INT8, schema.TensorType.UINT8, schema.TensorType.INT32)
              for t in tensors), "non-integer tensor")
    check(all(tensors[j].type == schema.TensorType.INT8 for j in range(INPUT, LOGITS + 1)),
          "expected signed activations")
    result = []
    for i, y in enumerate(OUTPUTS, start=1):
        op = ops[i]
        check(op.outputs.tolist() == [y], "unexpected body output")
        x = int(op.inputs[0])
        inputs = (x,)
        sx, zx = scalar(tensors[x])
        sy, zy = scalar(tensors[y])
        shape = tuple(map(int, tensors[y].shape))
        if codes[i] in (bc.CONV_2D, bc.DEPTHWISE_CONV_2D):
            desc = convolution(op, codes[i] == bc.DEPTHWISE_CONV_2D, tensors, lite)
        elif codes[i] == bc.ADD:
            b = int(op.inputs[1])
            inputs = (x, b)
            check(op.builtinOptions.fusedActivationFunction == schema.ActivationFunctionType.NONE
                  and tuple(tensors[x].shape) == tuple(tensors[b].shape) == shape,
                  "unsupported residual")
            sb, zb = scalar(tensors[b])
            twice_max = 2 * max(sx, sb)
            desc = Add(scale(sx, twice_max), scale(sb, twice_max),
                       scale(twice_max, sy * (1 << 20)), zb)
        elif codes[i] == bc.MEAN:
            check(op.builtinOptions.keepDims and lite.get_tensor(op.inputs[1]).tolist() == [1, 2]
                  and tuple(tensors[x].shape[1:3]) == (7, 7), "expected global 7x7 mean")
            # QuantizedMeanOrSum incorporates 1/49 after Q31 rounding.
            q = scale(sx, sy)
            extra = min((49).bit_length() - 1, 32, 62 - q.s)
            desc = Mean(Scale((q.m << extra) // 49, q.s + extra))
        else:
            raise ValueError(f"unsupported operator #{i}")
        check(all(INPUT <= index < y for index in inputs), "non-topological operand")
        result.append(Layer(i, inputs, y, shape, zx, zy, desc))
    return result
