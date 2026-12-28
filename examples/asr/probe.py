"""Expose one projected Whisper cache cell, up to and including its integer dot product."""
from common import START, fingerprint, read_json, validate
import numpy as np
import onnx
from onnx import helper, numpy_helper, TensorProto as T

from cross import projections
from recognize import session


def bits(x):
    return int(np.asarray(x, dtype="<f4").view("<u4").item())


def inspect(out, hidden, cache, key, slot, variant):
    operation = dict(recode="MatMulInteger", raw="PairRaw", dnnl="PairDnnl")[variant]
    m = onnx.load(out / f"decoder.{variant}.onnx")
    op, scale, bias = projections(m, operation)[key]
    init = {x.name: x for x in m.graph.initializer}

    def value(name):
        return numpy_helper.to_array(init[name])

    az = op.input[2]
    activation_scale = next(n.output[1] for n in m.graph.node if op.input[0] in n.output)
    shape = [1, 1500, 384]
    taps = [(op.input[0], T.UINT8, shape), (az, T.UINT8, []),
            (op.output[0], T.INT32, shape), (activation_scale, T.FLOAT, [])]
    for name, data_type, dims in taps:
        m.graph.output.append(helper.make_tensor_value_info(name, data_type, dims))
    engine = session(m.SerializeToString(), None if variant == "recode" else out / "kernel.so")
    outputs = [p[0] for p in taps] + [key.replace("past_key_values.", "present.")]
    x, z, y, a_scale, projected = engine.run(
        outputs, {"input_ids": np.asarray([START], dtype="<i8"), "encoder_hidden_states": hidden})
    validate(cache[key].tobytes() == projected.tobytes(), "instrumentation changed the projection")
    _, head, frame, lane = slot
    col = head*64 + lane
    a = x[0, frame]
    b = value(op.input[1])[:, col]
    bz = value(op.input[3])[col]
    validate(a.shape == b.shape == (384,) and int(bz) == (128 if variant == "recode" else 0),
             "invalid projection operands")
    w = b.astype(np.int64) - int(bz)
    exact = int((a.astype(np.int64) - int(z)) @ w)
    pair = (a.astype(np.int64) * w).reshape(192, 2).sum(axis=1)
    clipped = np.clip(pair, -32768, 32767)
    compensation = int(w.sum()) * int(z)
    raw = int(clipped.sum()) - compensation
    integer = int(y[0, frame, col])
    validate(integer == (exact if variant == "recode" else raw), "unexpected integer output")
    scaled = np.float32(integer) * np.float32(a_scale * value(scale)[col])
    actual = scaled if bias is None else np.float32(scaled + value(bias)[col])
    validate(bits(actual) == bits(projected[slot]), "float cache reconstruction failed")
    dot = dict(activation_sha256=fingerprint(a), centered_column_sha256=fingerprint(w.astype("i1")),
               pairs=pair.tolist(), zero=int(z), column_sum=int(w.sum()),
               exact=exact, raw=raw, saturated=np.flatnonzero(pair != clipped).tolist())
    return dot, dict(integer=integer, cache_bits=bits(actual))


def inspect_cell(out, hidden, base, donor, key, slot):
    exact, recoded = inspect(out, hidden, base, key, slot, "recode")
    raw, clipped = inspect(out, hidden, donor, key, slot, "raw")
    validate(exact == raw and exact["exact"] != raw["raw"] and
             recoded["cache_bits"] != clipped["cache_bits"], "not an integer saturation witness")
    details = dict(dot=exact, recode=recoded, raw=clipped)
    if "decoder.dnnl.onnx" in read_json(out / "graphs.json")["models"]:
        dnnl, actual = inspect(out, hidden, donor, key, slot, "dnnl")
        validate(dnnl == raw and actual == clipped, "oneDNN did not reproduce the cache cell")
        details["dnnl"] = actual
    return details
