"""Independently recompute integer projections at the two observed activation batches."""
from hashlib import sha256

import numpy as np
import onnx
from onnx import numpy_helper as nh

from compact import EXACT, POLICIES, PREFIX, hazard, unpack
from inference import session
from sst2 import BATCH, inputs, validate

STARTS = (248, 520)


def instrument(graph, names, types):
    original_count = len(graph.graph.output)
    # Symbolic shape inference can lose rank through a runtime Shape/Reshape.
    # These boundaries all have the same rank as the original matrix product.
    for name in names:
        descriptor = graph.graph.output.add()
        descriptor.CopyFrom(types[name])
        descriptor.name = name
    onnx.checker.check_model(graph)
    runtime = session(graph.SerializeToString(), 4)
    del graph.graph.output[original_count:]
    return runtime


def coefficients(key, index, node, w, tensors):
    """Reconstruct the signed coefficient matrix from serialized ONNX initializers."""
    if key == "reference":
        return w, None
    base = tensors[node.input[1]]
    validate(base.dtype == w.dtype == np.dtype("i1") and base.shape == w.shape and
             not np.any(hazard(base)), "invalid primary coefficients")
    pair = w[::2].astype("i2") + w[1::2]
    excess = pair - pair.clip(-128, 128)
    expected = w.astype("i2")
    expected[1::2] -= excess
    validate(np.array_equal(expected, base), "clipping rule changed")
    prefix = f"{PREFIX}{index}_"
    extra = np.zeros_like(w)
    if prefix + "d" in tensors:
        extra = unpack(*w.shape, tensors[prefix+"idx"], tensors[prefix+"d"])
        validate(tensors[prefix+"zb"].item() == 0, "side must use a symmetric zero point")
    elif prefix + "weights" in tensors:
        extra = tensors[prefix+"weights"]
        validate(not np.any(hazard(extra)), "unsafe uncompressed correction")
    # A policy may drop entire coefficients. Partial weights are outside the contract.
    delta = w.astype("i2") - base
    validate(np.all((extra == 0) | (extra == delta)), "unexpected residual coefficient")
    effective = base.astype("i2") + extra
    if key in EXACT:
        validate(np.array_equal(effective, w), "an exact graph omitted a correction")
    return effective, base if np.any(extra) else None


def multiply(centered, w):
    # 3072 * 255 * 128 < 2^31, including every possible partial sum.
    validate(w.ndim == 2 and w.shape[0] <= 3072 and w.min() >= -128 and w.max() <= 127,
             "out-of-profile signed column")
    return np.einsum("...k,kn->...n", centered, w.astype("<i4"))


def probe(key, feed, baseline, layers, params, tensors, names, runtime, fingerprint):
    values = runtime.run(["logits", *names], feed)
    validate(values[0].tobytes() == baseline.tobytes(), "diagnostic changed the logits")
    taps = dict(zip(names, values[1:], strict=True))
    count = errors = maximum = 0
    for i, node in layers:
        a, z = taps[node.input[0]], taps[node.input[2]]
        observed = taps[node.output[0]]
        w = params[node.input[1]]
        validate(a.dtype == z.dtype == np.uint8 and z.shape == () and a.shape[-1] == w.shape[0],
                 "unexpected activation profile")
        centered = a.astype("<i4") - int(z)
        original = multiply(centered, w)
        effective, base = coefficients(key, i, node, w, tensors)
        expected = original if np.array_equal(effective, w) else multiply(centered, effective)
        np.testing.assert_array_equal(observed, expected, strict=True, err_msg=node.name)
        if base is not None:
            primary = taps[f"{PREFIX}{i}_base"]
            np.testing.assert_array_equal(primary, multiply(centered, base),
                                          strict=True, err_msg=node.name)
        error = np.abs(original - observed)
        limit = 255 * np.abs(w.astype("i4") - effective).sum(0)
        validate(np.all(error <= limit), "local integer error exceeded its bound")
        count += observed.size
        errors += int(np.count_nonzero(error))
        maximum = max(maximum, int(error.max()))
        for t in (a, z, observed):
            fingerprint.update(t.tobytes())
    return dict(cells=count, differing=errors, max_abs_error=maximum)


def audit(cache, out, paths):
    original = onnx.load(out / "full.onnx")
    layers = [(i, n) for i, n in enumerate(original.graph.node) if n.op_type == "MatMulInteger"]
    validate(len(layers) == 38, "wrong projection count")
    params = {p.name: nh.to_array(p) for p in original.graph.initializer}
    boundary = {name for _, n in layers for name in (n.input[0], n.input[2], n.output[0])}
    types = {v.name: v for v in onnx.shape_inference.infer_shapes(original).graph.value_info}
    for i, node in layers:
        types[f"{PREFIX}{i}_base"] = types[node.output[0]]
    x, _ = inputs(cache)
    feeds = [{k: v[i:i+BATCH] for k, v in x.items()} for i in STARTS]
    result = {}
    for key in ("reference", *POLICIES):
        graph = onnx.load(paths[key])
        tensors = {p.name: nh.to_array(p) for p in graph.graph.initializer}
        names = sorted(boundary | {v for n in graph.graph.node for v in n.output
                                   if v.startswith(PREFIX) and v.endswith("_base")})
        baseline = session(paths[key], 4)
        logits = [baseline.run(["logits"], feed)[0] for feed in feeds]
        del baseline
        runtime = instrument(graph, names, types)
        fingerprint = sha256()
        checks = [probe(key, feed, clean, layers, params, tensors, names, runtime, fingerprint)
                  for feed, clean in zip(feeds, logits, strict=True)]
        result[key] = dict(boundary_sha256=fingerprint.hexdigest(), batches=checks)
        print(key, checks, flush=True)
        del runtime
        if key in EXACT:
            validate(result[key] == result["reference"], "exact boundaries changed")
    return dict(batch_starts=list(STARTS), batch_size=BATCH, layers=len(layers), graphs=result)
