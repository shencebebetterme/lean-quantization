"""Trace all first-layer differences directly from the input patch and int8 weights."""

from dataclasses import dataclass
import numpy as np

from network import check, Conv, INPUT, invoke, RGB, scalar


PROBE = (0, 0, 9, 24)


@dataclass
class Trace:
    accumulators: np.ndarray
    source: np.ndarray
    single: np.ndarray
    witness: dict


def first_layer(layer, tensors, lite):
    op = layer.op
    check(layer.index == 1 and isinstance(op, Conv) and not op.depthwise
          and op.weights.shape == (32, 3, 3, 3) and op.stride == 2
          and layer.iz == -1 and layer.oz == -128, "unexpected stem")
    x = lite.get_tensor(INPUT).astype(np.int64)
    check(x.shape == RGB, "wrong input shape")
    # SAME padding at stride two on this input inserts one zero-code
    # column on the right and one zero-code row at the bottom.
    x = np.pad(x, ((0, 0), (0, 1), (0, 1), (0, 0)), constant_values=layer.iz)
    windows = np.lib.stride_tricks.sliding_window_view(x, (3, 3), axis=(1, 2))
    patches = windows[:, ::2, ::2].transpose(0, 1, 2, 4, 5, 3).reshape(-1, 27)
    weights = op.weights.reshape(32, 27).astype(np.int64)
    acc = ((patches - layer.iz) @ weights.T + op.bias).reshape(layer.shape)
    check(-(1 << 30) <= acc.min() and acc.max() < 1 << 30, "first RESCALE precondition")
    m = np.array([q.m for q in op.scales], dtype=np.int64)
    s = np.array([q.s for q in op.scales], dtype=np.int64)
    r = s - 31
    # Recompute gemmlowp's signed nudge and truncation towards zero.
    product = acc * m
    t = product + np.where(product < 0, 1 - (1 << 30), 1 << 30)
    high = np.sign(t) * (np.abs(t) >> 31)
    mask = (1 << r) - 1
    threshold = (mask >> 1) + (high < 0)
    two = (high >> r) + ((high & mask) > threshold)
    source = np.clip(two + layer.oz, -128, 127).astype(np.int8)
    np.testing.assert_array_equal(source, lite.get_tensor(layer.output), strict=True)
    biased = product + (1 << (s - 1))
    q = (biased >> s) + layer.oz
    single = np.clip(q, -128, 127).astype(np.int8)
    # Quantization.Lite.visible_iff, checked at every measured accumulator.
    rem = biased % (1 << s)
    visible = np.where(acc < 0, (rem < 1 << 30) & (-128 < q) & (q <= 127),
                       (rem >= (1 << s) - (1 << 30)) & (-128 <= q) & (q < 127))
    np.testing.assert_array_equal(visible, source != single, strict=True)

    _, row, col, c = PROBE
    sx, _ = scalar(tensors[INPUT])
    sy, _ = scalar(tensors[layer.output])
    witness = {
        "nhwc": list(PROBE), "patch": patches[row * layer.shape[2] + col].tolist(),
        "weights": weights[c].tolist(), "bias": int(op.bias[c]),
        "scale_bits": np.asarray([sx, op.weight_scales[c], sy], dtype=np.float32).view(np.uint32).tolist(),
        "acc": int(acc[PROBE]), "m": int(m[c]), "shift": int(s[c]),
        "product": int(product[PROBE]), "high": int(high[PROBE]),
        "source": int(source[PROBE]), "single": int(single[PROBE]),
    }
    return Trace(acc, source, single, witness)


def intervene(trace, tail):
    """One original LiteRT suffix invocation per distinct differing NHWC lane."""
    for index in np.flatnonzero(trace.source != trace.single):
        changed = trace.source.copy()
        changed.flat[index] = trace.single.flat[index]
        scores = invoke(tail, 110, changed)[0]
        a, b = int(scores[653]), int(scores[668])
        scores[[653, 668]] = 0
        other = int(scores.max())
        check(other < max(a, b), f"another class contests the maximum at lane {index}")
        yield [int(index), int(trace.accumulators.flat[index]), int(trace.source.flat[index]),
               int(trace.single.flat[index]), a, b, other]
