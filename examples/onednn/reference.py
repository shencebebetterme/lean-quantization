"""Inputs and independent integer checks for the oneDNN matmul experiment."""

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np

MODEL_SHA = "4278337fd0ff3c68bfb6291042cad8ab363e1d9fbc43dcb499fe91c871902474"


def peak_weight(b):
    """Maximum per-column mass of either sign, safely including -128."""
    return int(np.maximum(np.maximum(b, 0).sum(axis=0), -np.minimum(b, 0).sum(axis=0)).max())


@dataclass
class Projection:
    name: str
    a: np.ndarray
    b: np.ndarray
    z: int
    expected: np.ndarray | None
    mask: np.ndarray | None

    @classmethod
    def read(cls, data):
        a, b, z, w = (data[k] for k in ("a", "b", "a_zero", "b_zero"))
        if a.dtype != np.uint8 or b.dtype != np.int8 or a.ndim < 2 or b.ndim != 2:
            raise ValueError("expected a: uint8[...,K], b: int8[K,N]")
        k, n = b.shape
        if not a.size or not b.size or a.shape[-1] != k or k % 2:
            raise ValueError("need positive dimensions and matching even K")
        m = a.size // k
        if max(a.size, b.size, m * n) > 2**24:
            raise ValueError("profile limited to 2^24 elements per matrix")
        if z.dtype != np.uint8 or z.shape != ():
            raise ValueError("a_zero must be a scalar uint8")
        if w.dtype != np.int8 or w.shape not in ((), (n,)) or np.any(w):
            raise ValueError("b_zero must be zero int8, scalar or [N]")
        if 255 * peak_weight(b) > 2**24:
            raise ValueError("column outside accumulator profile")
        expected, mask = data.get("expected"), data.get("attention_mask")
        if expected is not None:
            if expected.dtype != np.int32 or expected.shape != (*a.shape[:-1], n):
                raise ValueError("expected must be int32[...,N] matching a")
            expected = expected.reshape(m, n)
        if mask is not None:
            if mask.shape != a.shape[:-1] or not np.isin(mask, [0, 1]).all():
                raise ValueError("invalid binary attention_mask")
            mask = mask.reshape(m).astype(bool)
        return cls(str(data.get("node", "input")), a.reshape(m, k), b, int(z), expected, mask)

    def write(self, path: Path):
        m, k = self.a.shape
        with path.open("wb") as f:
            np.array([m, k, self.b.shape[1], self.z], dtype="<u4").tofile(f)
            self.a.tofile(f)
            self.b.tofile(f)


def demo():
    """Opposite signs, the exact threshold and both saturation directions."""
    a = np.zeros((8, 64), dtype=np.uint8)
    b = np.zeros((64, 32), dtype=np.int8)
    a[:, :4] = [[255, 255, 255, 255], [255, 0, 0, 0], [0, 255, 0, 0],
                [129, 129, 0, 0], [0, 0, 0, 0], [134, 132, 136, 255],
                [128, 128, 128, 128], [136, 136, 136, 136]]
    b[:4, :8] = np.array([
        [127, 127, 0, 0], [-128, -128, 0, 0],
        [127, 1, 0, 0], [-128, 0, 0, 0], [127, -128, 0, 0],
        [127, 2, 0, 0], [-128, -1, 0, 0], [-31, 17, -26, -127]
    ], dtype=np.int8).T
    return Projection.read(dict(node="demo", a=a, b=b, a_zero=np.uint8(136),
                                b_zero=np.int8(0)))


def projections(model: Path | None, inputs: Path | None):
    if model is None:
        if inputs is None:
            yield demo()
        else:
            with np.load(inputs, allow_pickle=False) as data:
                yield Projection.read(data)
        return

    import onnx
    import onnxruntime as ort

    blob = model.read_bytes()
    if sha256(blob).hexdigest() != MODEL_SHA:
        raise ValueError("expected the pinned MiniLM avx512_vnni ONNX file")
    graph = onnx.load_model_from_string(blob)
    weights = {t.name: onnx.numpy_helper.to_array(t) for t in graph.graph.initializer}
    nodes = [v for v in graph.graph.node
             if v.op_type == "MatMulInteger" and v.input[1] in weights]
    if len(nodes) != 36:
        raise ValueError("expected 36 constant MatMulInteger nodes")
    # Expose the actual raw activations, dynamic zero points and i32 outputs.
    # Shared Q/K/V sources appear as graph outputs only once.
    extra = {}
    for node in nodes:
        extra[node.input[0]] = onnx.TensorProto.UINT8
        extra[node.input[2]] = onnx.TensorProto.UINT8
        extra[node.output[0]] = onnx.TensorProto.INT32
    graph.graph.output.extend(onnx.helper.make_tensor_value_info(name, dtype, None)
                              for name, dtype in extra.items())
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    session = ort.InferenceSession(graph.SerializeToString(), opts,
                                   providers=["CPUExecutionProvider"])
    with np.load(inputs, allow_pickle=False) as data:
        feed = {v.name: data[v.name][:16] for v in session.get_inputs()}
    if any(x.shape != (16, 64) or x.dtype != np.int64 for x in feed.values()):
        raise ValueError("model mode needs int64 model inputs with 16 rows of 64 tokens")
    values = dict(zip(extra, session.run(list(extra), feed), strict=True))
    for node in nodes:
        a, b, z, w = node.input
        yield Projection.read(dict(node=node.name, a=values[a], b=weights[b],
                                   a_zero=values[z], b_zero=weights[w],
                                   expected=values[node.output[0]],
                                   attention_mask=feed["attention_mask"]))


@dataclass
class Oracle:
    exact: np.ndarray
    paired: np.ndarray
    primary: np.ndarray
    unsafe: int
    saturated: int


def pair_starts(k):
    """Even K on oneDNN v3.15 sequential AVX2. See Blocking.lean.

    In the two-odd-tile case leave the last byte of each tile unpaired.
    The second part starts on an odd global index.
    """
    if 256 < k < 768 and k % 4 == 2:
        return np.concatenate([np.arange(0, k // 2 - 1, 2), np.arange(k // 2, k - 1, 2)])
    return np.arange(0, k, 2)


def oracle(case: Projection) -> Oracle:
    """Exact centered i64 GEMM plus the lost amount in each saturated i16 word."""
    a, b = case.a.astype(np.int64), np.asfortranarray(case.b, dtype=np.int64)
    exact = (a - case.z) @ b
    if case.expected is not None:
        np.testing.assert_array_equal(case.expected, exact, err_msg="recorded vs i64")
    paired = exact.copy()
    primary = exact.copy()
    # Bound both extrema over all u8 activations independently of C++'s
    # abs(left + right) test. Safe pairs contribute zero clipping error.
    pos = np.maximum(b, 0)
    neg = np.minimum(b, 0)
    starts = pair_starts(len(b))
    i, n = np.nonzero((255 * (pos[starts] + pos[starts+1]) > 32767)
                      | (255 * (neg[starts] + neg[starts+1]) < -32768))
    saturated = 0
    # Avoid materializing M x K x N. Different K pairs may affect one output.
    batch = max(1, 2**20 // len(a))
    for start in range(0, len(i), batch):
        k = starts[i[start:start + batch]]
        col = n[start:start + batch]
        left, right = b[k, col], b[k + 1, col]
        p = a[:, k] * left + a[:, k + 1] * right
        row, idx = np.nonzero((p < -32768) | (p > 32767))
        saturated += len(row)
        raw = p[row, idx]
        np.add.at(paired, (row, col[idx]), np.clip(raw, -32768, 32767) - raw)
        residual = left + right - 128 * np.sign(left)
        np.subtract.at(primary.T, col, ((a[:, k + 1] - case.z) * residual).T)
    return Oracle(exact, paired, primary, len(i), saturated)


def domain_counts():
    """Independent count without iterating through 2^32 dots.

    Only same-sign nonzero weights can clip. For fixed x, |b| and |c|, solve
    x*|b| + y*|c| > limit for the smallest unsigned y and count up to 255.
    """
    unsafe = 0
    clipped = []
    for max_weight, limit in ((128, 32768), (127, 32767)):
        w = np.arange(1, max_weight + 1, dtype=np.int32)
        unsafe += np.count_nonzero(255 * (w[:, None] + w) > limit)
        left = np.arange(256, dtype=np.int32)[:, None] * w
        first = (limit - left[:, :, None]) // w + 1
        clipped.append(int(np.maximum(0, 256 - first).sum()))
    return unsafe, *clipped
