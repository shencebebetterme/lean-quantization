"""Execute one real oneDNN path for the Qwen2.5 zero-row interventions."""

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import onnx
from onnx import numpy_helper as nh

from arc_capture import projection
from check import require
from deploy import SHAPES, feed, session, write_json
from fold import DOMAIN
from solo_replay import CONTROLS, SAMPLES

NAME = "/model/layers.3/mlp/down_proj/MatMul_quant"
K, N, COLUMN, START = 4864, 896, 62, 2246


def target(model):
    (index, node), = [(i, n) for i, n in enumerate(model.graph.node) if n.name == NAME]
    init = {w.name: w for w in model.graph.initializer}
    w = init[node.input[1]]
    require(tuple(w.dims) == (K, N) and nh.to_array(w).dtype == np.int8
            and np.all(nh.to_array(init[node.input[3]]) == 0), "unexpected projection")
    return index, node, w


def direct_weight(path):
    model = onnx.load(path)
    _, node, w = target(model)
    tensors = {t.name: t for t in model.graph.initializer}
    profile = Counter(tuple(tensors[n.input[1]].dims) for n in model.graph.node
                      if n.domain == DOMAIN and n.op_type == "PairDnnl")
    require(profile == SHAPES and node.output[0] == "solo.raw", "wrong oneDNN cover")
    b = nh.to_array(w).copy()
    risk = np.argwhere(np.abs(b[0::2].astype("<i2")+b[1::2]) > 128)
    require(risk.tolist() == [[START//2, COLUMN]] and b[START:START+2, COLUMN].tolist() == [-7, -127],
            "wrong weight pair")
    return b


def one_case(runtime, prompt, b, mode, path):
    """Measure all zero rows in both orders. Check the entire exposed i32 tensor each time."""
    x = feed(prompt)
    delta = np.zeros((1, len(prompt), N), dtype="<i4")
    x["solo.correction"] = delta
    names = ["logits", *(o.name for o in runtime.get_outputs()[-4:])]

    def request():
        scores, y, changed, a, z = runtime.run(names, x)
        require(z.dtype == np.uint8 and z.shape == () and a.shape == (1, len(prompt), K)
                and y.shape == changed.shape == delta.shape and changed.dtype == y.dtype == np.int32
                and np.array_equal(changed, y + delta), "wrong activation or modified integer")
        last = scores[0, -1].copy()
        require(last.dtype == np.float32 and last.shape == (151936,) and np.all(np.isfinite(last)),
                "invalid logits")
        return last, y, a, int(z)

    first, raw, act, z = request()
    zeros = np.flatnonzero((act[0] == z).all(axis=1)).tolist()
    defect = -32768 + 134*z
    require(zeros and z in (252, 253), "unexpected centered-zero coordinates")
    if mode == "avx2":
        stats, _ = projection(act[0], z, b, raw[0])
        require(stats["potential"] == 1 and np.all(raw[0, zeros, COLUMN] == defect)
                and np.count_nonzero(raw[0, zeros]) == len(zeros), "unexpected centered-zero result")
        correction = -defect
    else:
        exact = np.einsum("ik,jk->ij", act[0].astype("<i4")-z, np.ascontiguousarray(b.T, "<i4"),
                          dtype="<i4", optimize=False)
        require(np.array_equal(raw[0], exact) and not np.any(raw[0, zeros]), "inexact native dots")
        stats = dict(cells=raw.size, changed=0)
        correction = defect
    np.savez(path, activation=act, projection=raw)
    measured = {-1: first}
    for r in (*zeros, *zeros[::-1], -1):
        delta.fill(0)
        if r != -1:
            delta[0, r, COLUMN] = correction
        logits, observed, a, zp = request()
        require(zp == z and np.array_equal(a, act) and np.array_equal(observed, raw),
                "the upstream computation changed")
        require(measured.setdefault(r, logits).tobytes() == logits.tobytes(), "repeat differs")
    info = dict(z=z, correction=correction, zeros=zeros, projection=stats, activation_sha256=sha256(act).hexdigest(),
                projection_sha256=sha256(raw).hexdigest(), weight_sha256=sha256(b[:, COLUMN].tobytes()).hexdigest(),
                zero_row_sha256=sha256(bytes([z])*K).hexdigest())
    return info, measured


def capture(mode, root, plugin):
    prompts = json.loads((root / "prompts.json").read_text())
    controls = CONTROLS if mode == "avx2" else (*CONTROLS, "recode")
    info, lengths, rows = {}, [], []
    for key in controls:
        runtime = session(root / f"{key}.onnx", 4, None if key == "recode" else plugin, False)
        for sample in SAMPLES:
            ids = prompts[str(sample)]
            scores = runtime.run(["logits"], feed(ids))[0][0, -1].copy()
            require(scores.dtype == np.float32 and scores.shape == (151936,) and np.all(np.isfinite(scores)),
                    "invalid control logits")
            rows.append((sample, key, scores))
            if key != "recode":
                lengths.append(len(ids))
        del runtime
    b = direct_weight(root / "solo.onnx")
    runtime = session(root / "solo.onnx", 4, plugin, False)
    for sample in SAMPLES:
        ids = prompts[str(sample)]
        diag, mapping = one_case(runtime, ids, b, mode, root / f"{mode}-{sample}.npz")
        info[str(sample)] = diag
        for row, logits in mapping.items():
            rows.append((sample, str(row), logits))
        lengths.extend([len(ids)]*(2*len(mapping)))
    del runtime
    data = np.stack([s for _, _, s in rows]).astype("<f4", copy=False)
    data.tofile(root / f"{mode}.f32")
    write_json(root / f"{mode}.json", dict(cases=info, lengths=lengths, rows=[(i, k) for i, k, _ in rows],
                                          final_logits_sha256=sha256(data).hexdigest()))


if __name__ == "__main__":
    capture(sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]))
