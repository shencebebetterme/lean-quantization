"""MiniLM embeddings and a fixed nearest-centroid classifier on the public BANKING77 split."""
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import time

import numpy as np
import onnx
import onnxruntime as ort
import pyarrow as pa
import pyarrow.parquet as pq
from tokenizers import Tokenizer

from assets import MODEL, write_json
from lower import projections, validate

BATCH = 16
LENGTH = 64
LABELS = 77
WIDTH = 384


def environments():
    cpu = Path("/proc/cpuinfo")
    text = cpu.read_text().split("\n\n")[0] if cpu.is_file() else ""
    model = next((s.split(":", 1)[1].strip() for s in text.splitlines()
                  if s.startswith("model name")), None)
    return dict(python=platform.python_version(), arch=platform.machine(), cpu=model,
                cpu_flags={flag: flag in text.split() for flag in
                           ("avx2", "avx512f", "avx512_vnni", "avx_vnni")},
                numpy=np.__version__, onnx=onnx.__version__, onnxruntime=ort.__version__,
                onednn_isa=os.environ.get("ONEDNN_MAX_CPU_ISA"))


def session(model, threads=3, plugin=None, optimized=False, *, disable=(), snapshot=None):
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    options.graph_optimization_level = (ort.GraphOptimizationLevel.ORT_ENABLE_ALL if optimized
                                        else ort.GraphOptimizationLevel.ORT_DISABLE_ALL)
    if plugin is not None:
        options.register_custom_ops_library(str(plugin.resolve()))
    if snapshot is not None:
        options.optimized_model_filepath = str(snapshot)
    extras = {"disabled_optimizers": set(disable)} if disable else {}
    return ort.InferenceSession(model if isinstance(model, bytes) else str(model),
                                sess_options=options, providers=["CPUExecutionProvider"], **extras)


def inputs(cache, split="test"):
    tokenizer = Tokenizer.from_file(str(cache / "mini/tokenizer.json"))
    tokenizer.enable_padding(length=LENGTH, pad_id=0, pad_token="[PAD]")
    tokenizer.enable_truncation(max_length=LENGTH)
    table = pq.read_table(cache / f"bank/data/{split}-00000-of-00001.parquet")
    label_info = json.loads(table.schema.metadata[b"huggingface"])["info"]["features"]["label"]
    labels = table["label"].to_numpy()
    validate(len(label_info["names"]) == LABELS and np.unique(labels).tolist() == list(range(LABELS)),
             "expected all 77 classes")
    enc = tokenizer.encode_batch(table["text"].to_pylist())
    ids = np.array([e.ids for e in enc], np.int64)
    mask = np.array([e.attention_mask for e in enc], np.int64)
    result = dict(input_ids=ids, attention_mask=mask, token_type_ids=np.zeros_like(ids))
    return result, labels, label_info["names"], sum(bool(e.overflowing) for e in enc)


def batch(x, i, size=BATCH):
    """Always retain the same batch context. Last batch repeats the last real input."""
    count = len(x["input_ids"])
    return {k: v[np.minimum(np.arange(i, i+size), count-1)] for k, v in x.items()}


def normalize(x):
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    validate(np.all(np.isfinite(norm)) and np.all(norm > 0), "invalid embedding norm")
    return x / norm


def embeddings(y, mask):
    # f32 hidden × i64 mask promotes to f64. Pooling and cosine are f64.
    return normalize((y * mask[:, :, None]).sum(1) / mask.sum(1)[:, None])


def centers(e, labels):
    return normalize(np.stack([e[labels == i].mean(0) for i in range(LABELS)]))


def bytes_hash(a):
    return sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def capture(cache, out, threads):
    x, labels, names, truncated = inputs(cache)
    validate(len(labels) == 3080, "unexpected test split")
    ids = batch(x, 0)
    model = onnx.load(cache / MODEL)
    w, groups = projections(model)
    node = model.graph.node[next(iter(groups.values()))[0]]
    a, b, az, bz = node.input
    tensors = [a, az, node.output[0]]
    for name, ty in zip(tensors, (2, 2, 6)):
        model.graph.output.append(onnx.helper.make_tensor_value_info(name, ty, None))
    act, zp, actual = session(model.SerializeToString(), threads).run(tensors, ids)
    exact = (act.astype(np.int32) - int(zp)) @ w[b].astype(np.int32)
    np.savez(out / "ids.npz", **ids)
    np.savez(out / "test.npz", **x)
    np.savez(out / "sample.npz", a=act, b=w[b], a_zero=zp, b_zero=w[bz],
             expected=exact, node=node.name)
    write_json(out / "classes.json", names)
    report = dict(rows=len(labels), truncated=truncated,
                  inputs_sha256={k: bytes_hash(v) for k, v in x.items()},
                  first_layer=dict(node=node.name, zero_point=int(zp),
                                   reference_sha256=bytes_hash(exact),
                                   stock_sha256=bytes_hash(actual),
                                   stock_differences=int(np.count_nonzero(actual != exact))))
    write_json(out / "capture.json", report)
    return report


def forward(run, x, *, save_hidden=None):
    count = len(x["input_ids"])
    flat = sha256()
    hashes, pooled, elapsed = [], [], []
    for i in range(0, count, BATCH):
        data = batch(x, i)
        start = time.perf_counter()
        y = run(data)
        elapsed.append(time.perf_counter() - start)
        validate(y.dtype == np.float32 and y.shape == (BATCH, LENGTH, WIDTH), "wrong hidden output")
        raw = y.tobytes()
        if save_hidden is not None:
            # All hidden hashes include the padded tail. The head reads real rows only.
            save_hidden.write(y[:count-i].astype("<f4", copy=False).tobytes())
        flat.update(raw)
        hashes.append(sha256(raw).hexdigest())
        pooled.append(embeddings(y, data["attention_mask"])[:count-i])
    e = np.concatenate(pooled)
    return e, dict(rows=count, batches=len(hashes), padded_rows=BATCH*len(hashes)-count,
                   hidden_sha256=flat.hexdigest(), batch_sha256=hashes,
                   vectors_sha256=bytes_hash(e), inference_seconds=sum(elapsed))


def compare(e, reference, centroids, labels, names):
    scores = e @ centroids.T
    baseline = reference @ centroids.T
    pred = scores.argmax(1)
    expected = baseline.argmax(1)
    changed = pred != expected
    correct = pred == labels
    original = expected == labels
    cos = np.sum(reference * e, axis=1)
    data = dict(correct=int(correct.sum()), accuracy=float(correct.mean()),
                flips=int(changed.sum()), lost=int((original & ~correct).sum()),
                gained=int((~original & correct).sum()),
                changed_wrong=int((changed & ~original & ~correct).sum()),
                changed_vectors=int(np.any(reference != e, axis=1).sum()),
                cosine_min=float(cos.min()), cosine_mean=float(cos.mean()),
                prediction_sha256=bytes_hash(pred.astype("i1")))
    data["changes"] = [
        dict(sample_id=i, label=names[labels[i]], before=names[expected[i]], after=names[pred[i]],
             before_gap=float(baseline[i, expected[i]] - baseline[i, pred[i]]),
             after_gap=float(scores[i, pred[i]] - scores[i, expected[i]]),
             cosine=float(cos[i]))
        for i in np.flatnonzero(changed).tolist()
    ]
    return data, pred


def save_predictions(out, key, pred, labels, permute=False):
    """Different physical row orders and integer widths exercise the downstream ID proof."""
    order = np.arange(len(pred), dtype=np.int64)
    if permute:
        order = np.random.default_rng(77).permutation(order)
    cols = {"sample_id": order, "label": labels[order].astype("i1"),
            "prediction": pred[order].astype("i4" if permute else "i1")}
    pq.write_table(pa.table(cols), out / f"{key}.parquet", row_group_size=128, compression="zstd")


def runner(path, threads=3, plugin=None, optimized=False):
    s = session(path, threads, plugin, optimized)
    return lambda data: s.run(None, data)[0]
