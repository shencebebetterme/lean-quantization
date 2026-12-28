"""Byte-pinned classifier, tokenizer and entire labeled SST-2 validation split."""
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import tempfile
from urllib.request import urlopen

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
# Prefer the local run.py. The shared AVX2 directory also has a run.py.
sys.path.insert(1, str(HERE.parent / "avx2"))
from assets import digest, fetch, write_json
from lower import validate

PINS = json.loads((HERE / "assets.json").read_text(encoding="utf-8"))
MODEL = "distil/onnx/model.onnx"
DATA = "sst/sst2/validation-00000-of-00001.parquet"
N = 872
LENGTH = 64
BATCH = 8


def acquire(cache, *, offline=False, data_only=False):
    """Fetch data only for replay. Never trust an existing cache entry by name."""
    for key, spec in PINS.items():
        if data_only and key != DATA:
            continue
        path = cache / key
        if path.exists():
            validate(path.stat().st_size == spec["bytes"] and digest(path) == spec["sha256"],
                     f"cached file mismatch for {path}")
            continue
        if offline:
            raise FileNotFoundError(f"offline input required at {path}")
        path.parent.mkdir(parents=True, exist_ok=True)
        for attempt in range(3):
            try:
                with urlopen(spec["url"], timeout=180) as src:
                    data = src.read(spec["bytes"] + 1)
                validate(len(data) == spec["bytes"] and sha256(data).hexdigest() == spec["sha256"],
                         f"unexpected download for {key}")
                with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
                    f.write(data)
                os.replace(f.name, path)
                break
            except OSError:
                if attempt == 2:
                    raise
    if not data_only:
        fetch(cache, {"build"}, offline=offline)


def table(cache):
    import pyarrow.parquet as pq

    t = pq.read_table(cache / DATA)
    features = json.loads(t.schema.metadata[b"huggingface"])["info"]["features"]
    validate(features["label"]["names"] == ["negative", "positive"], "unexpected class order")
    validate(np.array_equal(t["idx"].to_numpy(), np.arange(N)), "unexpected sample IDs")
    y = t["label"].to_numpy()
    validate(np.bincount(y).tolist() == [428, 444], "unexpected labels")
    return t, y.astype("u1")


def inputs(cache):
    from tokenizers import Tokenizer

    folder = cache / "distil/onnx"
    cfg = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    validate(cfg["id2label"] == {"0": "NEGATIVE", "1": "POSITIVE"} and cfg["pad_token_id"] == 0,
             "model class order or padding differs")
    tok = Tokenizer.from_file(str(folder / "tokenizer.json"))
    tok.no_truncation()
    tok.enable_padding(length=LENGTH, pad_id=0, pad_token="[PAD]", direction="right")
    t, y = table(cache)
    enc = tok.encode_batch(t["sentence"].to_pylist(), add_special_tokens=True)
    validate(all(len(e.ids) == LENGTH and not e.overflowing for e in enc), "bad input length")
    x = dict(input_ids=np.array([e.ids for e in enc], dtype="<i8"),
             attention_mask=np.array([e.attention_mask for e in enc], dtype="<i8"))
    return x, y


def schedules():
    """Keep fixed token lengths. IDs are restored after each complete sweep."""
    ids = np.arange(N, dtype="<i8")
    return {
        "ordered": ids.reshape(-1, BATCH),
        "reversed": ids.reshape(-1, BATCH)[:, ::-1],
        "shuffled": np.random.default_rng(42).permutation(ids).reshape(-1, BATCH),
        "single": ids.reshape(-1, 1),
    }
