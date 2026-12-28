"""Ordered single-utterance Whisper decoding with a fixed cross-attention cache."""
from common import (BUDGET, EOS, PARTS, ROOT, START, VOCAB, fingerprint, validate)
from dataclasses import dataclass
from hashlib import sha256
import json
import subprocess
import tempfile

import numpy as np
import onnxruntime as ort

CONTROL = ("raw", "split", "dnnl")
DEFAULT = ("fp32", "signed", "recode", "raw", "split")
MIN_SCORE = np.finfo(np.float32).min


def session(path, library=None, *, cached=False):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1 if cached else 3
    opts.inter_op_num_threads = 1
    opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    if library is not None:
        opts.register_custom_ops_library(str(library))
    return ort.InferenceSession(path if isinstance(path, bytes) else str(path),
                                sess_options=opts, providers=["CPUExecutionProvider"])


def sessions(cache, out, key):
    validate(key in (*DEFAULT, "dnnl"), "unknown graph family")
    return [session(cache / f"onnx/{part}_model.onnx" if key == "fp32" else
                    out / f"{part}.{key}.onnx", out / "kernel.so" if key in CONTROL else None,
                    cached=part == PARTS[-1]) for part in PARTS]


def features_to_hidden(encoder, features):
    hidden, = encoder.run(["last_hidden_state"], {"input_features": features})
    validate(hidden.shape == (1, 1500, 384) and hidden.dtype == np.float32
             and np.isfinite(hidden).all(), "invalid 1,500-frame encoder output")
    return hidden


def check_rows(rows, tokens):
    """Pass all masked logits to the native Lean checker via a pipe, retaining no raw score file."""
    validate(rows.shape == (len(tokens), VOCAB) and rows.dtype == np.dtype("<f4"),
             "invalid score dimensions")
    raw = rows.tobytes()
    with tempfile.NamedTemporaryFile() as ids:
        ids.write(np.asarray(tokens, dtype="<i4").tobytes())
        ids.flush()
        cmd = [ROOT / ".lake/build/bin/qgreedy", "--rows", "/dev/stdin", ids.name, str(VOCAB)]
        p = subprocess.run(cmd, input=raw, stdout=subprocess.PIPE, timeout=60)
    validate(p.returncode == 0, "Lean rejected the greedy decisions")
    result = json.loads(p.stdout)
    validate(result["rows"] == len(tokens) and result["vocab"] == VOCAB and result["accepted"],
             "checker skipped a vocabulary row")
    return sha256(raw).hexdigest()


def masked(raw, mask):
    validate(raw.shape == (VOCAB,) and raw.dtype == np.float32 and
             np.isfinite(raw).all() and raw.min() > MIN_SCORE, "non-finite or sentinel input")
    row = raw.copy()
    row[mask] = MIN_SCORE
    return row


SELF = tuple(f"past_key_values.{i}.decoder.{k}" for i in range(4) for k in ("key", "value"))
CROSS = tuple(f"past_key_values.{i}.encoder.{k}" for i in range(4) for k in ("key", "value"))


def decode_stage(run, ids, *, state=None, hidden=None):
    feed = {"input_ids": np.asarray([ids], dtype="<i8")}
    if state is None:
        validate(ids == START and hidden is not None, "expected two-token prompt")
        feed["encoder_hidden_states"] = hidden
    else:
        validate(len(ids) == 1 and hidden is None and set(state) == set(CROSS + SELF),
                 "bad continuation inputs")
        feed.update(state)
    raw, *values = run.run(None, feed)
    metadata = run.get_outputs()
    validate(metadata[0].name == "logits" and raw.shape == (1, len(ids), VOCAB),
             "wrong vocabulary shape")
    names = [p.name.replace("present.", "past_key_values.") for p in metadata[1:]]
    updates = dict(zip(names, values, strict=True))
    expected = (*SELF, *CROSS) if state is None else SELF
    validate(len(updates) == len(names) and set(updates) == set(expected),
             "cache inputs or outputs changed")
    return raw[0, -1].copy(), updates


def cache_digest(cache, names):
    h = sha256()
    for k in names:
        h.update(cache[k].tobytes())
    return h.hexdigest()


@dataclass
class Trace:
    tokens: list
    words: list
    logits: np.ndarray
    hashes: dict


def decode(hidden, prompt, step, masks, tokenizer, normalize):
    row, state = decode_stage(prompt, START, hidden=hidden)
    return complete(row, state, step, masks, tokenizer, normalize)


def complete(row, initial, step, masks, tokenizer, normalize):
    """Start at the prompt logits. Continuations update only a local mapping of self K/V."""
    state = initial.copy()
    validate(all(state[k].shape == (1, 6, 1500, 64) for k in CROSS)
             and all(state[k].shape == (1, 6, 2, 64) for k in SELF), "unexpected prompt cache")
    cross = cache_digest(state, CROSS)
    trajectory = sha256()
    raw, visible, tokens = [], [], []
    for t in range(BUDGET):
        if t:
            row, updated = decode_stage(step, tokens[-1:], state=state)
            state.update(updated)
        for key in SELF:
            v = state[key]
            validate(v.shape == (1, 6, 2+t, 64), "self cache did not grow by one")
            trajectory.update(v.tobytes())
        raw.append(row)
        scores = masked(row, masks[int(t > 0)])
        visible.append(scores)
        token = int(scores.argmax())
        tokens.append(token)
        if token == EOS:
            break
    validate(cache_digest(state, CROSS) == cross, "mutated cross-attention cache")
    logits = np.stack(raw)
    hashes = dict(raw=fingerprint(logits), masked=check_rows(np.stack(visible), tokens),
                  tokens=fingerprint(np.asarray(tokens, dtype="<u4")), cross=cross,
                  history=trajectory.hexdigest())
    words = normalize(tokenizer.decode(tokens, skip_special_tokens=True)).split()
    return Trace(tokens, words, logits, hashes)
