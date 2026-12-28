"""Run one Qwen graph in its own ORT process and export the raw FP32 outputs."""

import argparse
import json
from pathlib import Path

import numpy as np

from replay import session

LAYERS, HEADS, WIDTH, VOCAB = 24, 2, 64, 151936
BUDGET, EOS = 16, {151643, 151645}
NAMES = [f"{layer}.{part}" for layer in range(LAYERS) for part in ("key", "value")]


def step(s, ids, past, dest, *, taps=False):
    n = past[0].shape[2]
    length = n + len(ids)
    feeds = dict(input_ids=np.array([ids], dtype="<i8"),
                 attention_mask=np.ones((1, length), dtype="<i8"),
                 position_ids=np.arange(n, length, dtype="<i8")[None, :])
    feeds.update({f"past_key_values.{name}": value for name, value in zip(NAMES, past, strict=True)})
    values = s.run(None, feeds)
    logits, present = values[0], values[1:1 + len(NAMES)]
    if logits.shape != (1, len(ids), VOCAB) or logits.dtype != np.float32:
        raise ValueError("bad logits layout")
    if len(present) != 2 * LAYERS or any(
            a.shape != (1, HEADS, length, WIDTH) or a.dtype != np.float32 for a in present):
        raise ValueError("bad KV layout")
    logits.tofile(dest.with_suffix(".logits"))
    with dest.with_suffix(".kv").open("wb") as stream:
        for a in present:
            a.tofile(stream)
    if taps:
        np.savez(dest.with_suffix(".npz"), *values[1 + len(NAMES):])
    return int(logits[0, -1].argmax()), present


def empty():
    return [np.empty((1, HEADS, 0, WIDTH), dtype="<f4") for _ in NAMES]


def run(model, inputs, out, library=None, prefill=None, taps=False,
        enable_all=False, save_optimized=None):
    s = session(model, library, threads=4, enable_all=enable_all, save_optimized=save_optimized)
    outputs = [v.name for v in s.get_outputs()]
    expected = ["logits", *(f"present.{k}" for k in NAMES)]
    if outputs[:len(expected)] != expected or len(outputs) != len(expected) + (360 if taps else 0):
        raise ValueError("unexpected Qwen output order")
    data = json.loads(inputs.read_text(encoding="utf-8"))
    ids = data["prompt"]
    tokens, past = [], empty()
    if prefill:
        # Hold the 26-token prefill fixed and change only the one-token decoder.
        prefix = np.fromfile(prefill / "0.kv", dtype="<f4")
        past = list(prefix.reshape(2 * LAYERS, 1, HEADS, len(ids), WIDTH))
        tokens = [json.loads((prefill / "tokens.json").read_text(encoding="utf-8"))[0]]
        ids = tokens.copy()
    out.mkdir()
    for i in range(len(tokens), BUDGET):
        chosen, past = step(s, ids, past, out / str(i), taps=taps)
        tokens.append(chosen)
        if chosen in EOS:
            break
        ids = [chosen]
    (out / "tokens.json").write_text(json.dumps(tokens), encoding="utf-8")
    print(out.name, tokens, flush=True)
    if not prefill and "wiki" in data:
        step(s, data["wiki"][:-1], empty(), out / "wiki")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--library", type=Path)
    parser.add_argument("--prefill", type=Path)
    parser.add_argument("--taps", action="store_true", help="capture diagnostic projection outputs")
    parser.add_argument("--enable-all", action="store_true", help="retain ORT's default optimizations")
    parser.add_argument("--save-optimized", type=Path, help="save the ORT_ENABLE_ALL graph for inspection")
    run(**vars(parser.parse_args()))
