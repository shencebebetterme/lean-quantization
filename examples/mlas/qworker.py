"""Run one Qwen graph in its own ORT process and export the raw FP32 outputs."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from replay import session

VOCAB = 151936
BUDGET, EOS = 16, {151643, 151645}


@dataclass(frozen=True)
class Layout:
    layers: int
    heads: int
    width: int

    @property
    def names(self):
        return [f"{layer}.{part}" for layer in range(self.layers) for part in ("key", "value")]

    @property
    def projections(self):
        return 7 * self.layers

    @property
    def taps(self):
        # Seven integer outputs, four activation tensors and four zero points per layer.
        return 15 * self.layers

    def cache_shape(self, length):
        return (2 * self.layers, 1, self.heads, length, self.width)


QWEN25 = Layout(24, 2, 64)
QWEN3 = Layout(28, 8, 128)
LAYOUTS = {"qwen25": QWEN25, "qwen3": QWEN3}


def step(s, ids, past, dest, layout, *, taps=False):
    n = past[0].shape[2]
    length = n + len(ids)
    feeds = dict(input_ids=np.array([ids], dtype="<i8"),
                 attention_mask=np.ones((1, length), dtype="<i8"),
                 position_ids=np.arange(n, length, dtype="<i8")[None, :])
    names = layout.names
    feeds.update({f"past_key_values.{name}": value for name, value in zip(names, past, strict=True)})
    values = s.run(None, feeds)
    logits, present = values[0], values[1:1 + len(names)]
    if logits.shape != (1, len(ids), VOCAB) or logits.dtype != np.float32:
        raise ValueError("bad logits layout")
    if len(present) != len(names) or any(
            a.shape != layout.cache_shape(length)[1:] or a.dtype != np.float32 for a in present):
        raise ValueError("bad KV layout")
    logits.tofile(dest.with_suffix(".logits"))
    with dest.with_suffix(".kv").open("wb") as stream:
        for a in present:
            a.tofile(stream)
    if taps:
        np.savez(dest.with_suffix(".npz"), *values[1 + len(names):])
    return int(logits[0, -1].argmax()), present


def empty(layout):
    return [np.empty(layout.cache_shape(0)[1:], dtype="<f4") for _ in layout.names]


def run(model, inputs, out, family="qwen25", library=None, prefill=None, taps=False,
        enable_all=False, save_optimized=None):
    layout = LAYOUTS[family]
    s = session(model, library, threads=4, enable_all=enable_all, save_optimized=save_optimized)
    outputs = [v.name for v in s.get_outputs()]
    expected = ["logits", *(f"present.{k}" for k in layout.names)]
    if outputs[:len(expected)] != expected or len(outputs) != len(expected) + (layout.taps if taps else 0):
        raise ValueError("unexpected Qwen output order")
    if taps and outputs[len(expected):] != sorted(outputs[len(expected):]):
        raise ValueError("diagnostic tensors reordered")
    data = json.loads(inputs.read_text(encoding="utf-8"))
    ids = data["prompt"]
    tokens, past = [], empty(layout)
    if prefill:
        # Hold the prefill fixed and change only the one-token decoder.
        prefix = np.fromfile(prefill / "0.kv", dtype="<f4")
        past = list(prefix.reshape(layout.cache_shape(len(ids))))
        tokens = [json.loads((prefill / "tokens.json").read_text(encoding="utf-8"))[0]]
        ids = tokens.copy()
    out.mkdir()
    for i in range(len(tokens), BUDGET):
        chosen, past = step(s, ids, past, out / str(i), layout, taps=taps)
        tokens.append(chosen)
        if chosen in EOS:
            break
        ids = [chosen]
    (out / "tokens.json").write_text(json.dumps(tokens), encoding="utf-8")
    print(out.name, tokens, flush=True)
    if not prefill and "wiki" in data:
        step(s, data["wiki"][:-1], empty(layout), out / "wiki", layout)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--family", choices=LAYOUTS, default="qwen25")
    parser.add_argument("--library", type=Path)
    parser.add_argument("--prefill", type=Path)
    parser.add_argument("--taps", action="store_true", help="capture diagnostic projection outputs")
    parser.add_argument("--enable-all", action="store_true", help="retain ORT's default optimizations")
    parser.add_argument("--save-optimized", type=Path, help="save the ORT_ENABLE_ALL graph for inspection")
    run(**vars(parser.parse_args()))
