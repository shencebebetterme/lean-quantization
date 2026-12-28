"""Run each ARC prompt independently and save its entire final FP32 row."""

import argparse
import json
from pathlib import Path

import numpy as np

from qworker import LAYOUTS, VOCAB, empty
from replay import session


def inputs(family, ids):
    layout = LAYOUTS[family]
    past = {f"past_key_values.{name}": value
            for name, value in zip(layout.names, empty(layout), strict=True)}
    return dict(past, input_ids=np.array([ids], np.int64),
                attention_mask=np.ones((1, len(ids)), np.int64),
                position_ids=np.arange(len(ids), dtype="i8")[None, :])


def run(model, prompts, out, family, optimized=False, library=None, taps=None):
    runtime = session(model, library, threads=4, enable_all=optimized)
    rows = json.loads(prompts.read_text(encoding="utf-8"))
    if taps and (len(rows) != 1 or optimized or library):
        raise ValueError("diagnostics expect one unoptimized prompt without a plugin")
    extra = [v.name for v in runtime.get_outputs()[-3:]] if taps else []
    with out.open("xb") as stream:
        for row, ids in enumerate(rows):
            feeds = inputs(family, ids)
            logits, *measurements = runtime.run(["logits", *extra], feeds)
            if logits.dtype != np.dtype("<f4") or logits.shape != (1, len(ids), VOCAB):
                raise ValueError("unexpected ARC logit tensor")
            logits[0, -1].tofile(stream)
            if taps:
                np.savez(taps, *measurements)
            del logits
            if (row + 1) % 4 == 0:
                print(out.stem, row + 1, "of", len(rows), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("prompts", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("family", choices=LAYOUTS)
    parser.add_argument("--optimized", action="store_true")
    parser.add_argument("--library", type=Path)
    parser.add_argument("--taps", type=Path)
    run(**vars(parser.parse_args()))
