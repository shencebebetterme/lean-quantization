"""Capture all projection words before and after an ONNX row guard."""

import argparse
import json
from pathlib import Path

import numpy as np

from arc_worker import inputs
from replay import session


def run(graph, prompts, output, library):
    runtime = session(graph, library, threads=4)
    ids = json.loads(prompts.read_text())
    requested = ["logits", *(value.name for value in runtime.get_outputs()[-4:])]
    a, z, raw, changed, scores = [], [], [], [], []
    for i, prompt in enumerate(ids):
        row, activation, point, before, after = runtime.run(requested, inputs("qwen25", prompt))
        a.append(activation[0].copy())
        z.append(point.copy())
        raw.append(before[0].copy())
        changed.append(after[0].copy())
        scores.append(row[0, -1].copy())
        if (i+1) % 4 == 0:
            print(output.stem, i+1, flush=True)
    np.savez(output, activation=np.concatenate(a), zero=np.stack(z), raw=np.concatenate(raw),
             changed=np.concatenate(changed), scores=np.stack(scores))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("graph", type=Path)
    parser.add_argument("prompts", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--library", type=Path)
    run(**vars(parser.parse_args()))
