"""In one ORT session, run one-cell interventions and repeat in reverse."""

import argparse
import json
from pathlib import Path

import numpy as np

from arc_worker import inputs
from replay import session


def run(graph, spec, output, library):
    config = json.loads(spec.read_text())
    ids, positions = config["ids"], config["positions"]
    runtime = session(graph, library, threads=4)
    requested = ["logits", *(value.name for value in runtime.get_outputs()[-4:])]
    feeds = inputs("qwen25", ids)
    adjustment = np.zeros((1, len(ids), 896), dtype="<i4")
    feeds["solo.correction"] = adjustment
    data = {key: [] for key in ("activation", "zero", "raw", "changed", "scores")}
    order = [-1, *positions, *positions[::-1], -1]
    for r in order:
        adjustment.fill(0)
        if r >= 0:
            z = int(data["zero"][0])
            if not np.all(data["activation"][0][r] == z) or z not in (252, 253):
                raise ValueError("expected a centered zero row")
            adjustment[0, r, 62] = 32768 - 134*z
        scores, raw, changed, a, point = runtime.run(requested, feeds)
        for key, tensor in zip(data, (a[0], point, raw[0], changed[0], scores[0, -1]), strict=True):
            data[key].append(tensor.copy())
        print(output.stem, r, flush=True)
    np.savez(output, positions=np.asarray(order, dtype="<i4"),
             **{key: np.stack(values) for key, values in data.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("graph", type=Path)
    parser.add_argument("spec", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--library", type=Path)
    run(**vars(parser.parse_args()))
