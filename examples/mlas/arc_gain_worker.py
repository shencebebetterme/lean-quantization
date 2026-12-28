"""Bisect int32 corrections to one ARC projection within a single ORT session."""

import argparse
import json
from pathlib import Path

import numpy as np

from arc_worker import inputs
from qworker import LAYOUTS
from replay import session


def run(model, spec, output, family):
    data = json.loads(spec.read_text())
    runtime = session(model, threads=4)
    feeds = inputs(family, data["prompt"])
    requested = ["logits", *(value.name for value in runtime.get_outputs()[-2:])]
    corrections = data["corrections"]
    counts, scores, raw, changed = [], [], [], []

    def evaluate(k):
        adjust = np.zeros((1, len(data["prompt"]), data["columns"]), dtype="<i4")
        for row, col, amount in corrections[:k]:
            adjust[0, row, col] += amount
        feeds["arc.adjust"] = adjust
        logits, original, modified = runtime.run(requested, feeds)
        counts.append(k)
        scores.append(logits[0, -1].copy())
        raw.append(original[0].copy())
        changed.append(modified[0].copy())
        answer = int(scores[-1][data["tokens"]].argmax())
        print(family, k, "ABCDE"[answer], flush=True)
        return answer

    low, high = 0, len(corrections)
    gold = data["gold"]
    if evaluate(low) == gold or evaluate(high) != gold:
        raise ValueError("corrections did not recover the correct answer")
    while high - low > 1:
        k = (low + high) // 2
        if evaluate(k) == gold:
            high = k
        else:
            low = k
    # Repeat in reverse order to guard against changes between session calls.
    evaluate(high)
    evaluate(low)
    np.savez(output, counts=np.asarray(counts, dtype="<i4"), scores=np.stack(scores),
             raw=np.stack(raw), changed=np.stack(changed))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("spec", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("family", choices=LAYOUTS)
    run(**vars(parser.parse_args()))
