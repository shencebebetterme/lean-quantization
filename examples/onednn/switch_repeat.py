"""Repeat every one-cell trial in reverse order without intermediate graph outputs."""

import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
import onnx

from arc_capture import words
from q3arc import SOURCE, VOCAB, digest, evaluate, questions, report, require, write_json
from switch_records import SHAPES
from switch_sweep import PREFIX, RECORD, SAMPLES, inputs

KEYS = tuple(f"{sample}-{side}" for sample in SAMPLES for side in (0, 1))


def remove_taps(source, dest):
    model = onnx.load(source)
    require(model.graph.output[0].name == "logits" and all(
        o.name.startswith("present.") for o in model.graph.output[1:57]), "unexpected public outputs")
    del model.graph.output[57:]
    onnx.save(model, dest)


def repeat(cache, graphs, out, key):
    folder = out / key
    sample, direct = map(int, key.split("-"))
    qs, _, _ = questions(cache, (cache / SOURCE).parents[1] / "tokenizer.json", None)
    ids = qs[sample][-1]
    runtime = evaluate.session(out / "untapped.onnx", 4, graphs / "kernel.so", False)
    feed = inputs(runtime, ids)
    masks = [np.full((1, len(ids), n), bool(direct)) for _, n in SHAPES*28]
    feed.update({PREFIX+str(i)+"_mask": v for i, v in enumerate(masks)})
    events = [row[:3] for row in RECORD.iter_unpack((folder / "trials.bin").read_bytes())]
    require(len(events) == report.load(folder / "result.json")["count"], "incomplete first pass")
    source = words(folder / "full.f32", 1+len(events), VOCAB)
    control = next((i, 0, 0) for i in range(len(masks)) if (i, 0, 0) not in events)
    transcript = sha256()

    def check(ordinal, point=None):
        if point is not None:
            i, r, j = point
            masks[i][0, r, j] = not direct
        scores = runtime.run(["logits"], feed)[0][0, -1]
        if point is not None:
            masks[i][0, r, j] = bool(direct)
        require(scores.dtype == np.float32 and np.array_equal(scores.view("<u4"), source[ordinal]),
                f"changed full row at {key}/{ordinal}")
        transcript.update(scores)

    check(0)
    check(0, control)
    for index in reversed(range(len(events))):
        check(index+1, events[index])
        if index % 50 == 0:
            print(key, index, "remaining", flush=True)
    check(0)
    write_json(folder / "repeat.json", dict(rows=len(events)+3, control=control,
                                               reverse_sha256=transcript.hexdigest(),
                                               untapped_sha256=digest(out / "untapped.onnx")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("cache", "graphs", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--case", choices=KEYS, required=True)
    args = parser.parse_args()
    repeat(args.cache, args.graphs, args.output, args.case)
