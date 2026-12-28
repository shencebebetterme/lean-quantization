#!/usr/bin/env python3
"""Intervene on one observed pair at a time while holding the rest of MiniLM fixed."""
import argparse
from copy import deepcopy
import json
import os
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = "1"

import numpy as np
import onnx
from onnx import helper, TensorProto as T

from assets import MODEL, write_json
from guard import load
from lower import projections, validate
from workload import BATCH, batch, bytes_hash, embeddings, inputs, session


def capture_values(model, groups, x, threads):
    probe = deepcopy(model)
    added = {}
    for (a, az, _), idx in groups.items():
        added[a] = T.UINT8
        added[az] = T.UINT8
        for i in idx:
            added[probe.graph.node[i].output[0]] = T.INT32
    for name, dtype in added.items():
        probe.graph.output.append(helper.make_tensor_value_info(name, dtype, None))
    values = session(probe.SerializeToString(), threads).run(None, x)
    return values[0], dict(zip(added, values[1:], strict=True))


def intervention_model(model, index, threads):
    g = deepcopy(model)
    node = g.graph.node[index]
    name = node.output[0]
    node.output[0] = "__orig"
    g.graph.input.extend([helper.make_tensor_value_info("__index", T.INT64, [1, 3]),
                          helper.make_tensor_value_info("__value", T.INT32, [1])])
    g.graph.node.insert(index+1, helper.make_node("ScatterND", ["__orig", "__index", "__value"],
                                                 [name]))
    onnx.checker.check_model(g)
    return session(g.SerializeToString(), threads)


def pairs(a, b, mask):
    weights = b.astype("i4")
    rows, cols = np.nonzero(abs(weights[::2]+weights[1::2]) > 128)
    x = a.astype("i4")
    v = x[:, 2*rows]*weights[2*rows, cols] + x[:, 2*rows+1]*weights[2*rows+1, cols]
    d = np.clip(v, -32768, 32767) - v
    for token, loc in np.argwhere((d != 0) & mask[:, None].astype(bool)).tolist():
        k, n = 2*int(rows[loc]), int(cols[loc])
        yield dict(token=token, k=k, n=n, activation=x[token, k:k+2].tolist(),
                   weights=weights[k:k+2, n].tolist(), raw=int(v[token, loc]),
                   delta=int(d[token, loc]))


def experiment(cache, out, sample_id, threads):
    x, labels, classes, _ = inputs(cache)
    validate(0 <= sample_id < len(labels), "bad sample_id")
    row = sample_id % BATCH
    x = batch(x, sample_id-row)
    original, _ = load(cache/MODEL)
    weights, groups = projections(original)
    model, sha = load(out/"recode.onnx")
    meta = json.loads((out/"models.json").read_text())
    validate(sha == meta["variants"]["recode"]["sha256"], "reference graph changed")
    baseline, values = capture_values(model, groups, x, threads)
    mask = x["attention_mask"]
    centers = np.load(out/"prototypes.npy")
    reference = np.load(out/"recode.npy")
    exact = embeddings(baseline, mask)
    validate(np.array_equal(exact[row], reference[sample_id]), "changed reference embedding")
    scores = exact @ centers.T
    winner = int(scores[row].argmax())
    all_raw = int((np.load(out/"raw.npy") @ centers.T)[sample_id].argmax())
    observations = []
    correct = int(labels[sample_id])

    for index in sorted(i for ids in groups.values() for i in ids):
        node = original.graph.node[index]
        a, b, az, _ = node.input
        act, w, zp = values[a][row], weights[b], int(values[az])
        events = list(pairs(act, w, mask[row]))
        if not events:
            continue
        matrix = values[node.output[0]][row]
        s = intervention_model(model, index, threads)
        for count, ev in enumerate(events):
            t, n = ev["token"], ev["n"]
            before = int((act[t].astype("i4")-zp) @ w[:, n].astype("i4"))
            validate(before == int(matrix[t, n]), "wrong exact dot")
            after = before + ev["delta"]
            data = dict(x, __index=np.array([[row, t, n]], dtype="i8"),
                        __value=np.array([before], dtype="i4"))
            if count == 0:
                validate(bytes_hash(s.run(None, data)[0]) == bytes_hash(baseline),
                         f"identity intervention failed at {index}")
            data["__value"][0] = after
            mod = s.run(None, data)[0]
            end = embeddings(mod, mask) @ centers.T
            prediction = int(end[row].argmax())
            observations.append(dict(index=index, node=node.name, zero_point=zp, before=before,
                                     after=after, prediction=prediction,
                                     other_flips=int(np.count_nonzero(
                                         end.argmax(1) != scores.argmax(1)) - (prediction != winner)),
                                     score_winner=float(end[row, winner]),
                                     score_prediction=float(end[row, prediction]),
                                     changed_floats=int(np.count_nonzero(baseline[row] != mod[row])),
                                     **ev))
        del s
    flips = [e for e in observations if e["prediction"] != winner]
    matched = [e for e in flips if e["prediction"] == all_raw]
    report = dict(sample_id=sample_id, batch_row=row, true_id=correct, label=classes[correct],
                  baseline_id=winner, baseline=classes[winner], all_raw_id=all_raw,
                  all_raw=classes[all_raw], classes=classes,
                  eligible=len(observations), changed=len(flips), matched=len(matched),
                  baseline_scores=scores[row].tolist(), events=observations,
                  model_sha256=sha, centers_sha256=bytes_hash(centers))
    write_json(out/f"intervention-{sample_id}.json", report)
    print(sample_id, winner, "→", all_raw, "truth", correct,
          "|", len(observations), "single-pair trials,", len(flips), "flips,",
          len(matched), "landed on the raw prediction", flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="existing evaluated directory")
    parser.add_argument("--sample-id", type=int, nargs="+", default=[3, 1585])
    parser.add_argument("--threads", type=int, default=3)
    args = parser.parse_args()
    for sample in args.sample_id:
        experiment(args.cache, args.output, sample, args.threads)


if __name__ == "__main__":
    main()
