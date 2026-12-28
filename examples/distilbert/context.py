#!/usr/bin/env python3
"""Change only batch membership, then trace the shared dynamic quantization parameters."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from run import WORK, build_lean
from sst2 import BATCH, HERE, LENGTH, N, acquire, inputs, schedules, table, validate, write_json
from results import read, replay, save

import numpy as np
import onnx
from onnx import helper as h, numpy_helper as nh

from graphs import checked
from inference import classify, session
from pair import NEIGHBOR, intervention

SOURCE, TARGET, TOKEN = NEIGHBOR
BATCH_ID = TARGET // BATCH
SWAP = (0, BATCH_ID * BATCH)
OFFSETS = [f"offset-{i}" for i in range(BATCH)]
COLUMNS = ("reference", "swapped", "fp32", "fp32-swapped", *OFFSETS)
LINKS = [("reference", key) for key in ("swapped", *OFFSETS)] + [
    ("fp32", "fp32-swapped"), ("fp32", "reference"), ("fp32-swapped", "swapped")]


def schedules_pair():
    original = schedules()["ordered"]
    swapped = original.copy()
    swapped.flat[list(SWAP)] = list(SWAP[::-1])
    return original, swapped


def digest(x):
    return sha256(x.tobytes()).hexdigest()


def offsets(body, x, plan):
    """One observed source sentence per forward pass. Restore target rows by relative offset."""
    run = session(body, 4)
    results = np.empty((BATCH, N, 2), dtype="<f4")
    rows = np.arange(BATCH)
    for ids in plan:
        data = {k: v[ids] for k, v in x.items()}
        for source in rows:
            control = np.zeros((BATCH, LENGTH, 1), dtype="i4")
            control[source] = 1
            logits, = run.run(["logits"], {**data, "control": control})
            validate(logits.shape == (BATCH, 2) and logits.dtype == np.float32, "bad logits")
            results[(source - rows) % BATCH, ids] = logits
    return dict(zip(OFFSETS, results, strict=True))


def effects(scores):
    """Count target decisions and separately count distinct IDs across interventions."""
    pred = scores["reference"].argmax(1)
    changed = [pred != scores[name].argmax(1) for name in OFFSETS]
    peers = np.stack(changed[1:])
    return dict(self_changes=int(changed[0].sum()), peer_changes=int(peers.sum()),
                peer_trials=int(peers.size), affected_peers=np.flatnonzero(peers.any(0)).tolist(),
                swapped_changes=np.flatnonzero(pred != scores["swapped"].argmax(1)).tolist())


def stats(data, layer):
    a = data[layer.input[0]]
    q, scale, zero = [data[k] for k in layer.output]
    validate(q.dtype == zero.dtype == np.uint8 and scale.dtype == a.dtype == np.float32 and
             scale.shape == zero.shape == () and q.shape == a.shape and a.shape[0] == BATCH and
             np.isfinite(a).all() and np.isfinite(scale) and scale > 0, "bad quantizer boundary")
    row = TARGET % BATCH
    return dict(scale=float(scale), zero=int(zero), minimum=float(a.min()), maximum=float(a.max()),
                minimum_row=int(np.unravel_index(a.argmin(), a.shape)[0]),
                maximum_row=int(np.unravel_index(a.argmax(), a.shape)[0]),
                float_sha256=digest(a[row]), codes_sha256=digest(q[row]))


def diagnose(graph, x, before, after, baseline, changed=None):
    """Expose every DQL, then run both inputs with its original parameters held fixed."""
    event = changed is None
    ids = before[BATCH_ID]
    alt = ids if event else after[BATCH_ID]
    row = TARGET % BATCH
    data = {k: v[ids] for k, v in x.items()}
    trial = {k: v[alt] for k, v in x.items()}
    validate(ids[row] == alt[row] == TARGET and
             all(data[k][row].tobytes() == trial[k][row].tobytes() for k in x),
             "target inputs changed")
    if event:
        data["control"] = np.zeros((BATCH, LENGTH, 1), dtype="i4")
        trial["control"] = data["control"].copy()
        trial["control"][SOURCE % BATCH, TOKEN] = 1

    layers = [(idx, node) for idx, node in enumerate(graph.graph.node)
              if node.op_type == "DynamicQuantizeLinear"]
    validate(len(layers) == 26, "expected all 26 quantizers")
    names = sorted({key for _, node in layers for key in (*node.input, *node.output)})
    types = {v.name: v for v in onnx.shape_inference.infer_shapes(graph).graph.value_info}
    previous = len(graph.graph.output)
    outputs = {v.name for v in graph.graph.output}
    graph.graph.output.extend(types[key] for key in names if key not in outputs)
    onnx.checker.check_model(graph)
    run = session(graph.SerializeToString(), 4)
    del graph.graph.output[previous:]
    names.append("logits")
    old, new = [dict(zip(names, run.run(names, values), strict=True)) for values in (data, trial)]
    validate(old["logits"].tobytes() == baseline[ids].tobytes(), "diagnostic changed baseline")
    if not event:
        validate(new["logits"].tobytes() == changed[alt].tobytes(), "diagnostic changed swap")
    validate(old["logits"][row].argmax() != new["logits"][row].argmax(), "target no longer flips")

    drifting = []
    for index, layer in layers:
        q, scale, zero = layer.output
        if old[scale].tobytes() != new[scale].tobytes() or old[zero].tobytes() != new[zero].tobytes():
            if not drifting:
                first = dict(index=index, name=layer.input[0], before=stats(old, layer),
                             after=stats(new, layer),
                             changed_codes=int(np.count_nonzero(old[q][row] != new[q][row])))
                validate(first["before"]["float_sha256"] == first["after"]["float_sha256"],
                         "target float input already changed")
            drifting.append(index)
        for name in (scale, zero):
            graph.graph.initializer.append(nh.from_array(old[name], name))
        layer.CopyFrom(h.make_node("QuantizeLinear", [layer.input[0], scale, zero], [q],
                                   name=layer.name))
    validate(drifting, "no drift in dynamic parameters")
    onnx.checker.check_model(graph)
    frozen = graph.SerializeToString(deterministic=True)
    fixed = session(frozen, 4)
    base, other = [fixed.run(["logits"], values)[0] for values in (data, trial)]
    validate(base.tobytes() == old["logits"].tobytes(), "frozen baseline drift")
    different = np.flatnonzero((base.view("<u4") != other.view("<u4")).any(1)).tolist()
    validate(different == [SOURCE % BATCH if event else 0], "frozen peer outputs changed")
    return dict(target=TARGET, original_ids=ids.tolist(), trial_ids=alt.tolist(),
                changed_quantizers=drifting, first=first, frozen_sha256=sha256(frozen).hexdigest(),
                target_inputs={k: digest(data[k][row]) for k in x},
                original=old["logits"].view("<u4").tolist(),
                trial=new["logits"].view("<u4").tolist(), frozen_trial=other.view("<u4").tolist())


def measure(cache, out, dest):
    info = checked(cache, out)
    x, _ = inputs(cache)
    a, b = schedules_pair()
    results = {}
    for model, key in (("recode", "reference"), ("fp32", "fp32")):
        results[key] = classify(model, cache, out, x, a, 4)
        results["swapped" if key == "reference" else "fp32-swapped"] = classify(model, cache, out, x, b, 4)
    print("Checking the first parameter differences and frozen-parameter controls", flush=True)
    body, _ = intervention(out)
    swap = diagnose(onnx.load(out / "recode.onnx"), x, a, b, results["reference"], results["swapped"])
    event = diagnose(onnx.load_model_from_string(body), x, a, b, results["reference"])
    print("Measuring each source row in every batch", flush=True)
    results.update(offsets(body, x, a))
    dest.mkdir(parents=True, exist_ok=True)
    save(dest / "logits.csv", results, COLUMNS)
    return dict(reference_sha256=info["models"]["recode"]["sha256"],
                diagnostic_sha256=sha256(body).hexdigest(), fp32_sha256=info["source_sha256"],
                schedules=dict(ordered=digest(a), swapped=digest(b)), swap=swap, event=event,
                effects=effects(results))


def check(scores, capture):
    a, b = schedules_pair()
    validate(capture["schedules"] == dict(ordered=digest(a), swapped=digest(b)),
             "schedule mismatch")
    validate(effects(scores) == capture["effects"], "effects mismatch")
    validate(capture["event"]["target_inputs"] == capture["swap"]["target_inputs"],
             "target fingerprints changed")
    for name, trial, source in (("swap", b, 0), ("event", a, SOURCE % BATCH)):
        record = capture[name]
        first = record["first"]
        ids = a[BATCH_ID]
        other = trial[BATCH_ID]
        validate(record["target"] == TARGET and record["original_ids"] == ids.tolist() and
                 record["trial_ids"] == other.tolist() and
                 record["original"] == scores["reference"][ids].view("<u4").tolist(),
                 "baseline context changed")
        if name == "swap":
            validate(record["trial"] == scores["swapped"][other].view("<u4").tolist(),
                     "swapped context changed")
        validate(first["index"] == record["changed_quantizers"][0] and
                 first["before"]["float_sha256"] == first["after"]["float_sha256"] and
                 any(first["before"][k] != first["after"][k] for k in ("scale", "zero")),
                 "invalid first divergence")
        original, changed, frozen = [np.asarray(record[key], dtype="<u4").view("<f4")
                                     for key in ("original", "trial", "frozen_trial")]
        validate(all(m.shape == (BATCH, 2) and np.isfinite(m).all()
                     for m in (original, changed, frozen)), "bad context logits")
        validate(original[TARGET % BATCH].argmax() != changed[TARGET % BATCH].argmax(),
                 "missing peer flip")
        validate([i for i in range(BATCH) if original[i].tobytes() != frozen[i].tobytes()] == [source],
                 "peer outputs changed after freezing")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("measure", "replay"))
    parser.add_argument("--cache", type=Path, default=WORK / "cache")
    parser.add_argument("--out", type=Path, default=WORK / "run")
    parser.add_argument("--evidence", type=Path, default=HERE / "evidence/context")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--nanoda", action="store_true")
    args = parser.parse_args()
    cache, out = args.cache.resolve(), args.out.resolve()
    run = args.action == "measure"
    acquire(cache, offline=args.offline, data_only=not run)
    build_lean()
    evidence = out / "evidence/context" if run else args.evidence
    capture = (measure(cache, out, evidence) if run else
               json.loads((evidence / "capture.json").read_text(encoding="utf-8")))
    _, labels = table(cache)
    check(read(evidence / "logits.csv", COLUMNS), capture)
    result = replay(evidence, out / "context", labels, nanoda=args.nanoda, create=run,
                    columns=COLUMNS, links=LINKS, identical=[("fp32", "fp32-swapped")])
    if run:
        write_json(evidence / "capture.json", dict(**capture, logits=result))


if __name__ == "__main__":
    main()
