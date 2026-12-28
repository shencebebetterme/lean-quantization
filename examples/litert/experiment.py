"""Compare the original integer MobileNetV2 with five TOSA lowerings on two inputs."""

import base64
from collections import Counter
from dataclasses import dataclass
import hashlib
from importlib.metadata import version
from pathlib import Path

import numpy as np

from lowering import MODES, compile_graph, run_graph
from network import (ASSETS, INPUT, LABELS, LOGITS, MODEL, OUTPUTS, PHOTO, REVISION,
                     Add, Conv, Mean, asset, check, extract, images, interpreter, invoke,
                     schema, sha, suffix)
from probe import PROBE, Trace, first_layer


@dataclass
class Case:
    feed: np.ndarray
    taps: list[np.ndarray]
    logits: dict[str, np.ndarray]
    scores: dict[str, np.ndarray]
    trace: Trace
    results: dict


def equal(actual, expected, message):
    np.testing.assert_array_equal(actual, expected, strict=True, err_msg=message)


def observe(taps, scores, source, reference, labels):
    """One digest over the ordered bytes, plus a localization by original tensor ID."""
    changes = []
    digest = hashlib.sha256()
    for i, (observed, base) in enumerate(zip(taps, source, strict=True)):
        check(observed.shape == base.shape and observed.dtype == base.dtype == np.int8,
              f"bad body result #{i + 1}")
        changes.append(int(np.count_nonzero(observed != base)))
        digest.update(observed.tobytes())
    check(scores.shape == (1, 1001) and scores.dtype == np.uint8, "bad classifier output")
    winner = int(scores.argmax())
    return {
        "winner": winner,
        "label": labels[winner],
        "score_653": int(scores[0, 653]),
        "score_668": int(scores[0, 668]),
        "changed_scores": int(np.count_nonzero(scores != reference)),
        "changed_logits": changes[-1],
        "changed_activations": sum(changes),
        "activations_sha256": digest.hexdigest(),
        "logits_sha256": sha(taps[-1].tobytes()),
        "scores_sha256": sha(scores.tobytes()),
        **({"changed_per_layer": changes} if any(changes) else {}),
    }


def original(lite, tail, model, layers, labels, image):
    scores = invoke(lite, 0, image)
    feed = lite.get_tensor(INPUT)
    equal(feed, (image.astype(np.int16) - 128).astype(np.int8), "input recoding")
    taps = [lite.get_tensor(j) for j in OUTPUTS]
    trace = first_layer(layers[0], model.subgraphs[0].tensors, lite)
    # Control the cut before crediting any difference to a lowering.
    equal(invoke(tail, LOGITS, taps[-1]), scores, "unmodified logits through original suffix")
    stats = observe(taps, scores, taps, scores, labels)
    stats["layer_sha256"] = [sha(t.tobytes()) for t in taps]
    stats["logits_b64"] = base64.b64encode(taps[-1].tobytes()).decode("ascii")
    stats["scores_b64"] = base64.b64encode(scores.tobytes()).decode("ascii")
    return Case(feed, taps, {}, {"source": scores}, trace, {"source": stats})


def compare(mode, values, case, after_first, tail, labels):
    trace = case.trace
    scores = invoke(tail, LOGITS, values[-1])
    if mode in ("double", "portable"):
        for i, (value, base) in enumerate(zip(values, case.taps, strict=True), 1):
            equal(value, base, f"{mode}: LiteRT vs IREE/Arm at operator #{i}")
        equal(scores, case.scores["source"], f"{mode}: final uint8 output")
    elif mode in ("first", "probe"):
        intervention = trace.single.copy() if mode == "first" else trace.source.copy()
        if mode == "probe":
            intervention[PROBE] = trace.single[PROBE]
        equal(values[0], intervention, f"{mode}: substituted first-layer activations")
        # Independent control: cut the *original* TFLite graph directly
        # after the first convolution and replay the untouched suffix.
        control = invoke(after_first, 110, intervention)
        for tensor, value in zip(OUTPUTS[1:], values[1:], strict=True):
            equal(value, after_first.get_tensor(tensor), f"{mode}: LiteRT suffix at tensor {tensor}")
        equal(scores, control, f"{mode}: original suffix final prediction")
    else:
        check(mode == "single", "unrecognized intervention")
        equal(values[0], trace.single, "all-single first-layer activations")
    case.logits[mode] = values[-1]
    case.scores[mode] = scores
    case.results[mode] = observe(values, scores, case.taps, case.scores["source"], labels)


def stem_bytes(layers):
    stem = layers[0].op
    return stem.weights.tobytes() + stem.bias.astype("<i4").tobytes()


def census(layers):
    kinds = Counter()
    channels = weights = macs = 0
    layout = []
    for layer in layers:
        op = layer.op
        if isinstance(op, Conv):
            kind = "DEPTHWISE_CONV_2D" if op.depthwise else "CONV_2D"
            channels += len(op.scales)
            weights += op.weights.size
            macs += op.weights.size * layer.shape[1] * layer.shape[2]
        else:
            kind = {Add: "ADD", Mean: "MEAN"}[type(op)]
        kinds[kind] += 1
        layout.append([kind, *layer.shape[1:]])
    return {"operators": dict(kinds), "output_channels": channels,
            "weights": weights, "dense_macs": macs, "stem_sha256": sha(stem_bytes(layers)),
            "layout_columns": ["operator", "height", "width", "channels"], "layout": layout}


def load(cache, offline):
    data = asset(cache, MODEL, offline)
    model = schema.ModelT.InitFromObj(schema.Model.GetRootAsModel(data, 0))
    lite = interpreter(data)
    layers = extract(model, lite)
    labels = asset(cache, LABELS, offline).decode().splitlines()
    check(len(labels) == 1001, "unexpected label count")
    return model, lite, layers, labels, images(asset(cache, PHOTO, offline))


def experiment(cache, offline, output: Path, guest=None):
    model, lite, layers, labels, inputs = load(cache, offline)
    after_first, tail = suffix(model, 1), suffix(model, 64)
    cases = {name: original(lite, tail, model, layers, labels, image)
             for name, image in inputs.items()}
    crop = cases["crop"].trace
    check(tuple(np.argwhere(crop.source != crop.single)[0]) == PROBE,
          "selected lane no longer the first NHWC difference")
    for name, case in cases.items():
        np.save(output / f"{name}.npy", case.feed, allow_pickle=False)
        (output / f"{name}.i8").write_bytes(case.feed.tobytes())
        (output / f"{name}.rgb").write_bytes(inputs[name].tobytes())
    (output / "stem.bin").write_bytes(stem_bytes(layers))
    for mode in MODES:
        print(f"Compiling {mode} with 64 returns and with logits only", flush=True)
        graph, runners = compile_graph(output / f"{mode}-taps", layers, mode, True, guest)
        for name, case in cases.items():
            values = run_graph(graph, runners, case.feed, len(OUTPUTS))
            compare(mode, values, case, after_first, tail, labels)
            result = case.results[mode]
            print(f"  {name:4}  {result['changed_activations']:7} changed activations  "
                  f"{result['changed_scores']} changed output bytes  "
                  f"winner {result['winner']} {result['label']}", flush=True)
        # Removing observation points can change compiler fusion decisions.
        graph, runners = compile_graph(output / mode, layers, mode, False, guest)
        for name, case in cases.items():
            logits, = run_graph(graph, runners, case.feed, 1)
            equal(logits, case.logits[mode], f"{mode}/{name}: single-output graph")
            equal(invoke(tail, LOGITS, logits), case.scores[mode], f"{mode}/{name}: output")
    packages = ("ai-edge-litert", "numpy", "pillow", "tosa-tools", "iree-base-compiler",
                "iree-base-runtime")
    report = {
        "packages": {p: version(p) for p in packages},
        "coral_revision": REVISION,
        "assets_sha256": {name: digest for name, (_, digest) in ASSETS.items()},
        "body": {**census(layers), "activation_count": sum(t.size for t in cases["crop"].taps),
                 "tensor_ids": [OUTPUTS.start, OUTPUTS.stop - 1]},
        "crop_witness": crop.witness,
        "cases": {name: {"rgb_sha256": sha(inputs[name].tobytes()),
                         "input_sha256": sha(case.feed.tobytes()), **case.results}
                  for name, case in cases.items()},
    }
    return report, layers, cases
