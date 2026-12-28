#!/usr/bin/env python3
"""Apply one saturating pair defect to an otherwise widened classifier."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from run import WORK, build_lean
from sst2 import BATCH, HERE, LENGTH, ROOT, acquire, inputs, schedules, table, validate, write_json
from results import read, replay, save
from proof import check_module

import numpy as np
import onnx
from onnx import TensorProto as T, helper as h, numpy_helper as nh

from graphs import checked
from inference import classify, session

SAMPLE = 249
TOKEN = 4
NEIGHBOR = (522, 527, 3)
EVENTS = {"single": (SAMPLE, SAMPLE, TOKEN), "neighbor": NEIGHBOR}
SITE, K, CHANNEL = 236, 702, 3050
COLUMNS = ("reference", "identity", *EVENTS, "all", "tokens", "padding", "direct")
LINKS = [("reference", name) for name in COLUMNS if name != "reference"] + [
    ("tokens", "all"), ("padding", "all"), ("single", "all")]


def intervention(out):
    """Generate a diagnostic standard ONNX graph. The control mask is an external input."""
    graph = onnx.load(out / "recode.onnx")
    source = onnx.load(out / "full.onnx")
    g = graph.graph
    node = g.node[SITE]
    original = source.graph.node[SITE]
    expected = "/distilbert/transformer/layer.0/ffn/lin1/MatMul_quant"
    validate(original.name == node.name == expected and node.op_type == "MatMulInteger",
             "the selected projection changed")
    act, b, az, bz = node.input
    weights = nh.to_array(next(w for w in source.graph.initializer if w.name == original.input[1]))
    validate(weights.shape == (768, 3072) and weights.dtype == np.int8, "unexpected weight profile")
    signed = weights.astype("i4")
    source_zero = nh.to_array(next(w for w in source.graph.initializer if w.name == original.input[3]))
    validate(source_zero.dtype == np.int8 and np.all(source_zero == 0), "wrong source zero points")
    offset = nh.to_array(next(w for w in g.initializer if w.name == bz))
    unsigned = nh.to_array(next(w for w in g.initializer if w.name == b))
    validate(unsigned.dtype == np.uint8 and np.all(offset == 128) and
             np.array_equal(signed + 128, unsigned), "wrong recoded site")
    nodes = []

    def const(name, value, dtype=np.int32):
        g.initializer.append(nh.from_array(np.array(value, dtype=dtype), name))
        return name

    def op(kind, args, name, **attrs):
        nodes.append(h.make_node(kind, args, [name], **attrs))
        return name

    old = node.output[0]
    node.output[0] = "before"
    g.input.append(h.make_tensor_value_info("control", T.INT32, [BATCH, LENGTH, 1]))
    k = const("k", [K, K+1], np.int64)
    cols = op("Gather", [act, k], "pairBytes", axis=2)
    vals = op("Cast", [cols], "pairValues", to=T.INT32)
    products = op("Mul", [vals, const("signed", signed[K:K+2, CHANNEL])], "products")
    total = op("ReduceSum", [products], "pairSum", axes=[2], keepdims=1)
    hi, lo = const("high", 32767), const("low", -32768)
    upper = op("Where", [op("Greater", [total, hi], "over"), hi, total], "upper")
    lower = op("Where", [op("Less", [total, lo], "under"), lo, upper], "lower")
    diff = op("Sub", [lower, total], "delta")
    chosen = op("Mul", [diff, "control"], "selected")
    selector = np.zeros(3072, dtype=np.int32)
    selector[CHANNEL] = 1
    update = op("Mul", [chosen, const("selector", selector)], "update")
    op("Add", ["before", update], old)
    for key, name in (("before", "clean"), (old, "changed")):
        op("Gather", [key, const(name + "Channel", CHANNEL, np.int64)], name, axis=2)
    for i, n in enumerate(nodes):
        g.node.insert(SITE + 1 + i, n)
    for name, elem, shape in [(act, T.UINT8, [BATCH, LENGTH, 768]), (az, T.UINT8, []),
                              ("delta", T.INT32, [BATCH, LENGTH, 1]),
                              ("clean", T.INT32, [BATCH, LENGTH]),
                              ("changed", T.INT32, [BATCH, LENGTH])]:
        g.output.append(h.make_tensor_value_info(name, elem, shape))
    onnx.checker.check_model(graph)
    return graph.SerializeToString(deterministic=True), signed


def ranked(a, w, mask):
    """First by absolute pair error, then lexicographically by token, K and column."""
    r, c = np.nonzero(np.abs(w[::2] + w[1::2]) > 128)
    total = a[:, 2*r]*w[2*r, c] + a[:, 2*r+1]*w[2*r+1, c]
    defect = np.abs(total.clip(-32768, 32767) - total)
    defect[mask == 0] = 0
    token, pos = np.unravel_index(defect.argmax(), defect.shape)
    return (int(token), 2*int(r[pos]), int(c[pos])), int(np.count_nonzero(defect))


def witness(destination, event, label, a, w, z, before, after, ref, changed, nanoda):
    """Use the actual activation row and original signed weight column in the Lean proof."""
    import subprocess

    subprocess.run(["lake", "--wfail", "build", "Quantization.Pair.Column"], cwd=ROOT, check=True)
    activations = a.astype("u1").tobytes()
    weights = w.astype("i1").tobytes()
    pairs = (a*w).reshape(-1, 2).sum(1)
    words = pairs.clip(-32768, 32767)
    direct = int(words.sum() - z*w.sum())
    claims = [*event, int(label), z, int(before), int(after), int(pairs[K//2]), int(words[K//2]), direct,
              int(np.count_nonzero(pairs != words)), *ref.view("<u4").tolist(),
              *changed.view("<u4").tolist()]
    literals = [f"0x{int.from_bytes(b, 'little'):x}" for b in (activations, weights)]
    fields = ",\n  ".join([*literals, *(str(v) for v in claims)])
    code = (HERE / "Single.lean").read_text(encoding="utf-8") + f"""
namespace SST2.Single
set_option maxRecDepth 16384
set_option maxHeartbeats 10000000
def sample : Observation := ⟨{fields}⟩
theorem checked : sample.matches ∧ SafeUpdate sample.a sample.w sample.z ∧
    injected sample.z sample.a sample.w 351 32 = sample.after ∧
    sample.after - sample.before = sample.word - sample.pairSum ∧
    sample.after < sample.before ∧ sample.after ≠ sample.fullColumn :=
  certify (by decide +kernel)
#print axioms checked
end SST2.Single
"""
    result = check_module(destination, "SingleCapture", "SST2.Single.checked",
                          code.encode(), nanoda=nanoda)
    return dict(activation_sha256=sha256(activations).hexdigest(),
                column_sha256=sha256(weights).hexdigest(), proof=result,
                **dict(zip(("source", "target", "token", "label", "activation_zero",
                            "before", "after", "pair_sum", "clipped",
                            "direct_column", "saturating_pairs", "ref_neg", "ref_pos",
                            "changed_neg", "changed_pos"), claims, strict=True)))


def measure(cache, out, dest, nanoda):
    info = checked(cache, out)
    x, labels = inputs(cache)
    plan = schedules()["ordered"]
    baseline = classify("recode", cache, out, x, plan, 4)
    direct = classify("raw", cache, out, x, plan, 4)
    flips = baseline.argmax(1) != direct.argmax(1)
    gaps = np.abs(baseline[:, 1].astype("f8") - baseline[:, 0])
    validate(int(np.argmin(np.where(flips, gaps, np.inf))) == SAMPLE and labels[SAMPLE] == 1,
             "different observed margin ranking on this host")
    body, w = intervention(out)
    run = session(body, 4)
    arrays = {k: np.empty_like(baseline) for k in COLUMNS}
    arrays.update(reference=baseline, direct=direct)
    counts = dict.fromkeys(("all", "tokens", "padding", *EVENTS), 0)
    records = {}
    for ids in plan:
        data = {k: v[ids] for k, v in x.items()}
        zero = np.zeros((BATCH, LENGTH, 1), dtype="i4")
        logit, a, z, delta, clean, same = run.run(None, {**data, "control": zero})
        validate(logit.tobytes() == baseline[ids].tobytes() and np.array_equal(clean, same),
                 "identity control changed output")
        arrays["identity"][ids] = logit
        act = a.astype("i4")
        pair = act[..., K:K+2] @ w[K:K+2, CHANNEL]
        validate(np.array_equal(pair.clip(-32768, 32767) - pair, delta[..., 0]),
                 "wrong saturating defect")
        validate(np.array_equal((act-int(z)) @ w[:, CHANNEL], clean), "wrong clean column")
        tokens = data["attention_mask"].astype("i4")[..., None]
        controls = dict(all=np.ones_like(zero), tokens=tokens, padding=1-tokens)
        for key, (source, target, token) in EVENTS.items():
            arrays[key][ids] = logit
            if source not in ids:
                continue
            row = source % BATCH
            validate(target in ids and tokens[row, token, 0] == 1, "wrong batch or token")
            if key == "single":
                first, eligible = ranked(act[row], w, tokens[row, :, 0])
                validate(first == (TOKEN, K, CHANNEL), "different observed pair ranking on this host")
            one = zero.copy()
            one[row, token, 0] = 1
            controls[key] = one
        for key, control in controls.items():
            logits, actual = run.run(["logits", "changed"], {**data, "control": control})
            expected = clean + control[..., 0] * delta[..., 0]
            validate(np.array_equal(actual, expected), "graph applied the wrong update")
            counts[key] += int((clean != expected).sum())
            arrays[key][ids] = logits
            if key in EVENTS:
                source, target, token = EVENTS[key]
                spot = (source % BATCH, token)
                records[key] = witness(out / key, EVENTS[key], labels[target], act[spot],
                                       w[:, CHANNEL], int(z), clean[spot], actual[spot],
                                       logit[target % BATCH], logits[target % BATCH], nanoda)
    capture = dict(index=SITE, k=K, column=CHANNEL, eligible_pairs=eligible, counts=counts,
                   witnesses=records,
                   models={k: info["models"][k]["sha256"] for k in ("full", "recode", "full-raw")},
                   diagnostic_graph_sha256=sha256(body).hexdigest())
    dest.mkdir(parents=True, exist_ok=True)
    save(dest / "logits.csv", arrays, COLUMNS)
    return capture


def check_witnesses(scores, labels, capture):
    """Tie public scalar fields to the score table. Full dot proofs also need the local model."""
    validate((capture["index"], capture["k"], capture["column"]) == (SITE, K, CHANNEL),
             "unexpected projection")
    ref = scores["reference"]
    for key, event in EVENTS.items():
        record = capture["witnesses"][key]
        source, target, token = event
        validate((record["source"], record["target"], record["token"]) == event and
                 source // BATCH == target // BATCH and record["label"] == labels[target] and
                 record["activation_zero"] == 240 and capture["counts"][key] == 1,
                 "event metadata changed")
        validate(record["clipped"] == 32767 < record["pair_sum"] and
                 record["saturating_pairs"] == 2 and record["after"] != record["direct_column"] and
                 record["after"] - record["before"] == record["clipped"] - record["pair_sum"],
                 "event arithmetic changed")
        for prefix, logits in (("ref", ref), ("changed", scores[key])):
            validate(logits[target].view("<u4").tolist() ==
                     [record[prefix + "_neg"], record[prefix + "_pos"]], "witness logits changed")
        validate(ref[target].argmax() == labels[target] and
                 np.flatnonzero(ref.argmax(1) != scores[key].argmax(1)).tolist() == [target],
                 "different decision change")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("measure", "replay"))
    parser.add_argument("--cache", type=Path, default=WORK / "cache")
    parser.add_argument("--out", type=Path, default=WORK / "run")
    parser.add_argument("--evidence", type=Path, default=HERE / "evidence/pair")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--nanoda", action="store_true")
    args = parser.parse_args()
    cache, out = args.cache.resolve(), args.out.resolve()
    run = args.action == "measure"
    acquire(cache, offline=args.offline, data_only=not run)
    build_lean()
    evidence = out / "evidence/pair" if run else args.evidence
    if run:
        capture = measure(cache, out, evidence, args.nanoda)
    else:
        capture = json.loads((evidence / "capture.json").read_text(encoding="utf-8"))
    _, y = table(cache)
    check_witnesses(read(evidence / "logits.csv", COLUMNS), y, capture)
    result = replay(evidence, out / "pair", y, nanoda=args.nanoda, create=run,
                    columns=COLUMNS, links=LINKS, identical=[("reference", "identity")])
    if run:
        write_json(evidence / "capture.json", dict(**capture, logits=result))


if __name__ == "__main__":
    main()
