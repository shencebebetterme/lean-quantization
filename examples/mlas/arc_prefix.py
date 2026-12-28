"""Find two ARC graphs differing at one projection with different answers."""

from copy import deepcopy
import filecmp
from hashlib import sha256 as digest
import json
from pathlib import Path
import tempfile

import numpy as np
import onnx
from onnx import helper, numpy_helper as nh

from arc_scores import certify, select, summarize, transition
from audit import check, matmuls, saturation
from qworker import LAYOUTS, VOCAB
from verify import HERE, launch, sha256


def by_name(model):
    return {t.name: t for t in model.graph.initializer}


def order(gather, weights, width):
    check(gather.op_type == "Gather" and not gather.domain and
          {t.name: helper.get_attribute_value(t) for t in gather.attribute} == {"axis": -1},
          "expected a channel gather")
    p = nh.to_array(weights[gather.input[1]])
    np.testing.assert_array_equal(np.sort(p), np.arange(width, dtype="<i8"), strict=True)
    return p


class Prefixes:
    """Keep all Gather nodes and constants in the graph, even when unused."""

    def __init__(self, graphs, family):
        source = onnx.load(graphs["stock"])
        self.model = onnx.load(graphs["perm"])
        self.original = matmuls(source)
        self.weights = by_name(source)
        targets = matmuls(self.model)
        self.size = LAYOUTS[family].projections
        check(len(targets) == len(self.original) == self.size, "unexpected number of projections")
        producers = {key: node for node in self.model.graph.node for key in node.output if key}
        weights = by_name(self.model)
        for before, after in zip(self.original, targets, strict=True):
            x, w, _, _ = before.input
            y, v, _, _ = after.input
            check(sum(v in n.input for n in self.model.graph.node) == 1, "weight has multiple consumers")
            gather = producers[y]
            check(gather.input[0] == x, "unexpected gather source")
            b = nh.to_array(self.weights[w])
            p = order(gather, weights, len(b))
            np.testing.assert_array_equal(b[p], nh.to_array(weights[v]), strict=True)
            restored = deepcopy(after)
            restored.input[:2] = [x, w]
            check(restored == before, "unexpected change to a projection")

    def build(self, count):
        check(0 <= count <= self.size, "bad prefix length")
        model = deepcopy(self.model)
        weights = by_name(model)
        for before, node in list(zip(self.original, matmuls(model), strict=True))[count:]:
            node.input[0] = before.input[0]
            dest = weights[node.input[1]]
            dest.CopyFrom(self.weights[before.input[1]])
            dest.name = node.input[1]
        return model


def run_one(guest, family, model, prompts, output, *, taps=None):
    command = [HERE / "arc_worker.py", model, prompts, output, family]
    if taps:
        command.extend(["--taps", taps])
    launch(guest, command)


def graph_hash(model, path):
    """Recompute the exact protobuf hash without writing unused files on replay."""
    if path is None:
        return digest(model.SerializeToString()).hexdigest()
    onnx.save(model, path)
    return sha256(path)


def search(guest, family, graphs, root, indices, question, codes, endpoints, *,
           reuse=False, replay=False, gain=False):
    """Keep the original answer at the left end or a correct answer at the right."""
    root.mkdir(exist_ok=True)
    prompts = root / "ids.json"
    prompts.write_text(json.dumps([indices]), encoding="ascii")
    widths = np.array([question["choices"]], dtype=np.uint8)
    widths.tofile(root / "widths.u8")
    templates = Prefixes(graphs, family)
    steps = {}
    low, high = 0, templates.size

    def evaluate(k):
        key = f"prefix-{k}"
        final = root / f"{key}.f32"
        with tempfile.TemporaryDirectory(prefix="graph-", dir=root) as tmp:
            model = Path(tmp) / "prefix.onnx"
            run = not replay and not (reuse and final.is_file())
            model_hash = graph_hash(templates.build(k), model if run else None)
            if run:
                output = Path(tmp) / "last.f32"
                run_one(guest, family, model, prompts, output)
                output.replace(final)
        full = np.fromfile(final, dtype="<f4").reshape(1, VOCAB)
        steps[key] = summarize(root, key, full, [question], codes, widths)
        steps[key]["model_sha256"] = model_hash
        choice = steps[key]["rows"][0]["prediction"]
        print(family, k, "ABCDE"[choice], flush=True)
        return full[0], choice

    first, old = evaluate(low)
    last, new = evaluate(high)
    check(old != new, "no answer change")
    if gain:
        check(new == question["gold"], "expected a gain")
    for row, expected in zip((first, last), endpoints, strict=True):
        check(row.tobytes() == expected.tobytes(), "prefix endpoint differs from its original graph")
    while high - low > 1:
        k = (low + high) // 2
        _, answer = evaluate(k)
        on_left = answer != new if gain else answer == old
        if on_left:
            low = k
        else:
            high = k
    certify(root, steps)
    pair = [steps[f"prefix-{k}"]["rows"][0] for k in (low, high)]
    event = transition(*pair, question["gold"])
    return templates, dict(steps=steps, low=low, high=high, node=templates.original[low].name, event=event)


def neighbours(templates, low, high):
    """The activation input and weight of a single node explain the graph diff."""
    check(low + 1 == high, "not neighbouring prefixes")
    a, b = templates.build(low), templates.build(high)
    left, right = matmuls(a)[low], matmuls(b)[low]
    v = left.input[1]
    check(v == right.input[1] and left.input[0] != right.input[0], "no activation change")
    left.input[0] = right.input[0]
    by_name(a)[v].CopyFrom(by_name(b)[v])
    check(a == b, "other protobuf changes in adjacent prefixes")


def observe(guest, family, model, site, root, key, name, expected, *, replay=False):
    """Expose the actual inputs and integer result of the isolated projection."""
    from projection import capture

    node = matmuls(model)[site]
    x, w, z, bz = node.input
    weights = by_name(model)
    k, n = weights[w].dims
    check(np.all(nh.to_array(weights[bz]) == 0), "nonzero weight zero point")
    check(node.name == name, "wrong node in regenerated graph")
    specs = [(x, onnx.TensorProto.UINT8, [1, "sequence_length", k]), (z, onnx.TensorProto.UINT8, []),
             (node.output[0], onnx.TensorProto.INT32, [1, "sequence_length", n])]
    model.graph.output.extend(helper.make_tensor_value_info(*spec) for spec in specs)
    observed, archive = root / f"{key}.diagnostic.f32", root / f"{key}.npz"
    with tempfile.TemporaryDirectory(prefix="measure-", dir=root) as tmp:
        graph, logits, taps = [Path(tmp) / f for f in ("audit.onnx", "last.f32", "audit.npz")]
        if replay:
            restored = onnx.load_model_from_string(model.SerializeToString())
        else:
            onnx.save(model, graph)
            restored = onnx.load(graph)
        del restored.graph.output[-3:]
        check(digest(restored.SerializeToString()).hexdigest() == expected,
              "diagnostic changed more than the additional outputs")
        del restored
        if not replay:
            run_one(guest, family, graph, root / "ids.json", logits, taps=taps)
            logits.replace(observed)
            taps.replace(archive)
    check(filecmp.cmp(observed, root / f"{key}.f32", shallow=False), "diagnostic changed logits")
    with np.load(archive, allow_pickle=False) as arrays:
        values = {name: [arrays[f"arr_{i}"]] for i, (name, _, _) in enumerate(specs)}
    return capture(model, weights, values, node.name)


def measure(guest, family, templates, root, report, count, *, replay=False):
    key = f"prefix-{count}"
    return observe(guest, family, templates.build(count), report["low"], root, key, report["node"],
                   report["steps"][key]["model_sha256"], replay=replay)


def audit_pair(left, right, work, *, minimum=False):
    """Recompute every integer output, then check each changed column in Lean."""
    from projection import certify_column, certify_matrix

    check(left.zero == right.zero and left.order is None and right.order is not None,
          "expected one common activation and a signed reordering")
    a, b = left.a, left.b
    check(a.dtype == np.uint8 and b.dtype == np.int8 and 0 < a.shape[1] <= 4864 and
          left.y.dtype == right.y.dtype == np.int32, "unexpected projection data")
    # This bound also applies to all partial sums in the centered product.
    exact = np.einsum("mk,kn->mn", a.astype(np.int32) - left.zero, b.astype(np.int32))
    delta, events = saturation(a, b)
    np.testing.assert_array_equal(left.y, exact + delta, strict=True)
    np.testing.assert_array_equal(right.y, exact, strict=True)
    other, hits = saturation(right.a, right.b)
    check(not len(hits) and not np.any(other), "repaired pair clipped")
    columns = np.flatnonzero(np.any(left.y != right.y, axis=0)).tolist()
    check(columns, "answer changed without an integer difference")
    matrix = certify_matrix(left, right, work, minimum=minimum)
    checked = []
    for c in columns:
        record = certify_column(left, right, c, work)
        pair_sum = (a.astype(np.int32) * b[:, c]).reshape(len(a), -1, 2).sum(2)
        positions = np.argwhere(pair_sum != np.clip(pair_sum, -32768, 32767))
        record["clips"] = [
            dict(position=row, channel=2 * k, activation=a[row, 2*k:2*k+2].tolist(),
                 weight=b[2*k:2*k+2, c].tolist(), pair_sum=int(pair_sum[row, k]))
            for row, k in positions.tolist()]
        checked.append(record)
    return dict(rows=len(a), k=len(b), n=b.shape[1], cells=left.y.size, clips=len(events),
                changed=int(np.count_nonzero(delta)), verified=checked, matrix=matrix,
                left_sha256=digest(left.y).hexdigest(), right_sha256=digest(right.y).hexdigest())


def diagnose(guest, family, templates, root, report, *, replay=False):
    counts = report["low"], report["high"]
    neighbours(templates, *counts)
    left, right = [measure(guest, family, templates, root, report, count, replay=replay) for count in counts]
    report["projection"] = audit_pair(left, right, root)
    print(report["node"], report["projection"]["changed"], "integer cells changed", flush=True)


def isolate(args, graphs, directory, prompts, questions, codes, full):
    from arc_exchange import isolate_swaps, run_table

    guest = [args.qemu, "-cpu", "Haswell-v2"]
    widths = np.array([q["choices"] for q in questions], dtype=np.uint8)
    old, new = [select(full[key], codes, widths)[1] for key in ("stock", "perm")]
    sample = int(np.flatnonzero(old != new)[0])
    root = directory / "prefix"
    endpoints = [full[key][sample] for key in ("stock", "perm")]
    templates, report = search(guest, args.family, graphs, root, prompts[sample],
                               questions[sample], codes, endpoints, reuse=args.resume, replay=args.replay)
    report["sample_id"] = sample
    diagnose(guest, args.family, templates, root, report, replay=args.replay)
    table = run_table(guest, args.family, templates, root, report, questions[sample], codes,
                      args.jobs, reuse=args.resume, replay=args.replay)
    report["exchange"] = table
    report["singles"] = isolate_swaps(guest, args.family, templates, root, report, table,
                                      questions[sample], replay=args.replay)
    return report
