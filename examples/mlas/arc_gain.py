"""In a fixed graph, undo one measured pair defect at a time on the first gain."""

from hashlib import sha256
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import onnx
from onnx import helper, numpy_helper

from arc_prefix import diagnose, graph_hash, search
from arc_scores import certify, select, summarize, transition
from audit import check, matmuls
from qworker import VOCAB
from verify import HERE, launch


def events(projection):
    """Fix a total order, including multiple clips that hit one output cell."""
    rows = []
    for group in projection["verified"]:
        for event in group["clips"]:
            a, b = event["activation"], event["weight"]
            total = a[0]*b[0] + a[1]*b[1]
            undo = total - max(-32768, min(32767, total))
            check(total == event["pair_sum"] and undo != 0, "incorrect clipping event")
            rows.append(dict(**event, column=group["column"], undo=undo))
    check(len(rows) == projection["clips"] > 0, "unaccounted clipping events")
    return sorted(rows, key=lambda e: (e["position"], e["column"], e["channel"]))


def instrument(templates, report, path):
    """Interpose one standard Add at the observed projection's int32 output."""
    site = report["low"]
    model = templates.build(site)
    graph = model.graph
    node = matmuls(model)[site]
    i, = [j for j, n in enumerate(graph.node) if n.name == node.name]
    name, = node.output
    names = {key for n in graph.node for key in (*n.input, *n.output)}
    check(not names.intersection({"arc.raw", "arc.adjust"}), "intervention name conflict")
    node.output[0] = "arc.raw"
    graph.node.insert(i+1, helper.make_node("Add", ["arc.raw", "arc.adjust"], [name], name="arc.undo"))
    projection = report["projection"]

    def tensor(key):
        return helper.make_tensor_value_info(key, onnx.TensorProto.INT32,
                                             [1, projection["rows"], projection["n"]])

    graph.input.append(tensor("arc.adjust"))
    graph.output.extend([tensor("arc.raw"), tensor(name)])
    digest = graph_hash(model, path)
    del graph.output[-2:]
    del graph.input[-1]
    del graph.node[i+1]
    graph.node[i].output[0] = name
    check(graph_hash(model, None) == report["steps"][f"prefix-{site}"]["model_sha256"],
          "unaccounted change to intervention graph")
    return digest


def verify_values(observed, spec, report):
    """Validate all outputs, including repeated calls and both diagnostic endpoints."""
    counts = observed["counts"]
    scores, raw, changed = observed["scores"], observed["raw"], observed["changed"]
    p = report["projection"]
    check(counts.ndim == 1 and counts.dtype == np.dtype("<i4") and
          raw.shape == changed.shape == (len(counts), p["rows"], p["n"]) and
          raw.dtype == changed.dtype == np.dtype("<i4") and scores.dtype == np.dtype("<f4") and
          scores.shape == (len(counts), VOCAB), "incorrect diagnostic tensors")
    corrections = spec["corrections"]
    low, high = 0, len(corrections)
    check(counts[:2].tolist() == [low, high], "expected both endpoints")
    check(sha256(raw[0]).hexdigest() == p["left_sha256"] and
          sha256(changed[1]).hexdigest() == p["right_sha256"], "wrong endpoint projection")
    locations = {}
    for i, k in enumerate(counts.tolist()):
        np.testing.assert_array_equal(raw[i], raw[0], strict=True)
        expect = raw[i].astype("<i8")
        for r, c, amount in corrections[:k]:
            expect[r, c] += amount
        # Check the mathematical sum before any narrowing to int32.
        np.testing.assert_array_equal(changed[i].astype("<i8"), expect, strict=True)
        prev = locations.setdefault(k, i)
        check(scores[prev].tobytes() == scores[i].tobytes(), "repeated call changed logits")
        if 2 <= i < len(counts)-2:
            check(high-low > 1 and k == (high+low)//2, "unexpected search step")
            if scores[i, spec["tokens"]].argmax() == spec["gold"]:
                high = k
            else:
                low = k
    check(low+1 == high and counts[-2:].tolist() == [high, low] and
          len(locations)+2 == len(counts), "incomplete reversal check")
    left, right = locations[low], locations[high]
    answers = scores[[0, 1, left, right]][:, spec["tokens"]].argmax(1)
    check((answers == spec["gold"]).tolist() == [False, True, False, True], "expected a gain")
    row, col, amount = corrections[low]
    delta = changed[right].astype("<i8") - changed[left]
    check(np.count_nonzero(delta) == 1 and delta[row, col] == amount, "unexpected integer change")
    return low, left, right


def certify_cell(root, event, before, after, a, b, *, zero=None):
    """Check every word of the neighboring projection snapshots in Lean."""
    r, c = event["position"], event["column"]
    check(event["channel"] % 2 == 0, "unaligned pair")
    with tempfile.TemporaryDirectory(prefix="compare-", dir=root) as tmp:
        a.tofile(Path(tmp) / "activation.u8")
        b.tofile(Path(tmp) / "weights.s8")
        before.tofile(Path(tmp) / "before.i32")
        after.tofile(Path(tmp) / "after.i32")
        args = [*before.shape, len(b)//2, r, c, event["channel"]//2]
        if zero is not None:
            args.append(zero)
        values = json.loads(subprocess.check_output(
            ["lake", "env", "lean", "-DwarningAsError=true", "--run", HERE / "Correction.lean",
             tmp, *map(str, args)], text=True, cwd=HERE.parents[1]))
    check(values == [int(before[r, c]), int(after[r, c]), -event["undo"],
                     *event["activation"], *event["weight"]], "wrong cell or defect")
    return dict(before=values[0], after=values[1], before_sha256=sha256(before).hexdigest(),
                after_sha256=sha256(after).hexdigest())


def intervene(guest, family, templates, root, report, question, prompt, codes, *, reuse=False, replay=False):
    clips = events(report["projection"])
    spec = dict(prompt=prompt, tokens=codes[:question["choices"]], gold=question["gold"],
                columns=report["projection"]["n"],
                corrections=[[e["position"], e["column"], e["undo"]] for e in clips])
    archive = root / "cells.npz"
    with tempfile.TemporaryDirectory(prefix="cell-", dir=root) as tmp:
        graph, config, out = [Path(tmp)/key for key in ["add.onnx", "cells.json", "cells.npz"]]
        run = not replay and not (reuse and archive.is_file())
        digest = instrument(templates, report, graph if run else None)
        if run:
            config.write_text(json.dumps(spec))
            launch(guest, [HERE / "arc_gain_worker.py", graph, config, out, family])
            out.replace(archive)
    with np.load(archive, allow_pickle=False) as data:
        observed = dict(data)
    low, left, right = verify_values(observed, spec, report)
    scores = observed["scores"]
    for row, key in zip(scores[:2], ("low", "high"), strict=True):
        check(row.tobytes() == (root / f"prefix-{report[key]}.f32").read_bytes(),
              "int32 interventions did not reproduce a prefix endpoint")
    folder = root / "cells"
    folder.mkdir(exist_ok=True)
    widths = np.full(len(scores), question["choices"], dtype=np.uint8)
    widths.tofile(folder / "widths.u8")
    scores.tofile(folder / "search.f32")
    records = summarize(folder, "search", scores, [question]*len(scores), codes, widths)
    certify(folder, {"search": records})
    rows = records["rows"]
    event = clips[low]
    site = report["low"]
    with np.load(root / f"prefix-{site}.npz", allow_pickle=False) as data:
        a = data["arr_0"][0]
        zero = int(data["arr_1"])
    zero_rows = np.flatnonzero(np.all(a == zero, axis=1)).tolist()
    is_zero = event["position"] in zero_rows
    b = numpy_helper.to_array(templates.weights[templates.original[site].input[1]])
    certified = certify_cell(root, event, observed["changed"][left], observed["changed"][right],
                             a, b, zero=zero if is_zero else None)
    result = dict(model_sha256=digest, scores=records, counts=observed["counts"].tolist(),
                  left=left, right=right, event=event, **certified,
                  zero_point=zero, centered_zero_rows=zero_rows, verified_zero_row=is_zero,
                  transition=transition(rows[left], rows[right], question["gold"]))
    if family == "qwen25":
        import mercury
        check(question["id"] == "Mercury_407327" and question["gold"] == 3 and
              spec["tokens"] == list(mercury.TOKENS), "unexpected intervention question")
        mercury.bind(report, result, prompt, a, observed)
    return result


def gain(args, graphs, directory, prompts, questions, codes, full):
    from arc_exchange import isolate_swaps, run_table

    guest = [args.qemu, "-cpu", "Haswell-v2"]
    widths = np.array([q["choices"] for q in questions], dtype=np.uint8)
    gold = np.array([q["gold"] for q in questions])
    old, new = [select(full[key], codes, widths)[1] for key in ("stock", "perm")]
    sample = int(np.flatnonzero((old != gold) & (new == gold))[0])
    root = directory / "gain"
    endpoints = [full[key][sample] for key in ("stock", "perm")]
    templates, report = search(guest, args.family, graphs, root, prompts[sample],
                               questions[sample], codes, endpoints, reuse=args.resume,
                               replay=args.replay, gain=True)
    report["sample_id"] = sample
    diagnose(guest, args.family, templates, root, report, replay=args.replay)
    report["cell"] = intervene(guest, args.family, templates, root, report, questions[sample],
                               prompts[sample], codes, reuse=args.resume, replay=args.replay)
    table = run_table(guest, args.family, templates, root, report, questions[sample], codes,
                      args.jobs, reuse=args.resume, replay=args.replay)
    report["exchange"] = table
    report["singles"] = isolate_swaps(guest, args.family, templates, root, report, table,
                                      questions[sample], replay=args.replay)
    return report
