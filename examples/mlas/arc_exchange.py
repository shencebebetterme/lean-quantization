"""Separate the active signed pairs in a projection by disjoint channel swaps."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import filecmp
from itertools import combinations
from pathlib import Path
import tempfile

import numpy as np
from onnx import numpy_helper as nh

from arc_prefix import by_name, graph_hash, run_one
from arc_scores import certify, summarize, transition
from audit import check, matmuls
from qworker import VOCAB


def unsafe(b):
    b = b.astype(np.int16)
    return np.flatnonzero(np.any(abs(b[::2] + b[1::2]) > 128, axis=1)).tolist()


def swaps(b):
    """Choose the closest available swap that makes both affected pairs safe."""
    w = b.astype(np.int16)
    bad = unsafe(w)
    used = set(bad)
    result = {}
    for pair in bad:
        candidates = [(abs(i-j), i, j) for i in (2*pair, 2*pair+1)
                      for j in range(len(w)) if j//2 not in used]
        for _, i, j in sorted(candidates):
            if np.all(abs(w[i ^ 1] + w[j]) <= 128) and np.all(abs(w[j ^ 1] + w[i]) <= 128):
                result[pair] = (i, j)
                used.add(j//2)
                break
        check(pair in result, "no disjoint partner")
    return result


def permute(k, plan, retained):
    p = np.arange(k, dtype="<i8")
    for pair, (i, j) in plan.items():
        if pair not in retained:
            p[i], p[j] = j, i
    return p


def build(templates, site, p):
    model = templates.build(site)
    node = matmuls(model)[site]
    gathered = matmuls(templates.model)[site].input[0]
    gather, = [n for n in model.graph.node if gathered in n.output]
    check(gather.input[0] == node.input[0] and not any(gathered in n.input for n in model.graph.node),
          "expected a dedicated, unused gather")
    table = "arc.exchange.order"
    weights = by_name(model)
    check(table not in weights, "conflicting order name")
    model.graph.initializer.append(nh.from_array(p, name=table))
    gather.input[1] = table
    node.input[0] = gathered
    tensor = weights[node.input[1]]
    tensor.CopyFrom(nh.from_array(nh.to_array(tensor)[p], name=node.input[1]))
    return model


def name(retained):
    return "keep-" + ("-".join(str(2*j) for j in retained) or "none")


def run_table(guest, family, templates, root, report, question, codes, jobs, *, reuse=False, replay=False):
    site = report["low"]
    b = nh.to_array(templates.weights[templates.original[site].input[1]])
    plan = swaps(b)
    events = [r for col in report["projection"]["verified"] for r in col["clips"]]
    check(len(events) == report["projection"]["clips"], "unaccounted clipping in another column")
    active = sorted({r["channel"] // 2 for r in events})
    check(1 <= len(active) <= 3, "unexpected number of active pairs")
    cases = [s for n in range(len(active)+1) for s in combinations(active, n)]
    widths = np.array([question["choices"]], dtype=np.uint8)
    hashes = {}
    with tempfile.TemporaryDirectory(prefix="exchange-", dir=root) as tmp:
        folder = Path(tmp)
        for retained in cases:
            key = name(retained)
            p = permute(len(b), plan, retained)
            check(unsafe(b[p]) == list(retained), "wrong set of unsafe pairs")
            path = folder / f"{key}.onnx"
            needed = not replay and not (reuse and (root / f"{key}.f32").is_file())
            hashes[key] = graph_hash(build(templates, site, p), path if needed else None)

        def run(key):
            final = root / f"{key}.f32"
            graph = folder / f"{key}.onnx"
            if graph.is_file():
                job = folder / final.name
                run_one(guest, family, graph, root / "ids.json", job)
                job.replace(final)

        with ThreadPoolExecutor(max_workers=min(jobs, 3)) as pool:
            list(pool.map(run, hashes))

    records = {}
    for key, model_hash in hashes.items():
        scores = np.fromfile(root / f"{key}.f32", "<f4").reshape(1, VOCAB)
        records[key] = summarize(root, key, scores, [question], codes, widths)
        records[key]["model_sha256"] = model_hash
        print(family, key, "ABCDE"[records[key]["rows"][0]["prediction"]], flush=True)
    certify(root, records)
    for retained, count in [(active, site), ([], site+1)]:
        check(filecmp.cmp(root / f"{name(retained)}.f32", root / f"prefix-{count}.f32", shallow=False),
              "local swaps failed to reproduce a full endpoint")
    return dict(active=[2*i for i in active], swaps=[[2*j, *pair] for j, pair in plan.items()],
                records=records)


def compare_orders(templates, site, old, new):
    """Check that only two table entries and the corresponding weight rows differ."""
    relative = np.argsort(old)[new].astype("<i8")
    moved = np.flatnonzero(relative != np.arange(len(old))).tolist()
    check(len(moved) == 2, "expected one channel swap")
    a, b = build(templates, site, old), build(templates, site, new)
    left, right = by_name(a), by_name(b)
    for key in ("arc.exchange.order", matmuls(a)[site].input[1]):
        np.testing.assert_array_equal(nh.to_array(left[key])[relative], nh.to_array(right[key]), strict=True)
        left[key].CopyFrom(right[key])
    check(a == b, "other graph edits in exchange control")
    return relative, moved


def isolate_swaps(guest, family, templates, root, report, table, question, *, replay=False):
    """Recheck every single remaining pair that changes the all-safe answer."""
    targets = table["records"]
    clean = targets[name([])]["rows"][0]["prediction"]
    altered = [k//2 for k in table["active"] if targets[name([k//2])]["rows"][0]["prediction"] != clean]
    return [isolate_swap(guest, family, templates, root, report, table, question, pair=pair,
                         replay=replay, clean_stored=i > 0) for i, pair in enumerate(altered)]


def isolate_swap(guest, family, templates, root, report, table, question, *, pair, replay, clean_stored):
    from arc_prefix import audit_pair, observe

    site = report["low"]
    targets = table["records"]
    clean = targets[name([])]["rows"][0]
    k = report["projection"]["k"]
    plan = {a//2: (i, j) for a, i, j in table["swaps"]}
    before, after = [permute(k, plan, kept) for kept in [[pair], []]]
    relative, moved = compare_orders(templates, site, before, after)
    values = []
    for key, p in zip([name([pair]), name([])], [before, after], strict=True):
        value = observe(guest, family, build(templates, site, p), site, root, key, report["node"],
                        targets[key]["model_sha256"], replay=replay or (clean_stored and key == name([])))
        np.testing.assert_array_equal(value.order, p, strict=True)
        values.append(value)
    left, right = values
    # The old layout now plays the role of the source for this relative swap.
    evidence = audit_pair(replace(left, order=None), replace(right, order=relative), root, minimum=True)
    matrix = evidence["matrix"]
    check(matrix["initial"] == 1 and matrix["moved"] == matrix["lower_bound"] == 2,
          "expected one unsafe pair and a minimal transposition")
    switch = transition(targets[name([pair])]["rows"][0], clean, question["gold"])
    return dict(channel=2*pair, moved=moved, transition=switch, projection=evidence)
