"""Untrusted even-to-odd assignment generator. Each proposal goes through qassign."""
import json
from pathlib import Path
import subprocess

import numpy as np

from lower import projections, validate


def costs(w):
    """[even, odd] → count of output channels with an unsafe pair."""
    m = w.shape[0] // 2
    even, odd = w[::2].astype(np.int16), w[1::2].astype(np.int16)
    result = np.empty((m, m), np.int64)
    # Bound scratch space, including for a joint (Q|K|V) channel set.
    batch = max(1, 8_000_000 // odd.size)
    for i in range(0, m, batch):
        sums = even[i:i+batch, None, :] + odd[None, :, :]
        result[i:i+batch] = (np.abs(sums) > 128).sum(axis=2)
    return result


def propose(cost):
    """Compute integer dual potentials via difference constraints on matching edges."""
    from scipy.optimize import linear_sum_assignment
    rows, p = linear_sum_assignment(cost)
    m = len(p)
    matched = cost[rows, p]
    edges = cost[:, p] - matched
    u = np.zeros(m, np.int64)
    for _ in range(m):
        nxt = np.minimum(u, np.min(edges + u, axis=1))
        if np.array_equal(u, nxt):
            break
        u = nxt
    v = np.empty_like(u)
    v[p] = matched - u
    validate(np.all(u[:, None] + v[None, :] <= cost), "failed to produce feasible potentials")
    return p, u, v


def verify(w, binary, out, generate):
    validate(w.dtype == np.int8, "expected signed bytes")
    k, n = w.shape
    raw = out / "weights.bin"
    cert = out / "certificate.txt"
    if generate:
        out.mkdir(parents=True, exist_ok=True)
        raw.write_bytes(w.tobytes())
        p, u, v = propose(costs(w))
        cert.write_text("".join(" ".join(map(str, line)) + "\n"
                                for line in ((k, n), p, u, v)), encoding="ascii")
    validate(raw.read_bytes() == w.tobytes(), f"matrix mismatch at {out}")
    result = subprocess.run([binary, raw, cert], capture_output=True, text=True)
    validate(result.returncode == 0, "rejected certificate " + result.stdout + result.stderr)
    record = json.loads(result.stdout)
    validate(record["optimal"] and (record["k"], record["n"]) == (k, n), "bad verifier output")
    p = np.array(list(map(int, cert.read_text(encoding="ascii").splitlines()[1].split())))
    order = np.arange(k)
    order[1::2] = 2*p + 1
    validate(np.array_equal(np.sort(order), np.arange(k)), "invalid order")
    return record, order


def optimize(model, out, generate=True, binary=None):
    """Use one Gather per input, minimizing the total sparse side work across its projections."""
    binary = binary or Path(__file__).resolve().parents[2] / ".lake/build/bin/qassign"
    matrices, groups = projections(model)
    records = []
    orders = {}
    for indices in groups.values():
        w = np.concatenate([matrices[model.graph.node[i].input[1]] for i in indices], axis=1)
        summary, order = verify(w, binary, out / str(indices[0]), generate)
        orders[indices[0]] = order
        ordered = w[order].astype(np.int16)
        count = np.count_nonzero(np.abs(ordered[::2] + ordered[1::2]) > 128)
        validate(int(count) == summary["cost"], "disagreement with certified cost")
        records.append(dict(indices=indices, order=order.tolist(), **summary))
    report = {"groups": records,
              "identity_cost": sum(r["identity_cost"] for r in records),
              "cost": sum(r["cost"] for r in records)}
    if generate:
        (out / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="ascii")
    else:
        validate(json.loads((out / "report.json").read_text()) == report, "report mismatch")
    return orders, report
