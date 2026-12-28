"""Solve and verify one pair-safe channel table for every group of equal K."""
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import onnx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"avx2"))
from assets import ROOT, digest, write_json
from lower import projections, rewrite, validate


def propose(matrices):
    """Only |b|>64 can participate as the larger magnitude of an unsafe pair."""
    from scipy.optimize import linear_sum_assignment
    k = len(matrices[0])
    cost = np.zeros((k, k), dtype=np.int32)
    for w in matrices:
        columns = np.ascontiguousarray(w.T, dtype="i2")
        for i in np.flatnonzero(np.max(abs(columns), axis=0) > 64):
            c = columns[np.flatnonzero(abs(columns[:, i]) > 64)]
            bad = abs(c + c[:, i:i+1]) > 128
            # If both endpoints are hot, charge the smaller index only.
            bad[:, :i] &= abs(c[:, :i]) <= 64
            cost[i] += bad.sum(axis=0).astype("i4")
    edges = cost[::2, 1::2] + cost[1::2, ::2].T
    # Lexicographically minimize the number of unsafe entries and then moved odd rows.
    ids = np.arange(k//2)
    _, perm = linear_sum_assignment(edges*(k//2 + 1) + (ids[None, :] != ids[:, None]))
    order = np.arange(k, dtype=np.int64)
    order[1::2] = 2*perm+1
    return order


def by_width(model):
    w, groups = projections(model)
    result = {}
    for (_, _, k), indexes in groups.items():
        result.setdefault(k, []).extend(indexes)
    validate(set(result) == {896, 4864} and len(groups) == 96 and
             sum(map(len, result.values())) == 168, "unexpected Qwen projection profile")
    return w, groups, result


def orders(model, regenerate=False):
    w, groups, widths = by_width(model)
    by_k = {}
    for k, indices in widths.items():
        matrices = [w[model.graph.node[i].input[1]] for i in indices]
        if regenerate:
            by_k[k] = propose(matrices)
        else:
            plan = Path(__file__).resolve().parent/f"order-{k}.txt"
            by_k[k] = np.array(list(map(int, plan.read_text(encoding="ascii").split())), "i8")
        validate(np.array_equal(np.sort(by_k[k]), np.arange(k)), f"bad order for K={k}")
    return {idx[0]: by_k[k] for (_, _, k), idx in groups.items()}


def check(source, candidate_path, out, plan, binary=None):
    """Bind both row-major matrices and the actual Gather indices to qorder."""
    binary = binary or ROOT/".lake/build/bin/qorder"
    expected = rewrite(source, orders=plan, share_orders=True)
    target = onnx.load(candidate_path)
    validate(expected.SerializeToString(deterministic=True)
             == target.SerializeToString(deterministic=True), "unexpected model rewrite")
    del expected
    w, groups, widths = by_width(source)
    candidate = {x.name: onnx.numpy_helper.to_array(x) for x in target.graph.initializer}
    producers = {name: node for node in target.graph.node for name in node.output}
    tables = set()
    cleared = []
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        a, b, cert = (Path(tmp)/key for key in ["source.bin", "ordered.bin", "order.txt"])
        for k, indices in widths.items():
            original, result, order = [], [], None
            for i in indices:
                node = source.graph.node[i]
                actual = producers[node.output[0]]
                gather = producers[actual.input[0]]
                validate(gather.op_type == "Gather" and gather.input[0] == node.input[0],
                         "wrong gather input")
                key = gather.input[1]
                tables.add(key)
                if order is None:
                    order = candidate[key]
                validate(np.array_equal(candidate[key], order), "different orders with same K")
                original.append(w[node.input[1]])
                result.append(candidate[actual.input[1]])

            n = sum(x.shape[1] for x in original)
            np.concatenate(original, axis=1).tofile(a)
            np.concatenate(result, axis=1).tofile(b)
            cert.write_text(f"{k} {n}\n" + " ".join(map(str, order)) + "\n", encoding="ascii")
            run = subprocess.run([binary, a, b, cert], text=True, capture_output=True)
            validate(run.returncode == 0, f"qorder rejected K={k}: {run.stdout} {run.stderr}")
            proof = json.loads(run.stdout)
            validate(proof["accepted"] and proof["k"] == k and proof["n"] == n and
                     proof["remaining"] == 0 and proof["moved"] == proof["lower_bound"],
                     "unexpected qorder result")
            cleared.append(dict(**proof, sites=len(indices), indices=indices,
                                source_sha256=digest(a), candidate_sha256=digest(b),
                                table_sha256=sha256(order.astype("<i8").tobytes()).hexdigest()))
    validate(len(tables) == 2, "expected exactly two distinct index initializers")
    info = dict(tables=cleared, groups=len(groups), rewritten_sha256=digest(candidate_path),
                bytes=sum(t["n"]*t["k"] for t in cleared))
    write_json(out/"layout.json", info)
    return info
