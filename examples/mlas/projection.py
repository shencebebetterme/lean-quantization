"""Bind a signed projection column to its two actual integer executions."""

from dataclasses import dataclass
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from onnx import helper, numpy_helper

from audit import check
from verify import HERE, sha256

QUERY = "/model/layers.0/attn/q_proj/MatMul_quant"


@dataclass(frozen=True)
class Query:
    source: str
    a: np.ndarray
    b: np.ndarray
    zero: int
    y: np.ndarray
    order: np.ndarray | None


def capture(model, weights, values, name=QUERY):
    node, = [n for n in model.graph.node if n.name == name]
    x, w, z, _ = node.input
    producer, = [n for n in model.graph.node if x in n.output]
    source, order = x, None
    if producer.op_type == "Gather":
        check({t.name: helper.get_attribute_value(t) for t in producer.attribute} == {"axis": -1},
              "unexpected activation gather")
        source, index = producer.input
        order = numpy_helper.to_array(weights[index]).copy()
    return Query(source, values[x][0][0], numpy_helper.to_array(weights[w]).copy(),
                 int(values[z][0]), values[node.output[0]][0][0], order)


def certify_matrix(stock, perm, work, *, minimum=False):
    """Check the complete signed weight matrix for arbitrary activation rows."""
    k, n = stock.b.shape
    with tempfile.TemporaryDirectory(prefix="matrix-", dir=work) as tmp:
        before, after, plan = [Path(tmp) / f for f in ("original.s8", "reordered.s8", "order.txt")]
        stock.b.tofile(before)
        perm.b.tofile(after)
        plan.write_text(f"{k} {n}\n" + " ".join(map(str, perm.order)) + "\n", encoding="ascii")
        flags = [] if minimum else ["--clean"]
        verdict = json.loads(subprocess.check_output(
            [HERE.parents[1] / ".lake/build/bin/qorder", *flags, before, after, plan], text=True))
        check(verdict["accepted"] and (verdict["k"], verdict["n"]) == (k, n) and
              verdict["remaining"] == 0, "unexpected order certificate")
        if minimum:
            w = stock.b.astype(np.int16)
            (r, c), = np.argwhere(abs(w[::2] + w[1::2]) > 128).tolist()
            signed = json.loads(subprocess.check_output(
                ["lake", "env", "lean", "-DwarningAsError=true", "--run", HERE / "OnePair.lean",
                 before, after, plan, str(r), str(c)], text=True, cwd=HERE.parents[1]))
            check(signed == w[2*r:2*r+2, c].tolist(), "unexpected single-pair witness")
            verdict["sole_pair"] = dict(channel=2*r, column=c, weights=signed)
        return dict(**verdict, before_sha256=sha256(before), after_sha256=sha256(after),
                    order_sha256=sha256(plan))


def certify_column(stock, perm, column, work):
    p = perm.order
    rows, k = stock.a.shape
    check(stock.order is None and p is not None and stock.source == perm.source, "unexpected Gather inputs")
    check(stock.zero == perm.zero and k % 2 == 0 and stock.b.shape[0] == k and
          stock.y.shape == perm.y.shape == (rows, stock.b.shape[1]) and 0 <= column < stock.b.shape[1],
          "unexpected matrix extents or zero point")
    np.testing.assert_array_equal(np.sort(p), np.arange(k, dtype="<i8"), strict=True)
    np.testing.assert_array_equal(stock.a[:, p], perm.a, strict=True)
    np.testing.assert_array_equal(stock.b[p], perm.b, strict=True)
    raw, clean = stock.y[:, column], perm.y[:, column]
    arrays = {"a.u8": stock.a, "b.s8": stock.b[:, column], "ap.u8": perm.a, "bp.s8": perm.b[:, column],
              "order.u32": p.astype("<u4"), "raw.i32": raw, "clean.i32": clean}
    with tempfile.TemporaryDirectory(prefix="column-", dir=work) as tmp:
        root = Path(tmp)
        for name, data in arrays.items():
            data.tofile(root / name)
        hashes = {name: sha256(root / name) for name in arrays}
        result = subprocess.check_output(
            ["lake", "env", "lean", "-DwarningAsError=true", "--run", HERE / "Projection.lean",
             root, str(rows), str(k // 2), str(stock.zero)], cwd=HERE.parents[1], text=True)
    delta = json.loads(result)
    check(delta == (raw.astype(np.int64) - clean).tolist(), "mismatch with the certified dots")
    return dict(column=column, zero=stock.zero, raw=raw.tolist(), clean=clean.tolist(),
                deltas=delta, input_sha256=hashes)


def certify(stock, perm, work):
    check(stock.zero == 136 and stock.a.shape == (19, 1024) and stock.b.shape == (1024, 2048),
          "unexpected query dimensions or zero point")
    record = certify_column(stock, perm, 856, work)
    changed = np.flatnonzero(np.any(stock.y != perm.y, axis=0))
    check(changed.tolist() == [856], "expected a single changed query column during prefill")
    products = stock.a.astype(np.int32) * stock.b[:, 856]
    pairs = products.reshape(19, 512, 2).sum(2)
    events = np.argwhere(pairs != pairs.clip(-32768, 32767))
    check(events.tolist() == [[i, 3] for i in (0, 10, 12, 15, 17)], "unexpected clipping locations")
    print("Lean verified all 19 prefill rows of query column 856", flush=True)
    return dict(projection=QUERY, **record, channels=[6, 7], weights=stock.b[6:8, 856].tolist(),
                activations=stock.a[:, 6:8].tolist(), pair_sums=pairs[:, 3].tolist())
