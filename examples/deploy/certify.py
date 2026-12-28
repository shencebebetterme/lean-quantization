"""Bind real serialized operands, including external tensors, to compiled Lean checks."""
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
from onnx import numpy_helper as nh

from tensors import file_hash, inspect, validate, values
from assets import ROOT

BINARY = ROOT/".lake/build/bin/qorder"


def invoke(*args):
    call = subprocess.run([BINARY, *args], capture_output=True, text=True)
    validate(call.returncode == 0, f"qorder rejected the candidate: {call.stdout} {call.stderr}")
    result = json.loads(call.stdout)
    validate(result["accepted"], "qorder did not accept the candidate")
    return result


def stacked(path, matrices):
    """Single logical K×sum(N) view with bounded Python workspace."""
    k = len(matrices[0])
    n = sum(w.shape[1] for w in matrices)
    width = max(1, 16777216//n)
    with path.open("wb") as f:
        for i in range(0, k, width):
            np.concatenate([m[i:i+width] for m in matrices], axis=1).tofile(f)
    return n


def verify_order(tables, directory):
    results = []
    for key, pairs in tables.items():
        original, target, indices = zip(*pairs, strict=True)
        order = np.frombuffer(key, dtype="<i8")
        k = len(order)
        a, b, order_file = [directory/name for name in ("source.s8", "target.s8", "order.txt")]
        n = stacked(a, original)
        validate(n == stacked(b, target), "unexpected matrix dimensions")
        order_file.write_text(f"{k} {n}\n"+" ".join(map(str, order))+"\n", encoding="ascii")
        result = invoke("--clean", a, b, order_file)
        validate(result["k"] == k and result["n"] == n and result["remaining"] == 0
                 and result["moved"] == int(np.count_nonzero(order != np.arange(k)))
                 and result["moved"] >= result["lower_bound"], "invalid layout result")
        results.append(dict(**result, sites=list(indices), source=file_hash(a),
                            candidate=file_hash(b), table=sha256(key).hexdigest()))
    return results


def verify_shift(parts, directory):
    if not parts:
        return None
    a, b = directory/"signed.bin", directory/"unsigned.bin"
    weights = zeros = 0
    with a.open("wb") as f, b.open("wb") as g:
        for x, y, source_zero, target_zero in parts:
            validate(x.shape == y.shape and source_zero.shape == target_zero.shape,
                     "wrong recoded shape")
            x.tofile(f)
            y.tofile(g)
            source_zero.tofile(f)
            target_zero.tofile(g)
            weights += x.size
            zeros += source_zero.size
    result = invoke("--shift", a, b)
    validate(result["bytes"] == weights+zeros, "wrong recode coverage")
    return dict(**result, source=file_hash(a), candidate=file_hash(b),
                matrices=len(parts), weights=weights, zero_points=zeros)


def verify_target(source, weights, groups, path, *, extensions=False, tmp=None):
    """Re-read the candidate from disk and derive proof inputs from its actual edges."""
    model, ranges = inspect(path, extensions=extensions, candidate=True)
    candidate = values(model.graph, ranges)
    edges = {o: node for node in model.graph.node for o in node.output if o}
    indices = {t.name: t for t in model.graph.initializer}
    tables, shifted = defaultdict(list), []
    for (a, k), sites in groups.items():
        for i in sites:
            src = source.graph.node[i]
            dst = edges[src.output[0]]
            validate(list(dst.input[1:]) == list(src.input[1:]) and len(dst.input) == 4
                     and not dst.attribute and len(dst.output) == 1,
                     "wrong projection operands")
            x, zero = weights[src.input[1]], weights[src.input[3]]
            y, q = candidate[dst.input[1]], candidate[dst.input[3]]
            if y.dtype == np.uint8:
                validate(dst.input[0] == a and q.dtype == np.uint8 and
                         dst.op_type == "MatMulInteger" and not dst.domain,
                         "recoding should preserve activation input")
                shifted.append((x, y, zero, q))
                continue

            validate(y.dtype == np.int8 and q.dtype == np.int8 and np.array_equal(zero, q)
                     and y.shape == x.shape, "changed signed matrix profile")
            if dst.input[0] == a:
                order = np.arange(k, dtype="<i8")
            else:
                gather = edges[dst.input[0]]
                validate(gather.op_type == "Gather" and not gather.domain and gather.input[0] == a
                         and len(gather.attribute) == 1 and gather.attribute[0].name == "axis"
                         and gather.attribute[0].i == -1, "wrong activation gather")
                order = nh.to_array(indices[gather.input[1]])
                validate(order.shape == (k,) and order.dtype == np.dtype("<i8"), "wrong order shape")
            tables[order.tobytes()].append((x, y, i))
    with tempfile.TemporaryDirectory(dir=tmp) as directory:
        return dict(tables=verify_order(tables, Path(directory)),
                    recode=verify_shift(shifted, Path(directory)))


def obstruction(matrices, r):
    """Pack one incompatible column per partner. No matrix is assumed to suffice alone."""
    k = len(matrices[0])
    validate(0 <= r < k, "pivot outside K")
    records = np.zeros(k, dtype=[("left", "i1"), ("right", "i1"), ("column", "<u4")])
    remaining = np.delete(np.arange(k), r)
    offset = 0
    for w in matrices:
        for j in range(0, w.shape[1], 1024):
            chunk = w[:, j:j+1024]
            sample = chunk[remaining]
            bad = abs(sample.astype("i2") + chunk[r]) > 128
            hit = bad.any(axis=1)
            rows = remaining[hit]
            idx = bad[hit].argmax(axis=1)
            records["left"][rows] = chunk[r, idx]
            records["right"][rows] = chunk[rows, idx]
            records["column"][rows] = offset+j+idx
            remaining = remaining[~hit]
            if not len(remaining):
                return records.tobytes()
        offset += w.shape[1]
    raise ValueError(f"row {r} can be paired with {remaining[0]}")


def check_obstruction(model, weights, groups, k, r, directory):
    """Prove the theorem from a small certificate. Bind it to the real matrix separately."""
    sites = sorted(i for (_, width), ids in groups.items() if width == k for i in ids)
    validate(sites, f"missing width {k}")
    matrices = [weights[model.graph.node[i].input[1]] for i in sites]
    data = obstruction(matrices, r)
    w, witness = directory/"all.s8", directory/"partners.bin"
    n = stacked(w, matrices)
    witness.write_bytes(data)
    result = invoke("--isolated", w, str(k), str(n), str(r), witness)

    text = f"""import Quantization.Pair.Isolated
open Quantization.Assignment Quantization.Pair Quantization.Order Quantization.Order.Isolated
set_option maxHeartbeats 20000000
set_option maxRecDepth 50000

namespace NoPartner
def record : Nat := 0x{data[::-1].hex()}

theorem isolated :
    reject {k//2} {n} {r} record = true ∧
    ∀ w, Binds w {k//2} {n} {r} record → ∀ p, Permutation {k} p →
    ∀ z, U8 z → ¬ Dual.Exact w {k//2} {n} p z := by
  have ok : reject {k//2} {n} {r} record = true := by decide +kernel
  exact ⟨ok, fun _ h _ perm _ hz => no_exact ok h perm hz⟩
end NoPartner
"""
    sys.path.insert(0, str(ROOT/"scripts"))
    from linear_replay import replay_module
    module = "IsolatedRow"
    file = directory/f"{module}.lean"
    file.write_text(text, encoding="utf-8")
    subprocess.run(["lake", "env", "lean", "-DwarningAsError=true", "-s65536",
                    f"--root={directory}", "-o", directory/f"{module}.olean", file],
                   check=True, cwd=ROOT)
    proof = replay_module(module, "NoPartner.isolated", directory)
    return dict(**result, k=k, n=n, sites=sites, matrix_sha256=file_hash(w),
                certificate_sha256=file_hash(witness), source_sha256=file_hash(file),
                certificate_bytes=len(data), proof=proof)
