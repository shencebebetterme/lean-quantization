#!/usr/bin/env python3
"""Find or replay minimum-movement, zero-risk orders for ONNX MatMulInteger weights."""

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile


HERE = Path(__file__).resolve().parent
CHECKER = HERE.parents[1] / ".lake/build/bin/qorderdual"
SCHEMA = "order-dual-v1"


def file_hash(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def digest(w):
    return hashlib.sha256(memoryview(w).cast("B")).hexdigest()


def tensor_array(tensor, base):
    # Loading external tensor data changes the TensorProto. Read a copy
    # to keep memory proportional to the current set of weight blocks.
    import onnx

    if onnx.external_data_helper.uses_external_data(tensor):
        tensor = deepcopy(tensor)
    return onnx.numpy_helper.to_array(tensor, base_dir=str(base))


def jobs(model, group, nodes, base="."):
    """Only top-level constant symmetric signed matrices qualify for a plan."""
    import numpy as np
    import onnx

    inputs = {t.name for t in model.graph.input}
    tensors = {t.name: t for t in model.graph.initializer if t.name not in inputs}
    groups, skipped = {}, []
    for i, node in enumerate(model.graph.node):
        if nodes and i not in nodes:
            continue
        if node.op_type != "MatMulInteger" or node.domain not in ("", "ai.onnx"):
            continue
        if len(node.input) not in (2, 3, 4):
            raise ValueError(f"invalid MatMulInteger input count at {i}")
        a, b, az, bz = (list(node.input) + ["", ""])[:4]
        t = tensors.get(b)
        reason = None
        if t is None:
            reason = "dynamic weight"
        elif t.data_type != onnx.TensorProto.INT8 or len(t.dims) != 2:
            reason = "weight is not a signed int8 matrix"
        elif not 0 < t.dims[0] <= 16384 or t.dims[0] % 2 or t.dims[1] <= 0:
            reason = "unsupported K or N"
        elif bz and (bz not in tensors or tensors[bz].data_type != onnx.TensorProto.INT8 or
                     tuple(tensors[bz].dims) not in ((), (1,), (t.dims[1],)) or
                     np.any(tensor_array(tensors[bz], base))):
            reason = "unsupported weight zero point"
        if reason is not None:
            skipped.append(dict(index=i, reason=reason))
            continue
        key = {"activation": (a, az, t.dims[0]), "width": t.dims[0], "individual": i}[group]
        groups.setdefault(key, []).append((i, t))
    selected = {i for group in groups.values() for i, _ in group}
    if nodes and nodes != selected:
        raise ValueError(f"unavailable or unsupported graph nodes {sorted(nodes - selected)}")
    if not selected:
        raise ValueError("no eligible MatMulInteger nodes")
    return list(groups.values()), skipped


def concatenate(group, base="."):
    """Group columns in graph order, verifying every slice against the ONNX initializer."""
    import numpy as np

    k = group[0][1].dims[0]
    w = np.empty((k, sum(t.dims[1] for _, t in group)), dtype=np.int8)
    start = 0
    for i, tensor in group:
        b = tensor_array(tensor, base)
        end = start + b.shape[1]
        w[:, start:end] = b
        if not np.array_equal(w[:, start:end], b):
            raise ValueError(f"weight bytes changed during concatenation at node {i}")
        start = end
    return w


def partition(groups, records):
    """Check that a recorded partition uses every eligible matrix exactly once."""
    by_id = {i: tensor for group in groups for i, tensor in group}
    planned = []
    for entry in records:
        group = []
        for i in entry["indices"]:
            if type(i) is not int or i not in by_id:
                raise ValueError("repeated or unavailable projection")
            group.append((i, by_id.pop(i)))
        if len({t.dims[0] for _, t in group}) != 1:
            raise ValueError("empty group or different K dimensions")
        planned.append(group)
    if by_id:
        raise ValueError("partition omitted eligible projections")
    return planned


def costs(w):
    import numpy as np

    initial = 0
    bad = np.zeros(len(w) // 2, dtype=bool)
    for start in range(0, w.shape[1], 2048):
        b = w[:, start:start + 2048]
        risk = np.abs(b[::2].astype(np.int16) + b[1::2]) > 128
        initial += int(risk.sum())
        bad |= risk.any(axis=1)
    return initial, int(bad.sum())


def expand(k, moves):
    order = list(range(k))
    for i, j in moves:
        if type(i) is not int or type(j) is not int or not 0 <= i < k or not 0 <= j < k:
            raise ValueError("slot outside the order")
        order[i] = j
    if sorted(order) != list(range(k)):
        raise ValueError("not a permutation")
    return order


def verify(w, proof, directory, checker=CHECKER):
    import numpy as np

    if [proof["k"], proof["n"]] != list(w.shape):
        raise ValueError("certificate shape differs from the selected matrix")
    src, dst, cert = (directory / name for name in ("original.s8", "rewritten.s8", "proof.json"))
    w.tofile(src)
    cert.write_text(json.dumps(proof, separators=(",", ":")) + "\n")
    scale = proof["scale"]
    if scale:
        order = expand(len(w), proof["moves"])
        with dst.open("wb") as stream:
            for i in range(0, len(w), 64):
                w[order[i:i + 64]].tofile(stream)
        args = [src, dst]
    else:
        args = ["--refute", src]
    run = subprocess.run([checker, *args, cert], capture_output=True, text=True)
    if run.returncode or run.stderr:
        raise ValueError(f"{checker} rejected proof ({run.returncode}) {run.stderr.strip()}")
    out = json.loads(run.stdout)
    initial, bad = costs(w)
    dual = sum(v for i, v in proof["vertex"]) + sum(c["price"] for c in proof["cuts"])
    expected = dict(k=len(w), n=w.shape[1], scale=scale, initial=initial, bad_pairs=bad,
                    odd_cuts=len(proof["cuts"]), scaled_dual=dual,
                    permutation_bound=2 if bad == 1 else bad)
    if scale:
        candidate = np.memmap(dst, mode="r", dtype=np.int8, shape=w.shape)
        moved = sum(i != j for i, j in enumerate(order))
        if costs(candidate) != (0, 0) or dual != scale*moved or moved < expected["permutation_bound"]:
            raise ValueError("inconsistent clean order or movement bound")
        expected.update(status="optimal", order=order, moved=moved, remaining=0)
    else:
        if dual <= 0 or proof["moves"]:
            raise ValueError("inconsistent infeasibility proof")
        expected.update(status="infeasible")
    if out != expected:
        raise ValueError("Lean and Python reports disagree")
    if scale:
        out["rewritten_sha256"] = digest(candidate)
    return out


def check_one(group, record, checker, artifacts, base="."):
    indices = [i for i, _ in group]
    w = concatenate(group, base)
    identity = dict(indices=indices, weights_sha256=digest(w))
    if record is None:
        from zero_cost import propose
        proof, _ = propose(w)
        record = dict(**identity, proof=proof)
    elif {k: record[k] for k in identity} != identity:
        raise ValueError(f"certificate indices or bytes differ for {indices}")
    if artifacts:
        directory = artifacts / str(indices[0])
        directory.mkdir(parents=True, exist_ok=False)
        out = verify(w, record["proof"], directory, checker)
    else:
        with tempfile.TemporaryDirectory() as tmp:
            out = verify(w, record["proof"], Path(tmp), checker)
    return dict(**identity, **out), record


def summarize(groups):
    ok = [g for g in groups if g["status"] == "optimal"]
    strict = [g["indices"] for g in ok if g["moved"] > g["permutation_bound"]]
    return dict(groups=len(groups), sites=sum(len(g["indices"]) for g in groups),
                weights=sum(g["k"]*g["n"] for g in groups),
                initial=sum(g["initial"] for g in groups),
                infeasible=len(groups) - len(ok), optimal=len(ok),
                optimal_slots=sum(g["k"] for g in ok),
                optimal_bad_pairs=sum(g["bad_pairs"] for g in ok),
                optimal_permutation_bound=sum(g["permutation_bound"] for g in ok),
                optimal_moved=sum(g["moved"] for g in ok), strict=strict)


def save(path, data):
    def encode(x):
        return json.dumps(x, separators=(",", ":"))
    if "groups" in data:
        header = {k: v for k, v in data.items() if k != "groups"}
        rows = ",\n".join(encode(g) for g in data["groups"])
        text = encode(header)[:-1] + ',"groups":[\n' + rows + '\n]}'
    else:
        text = encode(data)
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(text + "\n", encoding="utf-8")


def main():
    import onnx

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("plan", type=Path)
    parser.add_argument("--group", choices=("activation", "individual", "width", "partition"),
                        default="activation", help="partition replays explicit groups in an archive")
    parser.add_argument("--nodes", type=int, nargs="+", help="only these original ONNX graph node indices")
    parser.add_argument("--checker", type=Path, default=CHECKER)
    parser.add_argument("--artifacts", type=Path, help="keep matrices and certificates per group")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--certificates", type=Path, help="replay an existing proof archive")
    mode.add_argument("--save-certificates", type=Path, help="save a checked proof archive")
    args = parser.parse_args()
    paths = [p.resolve() for p in (args.model, args.plan, args.save_certificates, args.certificates) if p]
    if len(paths) != len(set(paths)):
        parser.error("use distinct files for the model, plan and proofs")
    nodes = set(args.nodes or [])
    header = dict(schema=SCHEMA, model_sha256=file_hash(args.model), group=args.group, nodes=sorted(nodes))
    model = onnx.load(args.model, load_external_data=False)
    if args.group == "partition" and not args.certificates:
        parser.error("--group partition requires --certificates")
    policy = "individual" if args.group == "partition" else args.group
    groups, skipped = jobs(model, policy, nodes, args.model.parent)
    records = [None]*len(groups)
    if args.certificates:
        archive = json.loads(args.certificates.read_text(encoding="utf-8"))
        records = archive["groups"]
        if args.group == "partition":
            groups = partition(groups, records)
        if {k: archive[k] for k in header} != header or len(records) != len(groups):
            parser.error("certificate model, selection or group count differs")
    plan, checked = [], []
    for g, record in zip(groups, records):
        result, entry = check_one(g, record, args.checker, args.artifacts, args.model.parent)
        plan.append(result)
        checked.append(entry)
    summary = summarize(plan)
    save(args.plan, dict(**header, groups=plan, skipped=skipped, summary=summary))
    if args.save_certificates:
        save(args.save_certificates, dict(**header, groups=checked))
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
