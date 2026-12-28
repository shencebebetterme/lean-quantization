#!/usr/bin/env python3
"""Replay full signed ONNX weight matrices and zero-risk order optima in Lean and Nanoda."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

import orders
from packed_export import Export, MODULE

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.replay import CONFIG, confirm


def literal(items):
    # Lean may use elaborator-generated lets for long list literals.
    # The export reader only accepts explicit cons, nil and append.
    if len(items) > 32:
        mid = len(items) // 2
        return f"(List.append {literal(items[:mid])} {literal(items[mid:])})"
    return "[" + ", ".join(map(str, items)) + "]"


def encode(row):
    import numpy as np

    chunks = []
    for start in range(0, len(row), 512):
        part = row[start:start + 512]
        biased = (part.astype(np.int16) + 128).astype(np.uint8)
        bits = np.zeros((len(part), 10), np.uint8)
        bits[:, :8] = np.unpackbits(biased[:, None], axis=1, bitorder="little")
        chunks.append("0x" + np.packbits(bits, bitorder="little")[::-1].tobytes().hex())
    return f"(assemble {literal(chunks)})"


def parameters(w, proof):
    k, n = w.shape
    if (proof["k"], proof["n"]) != (k, n):
        raise ValueError("certificate dimensions differ from the matrix")

    def integer(x, minimum=None):
        if type(x) is not int or (minimum is not None and x < minimum):
            raise ValueError("certificate requires integers in range")
        return x

    def index(i):
        if integer(i, 0) >= k:
            raise ValueError("row index outside the matrix")
        return i

    def unique(entries):
        if len(set(entries)) != len(entries):
            raise ValueError("duplicate certificate index")
        return entries

    scale = integer(proof["scale"], 0)
    moves = [(index(i), index(j)) for i, j in proof["moves"]]
    unique([i for i, _ in moves])
    prices = [(index(i), integer(v)) for i, v in proof["vertex"]]
    support = set(unique([i for i, _ in prices]))
    cuts = []
    for c in proof["cuts"]:
        members = unique([index(i) for i in c["members"]])
        support.update(members)
        cuts.append(f'({integer(c["price"], 0)}, {literal(members)})')
    pairs = sorted({i // 2 for i in support})
    cert = f"⟨{scale}, {literal(pairs)}, {literal(prices)}, {literal(cuts)}⟩"
    risk, bad = orders.costs(w)
    bound = 2 if bad == 1 else bad
    summary = dict(k=k, n=n, initial=risk, bad_pairs=bad, permutation_bound=bound)
    if scale:
        order = orders.expand(k, moves)
        opt = sum(i != j for i, j in enumerate(order))
        if opt < bound:
            raise ValueError("claimed movement is below the elementary bound")
        summary.update(kind="Strict" if opt > bound else "Claim", moved=opt)
    elif moves:
        raise ValueError("unexpected permutation for an infeasibility proof")
    else:
        summary.update(kind="Impossible")
    return summary, literal(moves), cert


def source(w, summary, moves, cert):
    k, n = w.shape
    chunks = literal([literal([encode(row) for row in w[i:i + 32]]) for i in range(0, k, 32)])
    head = f"""import Quantization.Pair.OrderPackedDual

namespace {MODULE}
open Quantization.Order.SIMD

set_option maxHeartbeats 20000000
set_option maxRecDepth 16384

noncomputable def chunks : List (List Nat) := {chunks}
"""
    args = f"{k // 2} {n} chunks"
    kind = summary["kind"]
    roots = [MODULE + ".checked"]
    if kind in ("Strict", "Impossible"):
        head += f"noncomputable def certificate : Sparse := {cert}\n"
    if kind == "Impossible":
        body = f"""
theorem checked : Impossible {args} :=
  impossible (s := certificate) (by decide +kernel)
"""
    else:
        args += " updates"
        claim = "tight (by decide +kernel) (by decide +kernel)"
        if kind == "Strict":
            claim = "strict (verified (s := certificate) (by decide +kernel)) (by decide +kernel)"
        numbers = f"{summary['bad_pairs']} {summary['moved']}"
        parent = "Claim"
        if kind == "Layout":
            claim = "assigned (by decide +kernel)"
            numbers, parent = str(summary["moved"]), "Layout"
        roots.append(MODULE + ".rewritten")
        body = f"""noncomputable def updates : List (Nat × Nat) := {moves}

theorem checked : {kind} {args} {numbers} :=
  {claim}

theorem rewritten : Rewritten {args} :=
  {parent}.rewrites checked{'.1' if kind == 'Strict' else ''}
"""
    return head + body + f"\nend {MODULE}\n", roots


def run(directory, *args, stdin=None, stdout=subprocess.PIPE):
    env = dict(os.environ, LEAN_PATH=str(directory), LEAN_NUM_THREADS="1")
    result = subprocess.run(["lake", "env", *args], cwd=ROOT, env=env,
                            stdin=stdin, stdout=stdout, stderr=subprocess.PIPE)
    if result.returncode or result.stderr.strip():
        log = result.stderr or result.stdout or b"(no diagnostic)"
        raise ValueError(f"{args[0]} failed ({result.returncode})\n{log.decode(errors='replace')[:1600]}")
    return result.stdout


def compare_buffers(folder, original, candidate):
    for key, array in (("original", original), ("rewritten", candidate)):
        if array is not None:
            path = folder / f"{key}.s8"
            if path.stat().st_size != array.nbytes or path.read_bytes() != array.tobytes():
                raise ValueError(f"checked bytes differ from {path}")


def prove(directory, w, proof, args, compare=None):
    summary, moves, cert = args
    src = directory / f"{MODULE}.lean"
    text, roots = source(w, summary, moves, cert)
    src.write_text(text, encoding="utf-8")
    run(directory, "lean", "-s65536", "-DwarningAsError=true", f"--root={directory}",
        "-o", src.with_suffix(".olean"), src)
    run(directory, "leanchecker", MODULE)
    config = directory / "nanoda.json"
    config.write_text(json.dumps(CONFIG), encoding="utf-8")
    with (directory / "export.jsonl").open("w+b") as stream:
        run(directory, "leanexport", MODULE, "--", *roots, stdout=stream)
        stream.seek(0)
        confirm(stream, roots)
        stream.seek(0)
        candidate = Export(stream).confirm(w, proof, summary["kind"])
        stream.seek(0)
        log = run(directory, "nanoda_bin", config, stdin=stream).decode()
    match = re.search(r"Checked ([0-9]+) declarations with no errors", log)
    if not match or int(match[1]) < len(roots):
        raise ValueError(f"incomplete Nanoda replay\n{log[-1000:]}")
    result = dict(**summary, roots=roots, leanchecker=True, export_bytes_equal=True,
                  nanoda_declarations=int(match[1]))
    if compare is not None:
        compare_buffers(compare, w, candidate)
        result["artifacts_equal"] = True
    if candidate is not None:
        result["rewritten_sha256"] = orders.digest(candidate)
    return result


def layout(directory, w, moves):
    """Certify one site of a shared table, without a claim of local optimality."""
    proof = dict(k=w.shape[0], n=w.shape[1], scale=1, vertex=[], cuts=[], moves=moves)
    args = parameters(w, proof)
    args[0]["kind"] = "Layout"
    return prove(directory, w, proof, args)


def select(model_path, archive):
    import onnx

    group = archive["group"]
    nodes = set(archive["nodes"])
    if (group not in ("activation", "width", "individual", "partition") or
            any(type(i) is not int for i in nodes) or archive["nodes"] != sorted(nodes)):
        raise ValueError("invalid archive selection")
    if archive["schema"] != orders.SCHEMA or orders.file_hash(model_path) != archive["model_sha256"]:
        raise ValueError("archive does not match this model")
    model = onnx.load(model_path, load_external_data=False)
    policy = "individual" if group == "partition" else group
    groups, _ = orders.jobs(model, policy, nodes, model_path.parent)
    records = archive["groups"]
    if any(type(i) is not int for r in records for i in r["indices"]):
        raise ValueError("non-integer node index")
    if group == "partition":
        groups = orders.partition(groups, records)
    if [[i for i, _ in g] for g in groups] != [r["indices"] for r in records]:
        raise ValueError("model grouping differs from the archive")
    return list(zip(groups, records))


def check_groups(groups, check, jobs):
    """Start larger independent matrices first, then return results in archive order."""
    if type(jobs) is not int or jobs <= 0:
        raise ValueError("expected a positive worker count")
    if jobs == 1:
        return [check(i, group) for i, group in enumerate(groups)]
    indices = sorted(range(len(groups)),
                     key=lambda i: sum(t.dims[0] * t.dims[1] for _, t in groups[i]), reverse=True)
    result = [None] * len(groups)
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        work = {pool.submit(check, i, groups[i]): i for i in indices}
        try:
            for future in as_completed(work):
                result[work[future]] = future.result()
        finally:
            for future in work:
                future.cancel()
    return result


def replay(model_path, archive, anchors=None, all_groups=False, keep=None, compare=None, jobs=1):
    groups = select(model_path, archive)
    if anchors:
        found = {record["indices"][0] for _, record in groups}
        if not set(anchors) <= found or len(set(anchors)) != len(anchors):
            raise ValueError("missing or repeated anchor node")
        groups = [(g, r) for g, r in groups if r["indices"][0] in anchors]

    def check(i, group):
        record = groups[i][1]
        anchor = record["indices"][0]
        w = orders.concatenate(group, model_path.parent)
        if orders.digest(w) != record["weights_sha256"]:
            raise ValueError(f"matrix bytes differ from the archive at node {anchor}")
        proof = record["proof"]
        args = parameters(w, proof)
        if not anchors and not all_groups and args[0]["kind"] == "Claim":
            return None
        print(f"Checking {record['indices']} {w.shape} {args[0]['kind']}", file=sys.stderr, flush=True)
        actual = compare / str(anchor) if compare else None
        if keep:
            folder = keep / str(anchor)
            folder.mkdir(parents=True, exist_ok=False)
            result = prove(folder, w, proof, args, actual)
        else:
            with tempfile.TemporaryDirectory() as tmp:
                result = prove(Path(tmp), w, proof, args, actual)
        return dict(indices=record["indices"], weights_sha256=record["weights_sha256"], **result)

    reports = check_groups([g for g, _ in groups], check, jobs)
    results = [r for r in reports if r is not None]
    if not results:
        raise ValueError("no strict optima or infeasibility certificates found, use --anchors or --all")
    return dict(model_sha256=archive["model_sha256"], group=archive["group"], groups=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("certificates", type=Path, help="proof archive from orders.py")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--anchors", type=int, nargs="+", help="only these group anchors")
    mode.add_argument("--all", action="store_true", help="also replay optima at the elementary bound")
    parser.add_argument("--keep", type=Path, help="new directory for weight literals and proof exports")
    parser.add_argument("--compare", type=Path, help="also check raw .s8 files from orders.py --artifacts")
    parser.add_argument("--jobs", type=int, default=1, help="independent replay workers (default 1)")
    args = parser.parse_args()
    keep = args.keep.resolve() if args.keep else None
    if keep and keep.exists():
        parser.error("--keep requires a new directory")
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    archive = json.loads(args.certificates.read_text(encoding="utf-8"))
    subprocess.run(["lake", "--wfail", "build", "Quantization.Pair.OrderPackedDual"],
                   cwd=ROOT, check=True, stdout=sys.stderr)
    result = replay(args.model, archive, args.anchors, args.all, keep, args.compare, args.jobs)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
