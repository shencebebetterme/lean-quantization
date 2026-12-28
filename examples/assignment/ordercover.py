#!/usr/bin/env python3
"""Certify minimum total table movement over all assignments of indivisible ONNX sites."""

import argparse
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import onnx

import orders

SCHEMA = "order-cover-v1"


def choose(sites, base):
    """Build a proposal using only edges between rows of initially risky pairs.

    This is sufficient for a table that moves exactly one slot of each
    such pair. A single bad pair needs a donor. Search isolated rows for
    a partition into two tables if all sites together are infeasible.
    """
    import zero_cost as z

    k = sites[0][0][1].dims[0]
    bad = np.zeros((len(sites), k//2), dtype=bool)
    for i, site in enumerate(sites):
        bad[i, z.bad_pairs(orders.concatenate(site, base))] = True
    forced = bad.any(axis=0)
    target = int(forced.sum())
    vertices = np.flatnonzero(np.repeat(forced, 2))
    graph = np.empty((len(sites), len(vertices), len(vertices)), dtype=bool)
    for i, site in enumerate(sites):
        graph[i] = z.compatibility(orders.concatenate(site, base), vertices.tolist())

    def partners(row):
        legal = np.ones((len(sites), k), dtype=bool)
        for i, site in enumerate(sites):
            w = orders.concatenate(site, base)
            for t in range(0, len(w), 64):
                b = w[t:t + 64].astype(np.int16)
                legal[i, t:t + len(b)] = (np.abs(b + w[row]) <= 128).all(axis=1)
        legal[:, row] = False
        return legal

    def tight(mask):
        need = bad[mask].any(axis=0)
        if not need.any():
            return list(range(k))
        if need.sum() == 1:
            i = 2*int(np.flatnonzero(need)[0])
            a = partners(i)[mask].all(axis=0)
            b = partners(i+1)[mask].all(axis=0)
            for j in range(k):
                if i//2 != j//2 and a[j] and b[j ^ 1]:
                    return z.orient(k, [(i, j), (i+1, j ^ 1)])
            return None
        hot = np.repeat(need[forced], 2)
        edge = graph[mask].all(axis=0)[hot][:, hot]
        if not edge.any(axis=1).all():
            return None
        matching = z.maximum(z.graph(vertices[hot].tolist(), edge))
        return z.orient(k, matching) if 2*len(matching) == len(edge) else None

    def result(candidates, star=None):
        owners = np.full(len(sites), -1, np.int32)
        tables = []
        for index, (mask, order) in enumerate(candidates):
            owners[mask] = index
            tables.append([[i, j] for i, j in enumerate(order) if i != j])
        return dict(k=k, star=star, owners=owners.tolist(), tables=tables)

    all_sites = np.ones(len(sites), dtype=bool)
    active = bad.any(axis=1)
    proposal = tight(all_sites)
    if proposal is not None:
        return result([(all_sites, proposal)])
    if not active.all():
        proposal = tight(active)
        if proposal is not None:
            return result([(active, proposal), (~active, list(range(k)))])

    overlap = bad.astype(np.int32) @ bad.T >= 2
    centers = [i for i, neighbors in enumerate(overlap) if bad[neighbors].any(axis=0).sum() == target]
    if centers:
        for row in vertices[~graph[active].all(axis=0).any(axis=1)].tolist():
            allowed = partners(row)
            if allowed[active].all(axis=0).any():
                continue
            # The main table may pair 'row' with v only if every site
            # forbidding that edge is assigned to a separate table.
            options = {tuple(np.flatnonzero(~allowed[:, v])) for v in range(k) if row != v}
            for indices in sorted(options, key=lambda s: (len(s), s)):
                other = np.zeros(len(sites), dtype=bool)
                other[list(indices)] = True
                costs = [int(bad[x].any(axis=0).sum()) for x in (other, ~other)]
                if sum(2 if r == 1 else r for r in costs) != target + 2:
                    continue
                main = tight(~other)
                if main is not None:
                    second = tight(other)
                    if second is not None:
                        return result([(~other, main), (other, second)], [centers[0], row])
    raise ValueError(f"no attaining partition found for K={k}, no optimality claim")


def verify_width(sites, certificate, base, checker, tmp):
    k = sites[0][0][1].dims[0]
    owners = certificate["owners"]
    if certificate["k"] != k or len(owners) != len(sites):
        raise ValueError("inconsistent certificate dimensions")
    orders_by_table = [orders.expand(k, moves) for moves in certificate["tables"]]
    if not orders_by_table or any(type(i) is not int or not 0 <= i < len(orders_by_table) for i in owners):
        raise ValueError("invalid site owner")
    if set(owners) != set(range(len(orders_by_table))):
        raise ValueError("unused table")
    source, proof = tmp / "sites.s8", tmp / "proof.json"
    groups, sizes, evidence = [], [], []
    with source.open("wb") as stream:
        for site, table in zip(sites, owners):
            indices = [i for i, _ in site]
            w = orders.concatenate(site, base)
            w.tofile(stream)
            sizes.append([w.shape[1], table])
            order = orders_by_table[table]
            v = w[order]
            initial, bad = orders.costs(w)
            if orders.costs(v) != (0, 0):
                raise ValueError(f"unsafe order at {indices}")
            identity = dict(indices=indices, weights_sha256=orders.digest(w))
            evidence.append(identity)
            groups.append(dict(**identity, k=k, n=w.shape[1], table=table, order=order,
                               rewritten_sha256=orders.digest(v), initial=initial, bad_pairs=bad))
    if certificate.get("sites", evidence) != evidence:
        raise ValueError("certificate site indices or matrix bytes differ")
    raw = dict(k=k, tables=certificate["tables"], star=certificate["star"], sites=sizes)
    orders.save(proof, raw)
    run = subprocess.run([checker, "--cover", source, proof], capture_output=True, text=True)
    if run.returncode or run.stderr:
        raise ValueError(f"Lean rejected K={k} ({run.returncode}) {run.stderr.strip()}")
    out = json.loads(run.stdout)
    moved = [sum(i != j for i, j in enumerate(t)) for t in orders_by_table]
    if out != dict(k=k, status="optimal", sites=len(sites), orders=orders_by_table,
                   moved=sum(moved), star=raw["star"] is not None):
        raise ValueError("Lean and Python reports differ")
    result = dict(k=k, star=raw["star"], sites=len(sites), tables=len(moved), moved=moved,
                  minimum=sum(moved), weights=k*sum(n for n, owner in sizes))
    return groups, result, dict(**certificate, sites=evidence) if "sites" not in certificate else certificate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("plan", type=Path)
    parser.add_argument("--unit", choices=("activation", "individual"), default="activation")
    parser.add_argument("--checker", type=Path, default=orders.CHECKER)
    parser.add_argument("--artifacts", type=Path, help="keep the checker inputs for each K")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--certificates", type=Path, help="replay an existing certificate archive")
    mode.add_argument("--save-certificates", type=Path, help="save newly checked certificates")
    args = parser.parse_args()
    paths = [p.resolve() for p in (args.model, args.plan, args.save_certificates, args.certificates) if p]
    if len(paths) != len(set(paths)):
        parser.error("use distinct input, output and certificate paths")
    header = dict(schema=SCHEMA, model_sha256=orders.file_hash(args.model), unit=args.unit)
    model = onnx.load(args.model, load_external_data=False)
    sites, skipped = orders.jobs(model, args.unit, set(), args.model.parent)
    buckets = {}
    for site in sites:
        buckets.setdefault(site[0][1].dims[0], []).append(site)
    entries = [None]*len(buckets)
    if args.certificates:
        record = json.loads(args.certificates.read_text(encoding="utf-8"))
        entries = record["groups"]
        if {k: record[k] for k in header} != header or len(entries) != len(buckets):
            parser.error("certificate model, units or width count differs")
        if any("sites" not in e for e in entries):
            parser.error("missing site identities")
    plan, reports, checked = [], [], []
    for (k, bucket), entry in zip(buckets.items(), entries):
        if entry is None:
            entry = choose(bucket, args.model.parent)
        with tempfile.TemporaryDirectory() as directory:
            tmp = Path(directory)
            if args.artifacts:
                tmp = args.artifacts / str(k)
                tmp.mkdir(parents=True, exist_ok=False)
            groups, report, cert = verify_width(bucket, entry, args.model.parent, args.checker, tmp)
        plan.extend(groups)
        reports.append(report)
        checked.append(cert)
    plan.sort(key=lambda g: g["indices"][0])
    summary = dict(groups=len(plan), projections=sum(len(g["indices"]) for g in plan),
                   tables=sum(r["tables"] for r in reports), minimum=sum(r["minimum"] for r in reports),
                   widths=reports)
    orders.save(args.plan, dict(**header, skipped=skipped, summary=summary, groups=plan))
    if args.save_certificates:
        orders.save(args.save_certificates, dict(**header, groups=checked))
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
