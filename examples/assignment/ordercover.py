#!/usr/bin/env python3
"""Certify minimum total table movement over all assignments of indivisible ONNX sites."""

import argparse
import json
from pathlib import Path
import subprocess
import tempfile

import orders

SCHEMA = "order-cover-v1"


def choose(sites, base, depth=3):
    """Start from the induced graph on initially risky pairs.

    This is sufficient for a table that moves exactly one slot of each
    such pair. A single bad pair needs a donor. Search isolated rows for
    a partition into two tables if all sites together are infeasible.
    """
    import numpy as np

    import cover_search
    import zero_cost as z

    k = sites[0][0][1].dims[0]
    bad = np.zeros((len(sites), k//2), dtype=bool)
    for i, site in enumerate(sites):
        bad[i, z.bad_pairs(orders.concatenate(site, base))] = True
    forced = bad.any(axis=0)
    target = int(forced.sum())
    if not target:
        return dict(k=k, star=None, owners=[0]*len(sites), tables=[[]])
    vertices = np.flatnonzero(np.repeat(forced, 2))
    graph = np.empty((len(sites), len(vertices), len(vertices)), dtype=bool)
    for i, site in enumerate(sites):
        graph[i] = z.compatibility(orders.concatenate(site, base), vertices.tolist())

    cache = {}

    def partners(row):
        if row in cache:
            return cache[row]
        legal = np.ones((len(sites), k), dtype=bool)
        for i, site in enumerate(sites):
            w = orders.concatenate(site, base)
            for t in range(0, len(w), 64):
                b = w[t:t + 64].astype(np.int16)
                legal[i, t:t + len(b)] = (np.abs(b + w[row]) <= 128).all(axis=1)
        legal[:, row] = False
        cache[row] = legal
        return legal

    def tight(mask, *, donor=False):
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
        edge = np.logical_and.reduce(graph, where=mask[:, None, None], axis=0)[hot][:, hot]
        rows = vertices[hot].tolist()
        isolated = np.flatnonzero(~edge.any(axis=1))
        if isolated.size:
            if not donor:
                return None
            # Adding both rows of one otherwise safe pair can repair
            # an isolated row without disturbing another required pair.
            allowed = partners(rows[isolated[0]])[mask].all(axis=0)
            for pair in np.unique(np.flatnonzero(allowed & ~np.repeat(need, 2)) // 2).tolist():
                active_rows = rows + [2*pair, 2*pair + 1]
                extended = np.empty((len(active_rows), len(active_rows)), dtype=bool)
                extended[:-2, :-2] = edge
                for i in (-2, -1):
                    extended[i] = partners(active_rows[i])[mask].all(axis=0)[active_rows]
                    extended[:, i] = extended[i]
                matching = z.maximum(z.graph(active_rows, extended))
                if 2*len(matching) == len(extended):
                    return z.orient(k, matching)
            return None
        matching = z.maximum(z.graph(rows, edge))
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
    active_graph = np.logical_and.reduce(graph, where=active[:, None, None], axis=0)
    isolated = vertices[~active_graph.any(axis=1)].tolist()
    for row in isolated:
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
            if not all(costs) or sum(2 if r == 1 else r for r in costs) > target + depth:
                continue
            main = tight(~other, donor=True)
            second = tight(other, donor=True) if main is not None else None
            if second is None:
                continue
            candidate = result([(~other, main), (other, second)])
            extra = sum(map(len, candidate["tables"])) - target
            if centers and extra == 2:
                candidate["star"] = [centers[0], row]
                return candidate
            if 0 < extra <= depth:
                evidence = cover_search.propose(bad, {v: partners(v) for v in isolated}, extra)
                if evidence:
                    candidate["clauses"] = evidence
                    return candidate
    raise ValueError(f"no attaining partition found for K={k}, no optimality claim")


def assignments(sites, certificate):
    k = sites[0][0][1].dims[0]
    owners = certificate["owners"]
    if certificate["k"] != k or len(owners) != len(sites):
        raise ValueError("inconsistent certificate dimensions")
    orders_by_table = [orders.expand(k, moves) for moves in certificate["tables"]]
    if not orders_by_table or any(type(i) is not int or not 0 <= i < len(orders_by_table) for i in owners):
        raise ValueError("invalid site owner")
    if set(owners) != set(range(len(orders_by_table))):
        raise ValueError("unused table")
    return k, owners, orders_by_table


def elide(sites, certificate, base):
    """Route every already-clean site through identity before replay."""
    k, owners, tables = assignments(sites, certificate)
    identity = list(range(k))
    unchanged = tables.index(identity) if identity in tables else len(tables)
    selected = [owner if orders.costs(orders.concatenate(site, base))[0] else unchanged
                for site, owner in zip(sites, owners)]
    payload = list(certificate["tables"])
    if unchanged == len(tables) and unchanged in selected:
        payload.append([])
    return dict(certificate, tables=payload, owners=selected)


def verify_width(sites, certificate, base, checker, tmp):
    k, owners, orders_by_table = assignments(sites, certificate)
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
    details = {}
    if "clauses" in certificate:
        depth, clauses = raw["clauses"] = certificate["clauses"]
        details.update(depth=depth, clauses=len(clauses))
    orders.save(proof, raw)
    run = subprocess.run([checker, "--cover", source, proof], capture_output=True, text=True)
    if run.returncode or run.stderr:
        raise ValueError(f"Lean rejected K={k} ({run.returncode}) {run.stderr.strip()}")
    out = json.loads(run.stdout)
    moved = [sum(i != j for i, j in enumerate(t)) for t in orders_by_table]
    if out != dict(k=k, status="optimal", sites=len(sites), orders=orders_by_table,
                   moved=sum(moved), star=raw["star"] is not None, **details):
        raise ValueError("Lean and Python reports differ")
    result = dict(k=k, star=raw["star"], sites=len(sites), tables=len(moved), moved=moved,
                  minimum=sum(moved), weights=k*sum(n for n, owner in sizes), **details)
    return groups, result, {**certificate, "sites": evidence}


def main():
    import onnx

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("plan", type=Path)
    parser.add_argument("--unit", choices=("activation", "individual"), default="activation")
    parser.add_argument("--depth", type=int, default=3, help="maximum extra charges to search")
    parser.add_argument("--checker", type=Path, default=orders.CHECKER)
    parser.add_argument("--artifacts", type=Path, help="keep the checker inputs for each K")
    parser.add_argument("--elide", action="store_true",
                        help="use identity for every site with no original risks")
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
            entry = choose(bucket, args.model.parent, args.depth)
        if args.elide:
            entry = elide(bucket, entry, args.model.parent)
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
    if args.elide:
        if any((g["order"] != list(range(g["k"]))) != bool(g["initial"]) for g in plan):
            raise ValueError("identity selection disagrees with original risks")
        summary.update(changed_sites=sum(bool(g["initial"]) for g in plan),
                       nonidentity_tables=sum(cost > 0 for r in reports for cost in r["moved"]))
    orders.save(args.plan, dict(**header, skipped=skipped, summary=summary, groups=plan))
    if args.save_certificates:
        orders.save(args.save_certificates, dict(**header, groups=checked))
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
