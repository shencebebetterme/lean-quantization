#!/usr/bin/env python3
"""Replay shared-order lower bounds using only forbidden edges. Optionally bind them to ONNX."""

import argparse
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile

import ordercover
import orders
import witness
from witness import integer

SCHEMA = "order-edges-v1"


def tag(site, row):
    # Graph.tag uses the diagonal 127 and its forbidden neighbor 2.
    return (site << 40) + (row << 16) + 639


def edges_used(info, records, extra, projected):
    edges = set()

    def add(i, j, token):
        integer(i, info["k"])
        integer(j, info["k"])
        owner = integer(token >> 40, info["sites"])
        if i == j or (projected and token != tag(owner, i)):
            raise ValueError("not a canonical forbidden edge")
        edges.add((owner, min(i, j), max(i, j)))

    for i, j, token in witness.obligations(info, records, extra):
        add(i, j, token)
    for label, token in info["trace"]:
        if token:
            add(2*label, 2*label+1, token)
    return [list(edge) for edge in sorted(edges)]


def select(entry, edges):
    """Build canonical records without allocating any K by K matrices."""
    k = integer(entry["k"], 16385)
    size = len(entry["sites"])
    if k == 0 or k % 2 or not 1 <= size <= 256 or len(entry["owners"]) != size:
        raise ValueError("unsupported graph shape")
    needs, avoid = witness.empty_edges(entry)
    previous = None
    for site, i, j in edges:
        integer(site, size)
        integer(i, k)
        integer(j, k)
        edge = (site, i, j)
        if i >= j or (previous and edge <= previous):
            raise ValueError("expected distinct sorted edges with i < j")
        previous = edge
        if i % 2 == 0 and i+1 == j:
            needs[site][i//2] = tag(site, i)
        if i in avoid:
            avoid[i][site][j] = tag(site, i)
        if j in avoid:
            avoid[j][site][i] = tag(site, j)
    tables, prices = witness.tables(entry)
    unchanged = prices.index(0) if 0 in prices else len(tables)
    owners = [integer(t, len(tables)) if any(needs[u]) else unchanged
              for u, t in enumerate(entry["owners"])]
    payload = entry["tables"].copy()
    if unchanged in owners and unchanged == len(tables):
        payload.append([])
    chosen = dict(entry, tables=payload, owners=owners)
    tables, prices = witness.tables(chosen)
    partners = [{(min(a, b), max(a, b)) for a, b in zip(t[::2], t[1::2])} for t in tables]
    if any((i, j) in partners[owners[u]] for u, i, j in edges):
        raise ValueError("assigned order contains a listed forbidden edge")
    return witness.assemble(chosen, needs, avoid, prices, routes=True)


def prove(directory, entry, edges):
    info, demands, extra = select(entry, edges)

    def bind(data, detail):
        if edges_used(info, data, detail, projected=True) != edges:
            raise ValueError("the exported theorem uses a different set of forbidden edges")
        return dict(forbidden_edges=len(edges), exact_sparse=True)

    return witness.replay_roots(directory, info, demands, extra, bind, project=True)


def extract(sites, entry, base):
    chosen = ordercover.elide(sites, entry, base)
    info, data, extra = witness.collect(sites, chosen, base, routes=True)
    witness.check_bindings(sites, chosen, base, info, data, extra)
    return edges_used(info, data, extra, projected=False)


def replay(cover_path, edge_path, model_path=None, keep=None, save=False):
    archive = json.loads(cover_path.read_text(encoding="utf-8"))
    if archive["schema"] != ordercover.SCHEMA or archive["unit"] not in ("activation", "individual"):
        raise ValueError("invalid cover archive")
    header = dict(schema=SCHEMA, cover_sha256=orders.file_hash(cover_path))
    entries = archive["groups"]
    if not entries or len({e["k"] for e in entries}) != len(entries):
        raise ValueError("empty or duplicated cover widths")
    if save:
        if not model_path or edge_path.exists():
            raise ValueError("saving edges requires an ONNX model and a new destination")
        blocks = []
    else:
        stored = json.loads(edge_path.read_text(encoding="utf-8"))
        blocks = stored["groups"]
        if stored != dict(**header, groups=blocks) or len(blocks) != len(entries):
            raise ValueError("edge file and cover archive do not match")
    if model_path:
        import onnx

        if orders.file_hash(model_path) != archive["model_sha256"]:
            raise ValueError("model does not match the cover")
        model = onnx.load(model_path, load_external_data=False)
        sites, _ = orders.jobs(model, archive["unit"], set(), model_path.parent)
        groups = {}
        for group in sites:
            groups.setdefault(group[0][1].dims[0], []).append(group)
        if list(groups) != [e["k"] for e in entries]:
            raise ValueError("unexpected model widths")
    results = []
    for index, entry in enumerate(entries):
        k = entry["k"]
        print(f"Checking graph K={k}", file=sys.stderr, flush=True)
        if model_path:
            sample = dict(k=k, edges=extract(groups[k], entry, model_path.parent))
            if save:
                blocks.append(sample)
            elif blocks[index] != sample:
                raise ValueError("edge set differs from model witnesses")
        block = blocks[index]
        if block != dict(k=k, edges=block["edges"]):
            raise ValueError("inconsistent edge block")
        if keep:
            folder = keep / str(k)
            folder.mkdir(parents=True, exist_ok=False)
            result = prove(folder, entry, block["edges"])
        else:
            with tempfile.TemporaryDirectory() as temp:
                result = prove(Path(temp), entry, block["edges"])
        results.append(result)
    if save:
        orders.save(edge_path, dict(**header, groups=blocks))
    return dict(**header, edges_sha256=orders.file_hash(edge_path), model_bound=bool(model_path),
                groups=results, lower_bound=sum(g["moved"] for g in results),
                minimum_nonidentity=sum(g["minimum_nonidentity"] for g in results),
                minimum_changed_sites=sum(g["minimum_changed_sites"] for g in results))


def theory():
    module = "Quantization.Pair.OrderGraphSize"
    selected = ("allowed", "binds_iff", "exact_iff", "transfer", "quadratic", "tight", "minimum", "linear")
    roots = ["Quantization.Order.Cover.Graph." + key for key in selected]
    subprocess.run(["lake", "--wfail", "build", module], check=True, cwd=witness.ROOT,
                   stdout=sys.stderr)
    with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryFile() as out:
        d = Path(tmp)
        config = d / "nanoda.json"
        config.write_text(json.dumps(witness.CONFIG), encoding="utf-8")
        witness.run(d, "leanchecker", module)
        witness.run(d, "leanexport", module, "--", *roots, stdout=out)
        out.seek(0)
        witness.confirm(out, roots)
        out.seek(0)
        log = witness.run(d, "nanoda_bin", config, stdin=out).decode()
    match = re.search(r"Checked ([0-9]+) declarations with no errors", log)
    if not match or int(match[1]) < len(roots):
        raise ValueError("incomplete graph theory replay")
    return dict(roots=roots, leanchecker=True, nanoda_declarations=int(match[1]))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cover", type=Path, nargs="?")
    p.add_argument("edges", type=Path, nargs="?", help="compact graph certificate")
    p.add_argument("--theory", action="store_true", help="only replay the graph representation theorems")
    p.add_argument("--model", type=Path, help="also recover edges from the exported ONNX weights")
    p.add_argument("--save", action="store_true", help="generate a new edge file from --model")
    p.add_argument("--keep", type=Path, help="new directory for graph proofs and exports")
    args = p.parse_args()
    if args.theory:
        if any((args.cover, args.edges, args.model, args.keep, args.save)):
            p.error("--theory takes no files")
        print(json.dumps(theory(), indent=2))
        return
    if not args.cover or not args.edges:
        p.error("provide a cover archive and its graph certificate, or use --theory")
    if args.keep and args.keep.exists():
        p.error("--keep requires a new directory")
    if args.save and (not args.model or args.edges.exists()):
        p.error("--save requires --model and a new edge path")
    subprocess.run(["lake", "--wfail", "build", "Quantization.Pair.OrderGraphReplay"], check=True,
                   cwd=witness.ROOT, stdout=sys.stderr)
    keep = args.keep.resolve() if args.keep else None
    print(json.dumps(replay(args.cover, args.edges, args.model, keep, args.save), indent=2))


if __name__ == "__main__":
    main()
