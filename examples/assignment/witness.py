#!/usr/bin/env python3
"""Replay common-table lower bounds in Lean and Nanoda from sparse signed-byte witnesses."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile

import ordercover
import orders
from packed import CONFIG, ROOT, check_groups, confirm, layout, literal, run
from packed_export import Export, MODULE


NS = "Quantization.Order.Cover.Witness."
GRAPH = "Quantization.Order.Cover.Graph."


def witnesses(index, a, b):
    """Every nonzero record holds a direct two-byte counterexample to a safe pair."""
    import numpy as np

    if not 0 <= index < 256 or b.shape[1] >= 2**24:
        raise ValueError("witness site or column does not fit")
    a = np.broadcast_to(a, b.shape)
    bad = np.abs(a.astype(np.int16) + b) > 128
    rows = np.flatnonzero(bad.any(axis=1))
    cols = bad.argmax(axis=1)[rows]
    result = np.zeros(len(a), dtype=np.int64)
    result[rows] = ((index << 40) | (cols << 16) |
                    (b[rows, cols].astype(np.int64) % 256 << 8) |
                    (a[rows, cols].astype(np.int64) % 256))
    return result


def first(records, group):
    """Select one witness per position from the given sites."""
    if not group:
        raise ValueError("no sites available for edge witnesses")
    return [next((x for x in column if x), 0)
            for column in zip(*(records[i] for i in group), strict=True)]


def integer(i, n):
    if type(i) is not int or not 0 <= i < n:
        raise ValueError("expected an integer index in range")
    return i


def empty_edges(entry):
    k = entry["k"]
    size = len(entry["sites"])
    star = entry["star"]
    depth, rules = entry.get("clauses", [0, []])
    integer(depth, 1 << 16)
    centers = {integer(c["row"], k) for c in rules}
    if star:
        center, row = star
        integer(center, size)
        centers.add(integer(row, k))
    needs = [[0]*(k//2) for _ in range(size)]
    exclusions = {r: [[0]*k for _ in range(size)] for r in centers}
    return needs, exclusions


def tables(entry):
    orders_by_table = [orders.expand(entry["k"], moves) for moves in entry["tables"]]
    prices = [sum(i != j for i, j in enumerate(p)) for p in orders_by_table]
    if set(entry["owners"]) != set(range(len(prices))):
        raise ValueError("missing or unassigned table")
    if any(len({i for i, _ in moves}) != len(moves) for moves in entry["tables"]):
        raise ValueError("ambiguous table slot")
    return orders_by_table, prices


def collect(sites, entry, base, routes=False, plan=None):
    k = entry["k"]
    if not len(sites) == len(entry["sites"]) == len(entry["owners"]):
        raise ValueError("mismatched site count")
    needs, exclusions = empty_edges(entry)
    orders_by_table, prices = tables(entry)
    size = 0
    for i, (site, expected, owner) in enumerate(zip(sites, entry["sites"], entry["owners"])):
        w = orders.concatenate(site, base)
        if expected != dict(indices=[j for j, _ in site], weights_sha256=orders.digest(w)):
            raise ValueError("site indices or source bytes differ from the archive")
        size += w.nbytes
        order = orders_by_table[integer(owner, len(orders_by_table))]
        rewritten = w[order]
        if orders.costs(rewritten) != (0, 0):
            raise ValueError("candidate includes a forbidden edge")
        if plan is not None:
            initial, bad = orders.costs(w)
            actual = dict(**expected, k=k, n=w.shape[1], table=owner, order=order,
                          rewritten_sha256=orders.digest(rewritten), initial=initial, bad_pairs=bad)
            # Canonical JSON distinguishes integers from booleans and floats.
            if json.dumps(actual, sort_keys=True) != json.dumps(plan[i], sort_keys=True):
                raise ValueError(f"plan differs at {expected['indices']}")
        del rewritten
        needs[i] = witnesses(i, w[::2], w[1::2]).tolist()
        for r in exclusions:
            exclusions[r][i] = witnesses(i, w[r], w).tolist()
            exclusions[r][i][r] = 0
    info, records, extra = assemble(entry, needs, exclusions, prices, routes)
    info["bytes"] = size
    return info, records, extra


def assemble(entry, needs, exclusions, prices, routes):
    """Construct the same proof from raw-byte witnesses or graph representatives."""
    k = entry["k"]
    m = k // 2
    sites = entry["sites"]
    depth, rules = entry.get("clauses", [0, []])
    indices = list(range(len(sites)))
    base_records = first(needs, indices)
    info = dict(k=k, sites=len(sites), projections=sum(len(s["indices"]) for s in sites),
                forced=sum(map(bool, base_records)), moved=sum(prices))
    if entry["star"]:
        center, row = entry["star"]
        links = {}
        for i in indices:
            common = [j for j in range(m) if needs[center][j] and needs[i][j]]
            if len(common) >= 2:
                links[i] = [[j, needs[center][j], needs[i][j]] for j in common[:2]]
        if not links:
            raise ValueError("missing star links")
        base_records = first(needs, list(links))
        ties = [links[i] for i in sorted({t >> 40 for t in base_records if t})]
        sources = [i for i in indices if any(needs[i])]
        block = first(exclusions[row], sources)
        active = []
        for i in sorted({t >> 40 for t in block if t}):
            j = next(j for j in range(m) if needs[i][j])
            active.append([j, needs[i][j]])
        extra = dict(center=center, row=row, ties=ties, active=active, blocked=block)
        kind = "star"
    elif rules:
        extra = []
        for c in rules:
            r = c["row"]
            ids = [integer(i, len(sites)) for i in c["chain"]]
            labels = [integer(i, m) for i in c["labels"]]
            if type(c["restricted"]) is not bool:
                raise ValueError("invalid clause flag")
            links = []
            for i, site in enumerate(ids[:-1]):
                edge = next(([j, needs[site][j], needs[t][j]]
                             for t in ids[i+1:] for j in labels if needs[site][j] and needs[t][j]), None)
                if edge is None:
                    raise ValueError("missing family link")
                links.append(edge)
            block = first(exclusions[r], ids)
            if c["restricted"]:
                for j in range(k):
                    if j//2 != r//2 and not base_records[j//2]:
                        block[j] = 0
            extra.append(dict(clause=c, links=links, blocked=block))
        kind = "family"
    else:
        kind = "base"
        extra = None
    if info["forced"] != sum(map(bool, base_records)):
        raise ValueError("star does not attain the union bound")
    active_tables = sum(cost > 0 for cost in prices)
    minimum = active_tables if active_tables <= 1 else None
    if active_tables == 2 and (kind == "star" or any(
            not c["restricted"] and len(c["chain"]) >= 2 for c in rules)):
        minimum = 2
    info.update(kind=kind, depth=depth, tables=entry["tables"], table_costs=prices,
                minimum_nonidentity=minimum)
    if routes:
        trace = []
        for flags, owner in zip(needs, entry["owners"]):
            i = next((i for i, x in enumerate(flags) if x), 0)
            if bool(flags[i]) != bool(prices[owner]):
                raise ValueError("a clean site still pays for a nonidentity table")
            trace.append((i, int(flags[i])))
        info.update(trace=trace, owners=entry["owners"],
                    minimum_changed_sites=sum(token != 0 for _, token in trace))
    return info, base_records, extra


def stream(records):
    return literal([hex(sum(int(t) << (48*j) for j, t in enumerate(records[i:i+32])))
                    for i in range(0, len(records), 32)])


def link(e):
    return f"⟨{e[0]}, {e[1]}, {e[2]}⟩"


def source(info, records, extra, project=False):
    m = info["k"]//2
    kind = info["kind"]
    price = info["moved"]
    module = "OrderGraphReplay" if project else "OrderWitnessRoutes"
    header = f"""import Quantization.Pair.{module}

namespace {MODULE}
open Quantization.Order.Cover.Witness
set_option maxHeartbeats 20000000
set_option maxRecDepth 16384

noncomputable def demands : Stream := {stream(records)}
"""
    if kind == "base":
        binding = f"(Demands {m} demands)"
        lower = "nontrivial" if info["forced"] == 1 else "base"
        body = f"""
theorem checked : Bound {m} {price} (Demands {m} demands) :=
  {lower} (by decide +kernel) (by decide +kernel) (by decide +kernel)
"""
    elif kind == "star":
        binding = f"(star.BoundTo {m} demands)"
        ties = literal([f"({link(a)}, {link(b)})" for a, b in extra["ties"]])
        active = literal([tuple(x) for x in extra["active"]])
        body = f"""
noncomputable def star : Star :=
  ⟨{extra['center']}, {extra['row']}, {ties}, {active}, {stream(extra['blocked'])}⟩
theorem validStar : star.check {m} demands = true := by decide +kernel
theorem checked : Bound {m} {price} (star.BoundTo {m} demands) :=
  Star.lower (by decide +kernel) validStar (by decide +kernel)
"""
    else:
        binding = f"(Family.BindsAll {m} demands families)"
        body = ""
        proof = "Family.nil"
        names = []
        for i, item in reversed(list(enumerate(extra))):
            c = item["clause"]
            clause = f"⟨{literal(c['labels'])}, {literal(c['chain'])}, {c['row']}, {str(c['restricted']).lower()}⟩"
            links = literal([link(e) for e in item["links"]])
            body += f"""
noncomputable def case{i} : Family :=
  ⟨{clause}, {links}, {stream(item['blocked'])}⟩
theorem valid{i} : case{i}.check {m} demands = true := by decide +kernel
"""
            proof = f"(Family.cons valid{i} {proof})"
            names.insert(0, f"case{i}")
        body += f"""
noncomputable def families : List Family := {literal(names)}
theorem validFamilies : Family.Sound {m} demands families := {proof}
theorem checked : Bound {m} {price} (Family.BindsAll {m} demands families) :=
  Family.lower (depth := {info['depth']}) (by decide +kernel) (by decide +kernel)
    validFamilies (by decide +kernel) (by decide +kernel) (by decide +kernel)
"""
    tables = literal([f"⟨{literal([tuple(pair) for pair in moves])}, {cost}⟩"
                      for moves, cost in zip(info["tables"], info["table_costs"])])
    fewest = ""
    count = info["minimum_nonidentity"]
    if count is not None:
        if count == 0:
            proof = "none_needed"
        elif count == 1:
            proof = "checked.one (by decide +kernel)"
        elif kind == "star":
            proof = "Star.two_needed (by decide +kernel) validStar"
        else:
            proof = "Family.two_needed (by decide +kernel) validFamilies (by decide +kernel)"
        fewest = f"""
theorem fewest : Fewest {m} {count} {binding} plans :=
  Needs.certify ({proof}) (by decide +kernel)
"""
    if "trace" in info:
        fewest += f"""
noncomputable def visits : Route.Trace := {literal(info['trace'])}
noncomputable def owners : List Nat := {literal(info['owners'])}
theorem routes : Route.Least {m} {info['minimum_changed_sites']} visits plans owners :=
  Route.least (by decide +kernel) (by decide +kernel) (by decide +kernel)
"""
    if project:
        if count is None or "trace" not in info:
            raise ValueError("projected proof requires table and site minima")
        edges = {"base": "plain", "star": "star", "family": "families"}[kind]
        params = {"base": "", "star": " star", "family": " families"}[kind]
        lemma = f"{GRAPH}{edges}_sufficient"
        if kind != "base":
            lemma = f"({lemma} (by decide +kernel))"
        fewest += f"""
theorem graph : Quantization.Order.Cover.Graph.Decision {m} {price} {count}
    {info['minimum_changed_sites']} {binding} visits plans owners :=
  Quantization.Order.Cover.Graph.transfer (by decide +kernel) checked fewest routes (by decide +kernel)
theorem sparse : {GRAPH}Optimal {m} {price} {count} {info['minimum_changed_sites']}
    ({GRAPH}{edges} {m} demands visits{params}) plans owners :=
  {GRAPH}optimal (by decide +kernel) (by decide +kernel)
    {lemma} graph (by decide +kernel)
"""
    return header + body + f"""
noncomputable def plans : List Plan := {tables}
theorem certified : Certified {m} {price} {binding} plans :=
  checked.certify (by decide +kernel)
{fewest}
end {MODULE}
"""


class Reader(Export):
    """Recover every binding request by following the exported theorem statement."""

    def records(self, expr, count):
        result = []
        for block in self.entries(expr, (count + 31)//32):
            rows = min(count - len(result), 32)
            word = self.nat(block, 48*rows)
            result.extend(word >> (48*j) & ((1 << 48) - 1) for j in range(rows))
        return result

    def link(self, expr):
        return [self.nat(x) for x in self.call(expr, NS + "Link.mk", 3)]

    def pair(self, expr):
        return self.call(expr, "Prod.mk", 4)[2:]

    def star(self, expr, size, k):
        self.call(expr, MODULE + ".star", 0)
        base = self.defs[MODULE + ".star"]
        center, row, ties, active, blocked = self.call(base, NS + "Star.mk", 5)
        return dict(center=self.nat(center), row=self.nat(row),
                    ties=[[self.link(e) for e in self.pair(t)]
                          for t in self.entries(ties, len(size["ties"]))],
                    active=[[self.nat(x) for x in self.pair(a)]
                            for a in self.entries(active, len(size["active"]))],
                    blocked=self.records(blocked, k))

    def families(self, expr, size, k):
        self.call(expr, MODULE + ".families", 0)
        base = self.defs[MODULE + ".families"]
        result = []
        for i, item in enumerate(self.entries(base, len(size))):
            key = f"{MODULE}.case{i}"
            self.call(item, key, 0)
            c, links, block = self.call(self.defs[key], NS + "Family.mk", 3)
            labels, ids, row, flag = self.call(c, "Quantization.Order.Cover.Clause.mk", 4)
            head, args = self.spine(flag)
            if args or head not in ("Bool.true", "Bool.false"):
                raise ValueError("malformed family mode")
            template = size[i]["clause"]
            clause = dict(labels=[self.nat(x) for x in self.entries(labels, len(template["labels"]))],
                          chain=[self.nat(x) for x in self.entries(ids, len(template["chain"]))],
                          row=self.nat(row), restricted=(head == "Bool.true"))
            result.append(dict(clause=clause,
                               links=[self.link(e) for e in self.entries(links, len(size[i]["links"]))],
                               blocked=self.records(block, k)))
        return result

    def recover(self, info, extra, project=False):
        k = info["k"]
        typ = self.thms[MODULE + ".checked"]
        m, target, binding = self.call(typ, NS + "Bound", 3)
        if self.nat(m)*2 != k or self.nat(target) != info["moved"]:
            raise ValueError("wrong width or lower bound in theorem")
        choice = self.thms[MODULE + ".certified"]
        width, price, bound, plans = self.call(choice, NS + "Certified", 4)
        if [width, price, bound] != [m, target, binding]:
            raise ValueError("schedule theorem refers to different obligations")
        if info["minimum_nonidentity"] is not None:
            count = self.thms[MODULE + ".fewest"]
            w, qty, b, ps = self.call(count, NS + "Fewest", 4)
            if [w, b, ps] != [m, binding, plans] or self.nat(qty) != info["minimum_nonidentity"]:
                raise ValueError("wrong nonidentity count or schedule")
        if "trace" in info:
            route = self.thms[MODULE + ".routes"]
            w, qty, visits, ps, owners = self.call(route, NS + "Route.Least", 5)
            if [w, ps] != [m, plans] or self.nat(qty) != info["minimum_changed_sites"]:
                raise ValueError("wrong changed-site count or schedule")
            self.call(visits, MODULE + ".visits", 0)
            self.call(owners, MODULE + ".owners", 0)
            pairs = self.entries(self.defs[MODULE + ".visits"], info["sites"])
            indices = self.entries(self.defs[MODULE + ".owners"], info["sites"])
            if ([tuple(self.nat(x) for x in self.pair(e)) for e in pairs] != info["trace"]
                    or [self.nat(x) for x in indices] != info["owners"]):
                raise ValueError("wrong site witnesses or owners")
        if project:
            graph = self.thms[MODULE + ".graph"]
            args = self.call(graph, GRAPH + "Decision", 8)
            if (args[:2] != [m, target] or self.nat(args[2]) != info["minimum_nonidentity"]
                    or self.nat(args[3]) != info["minimum_changed_sites"]
                    or args[4:] != [binding, visits, plans, owners]):
                raise ValueError("wrong projected graph obligations")
        self.call(plans, MODULE + ".plans", 0)
        values = self.defs[MODULE + ".plans"]
        for i, p in enumerate(self.entries(values, len(info["tables"]))):
            changes, moves = self.call(p, NS + "Plan.mk", 2)
            expected = info["tables"][i]
            observed = [[self.nat(x) for x in self.pair(e)] for e in self.entries(changes, len(expected))]
            if observed != expected or self.nat(moves) != info["table_costs"][i]:
                raise ValueError("exported orders or their movement costs differ")
        if info["kind"] == "star":
            case, width, data = self.call(binding, NS + "Star.BoundTo", 3)
            observed = self.star(case, extra, k)
        elif info["kind"] == "family":
            width, data, cases = self.call(binding, NS + "Family.BindsAll", 3)
            observed = self.families(cases, extra, k)
        else:
            width, data = self.call(binding, NS + "Demands", 2)
            observed = None
        if self.nat(width)*2 != k:
            raise ValueError("inconsistent demand width")
        if project:
            sparse = self.call(self.thms[MODULE + ".sparse"], GRAPH + "Optimal", 7)
            if sparse[:4] != args[:4] or sparse[5:] != [plans, owners]:
                raise ValueError("wrong sparse optimum or assignment")
            values = [m, data, visits]
            name = "plain"
            if info["kind"] == "star":
                name = "star"
                values.append(case)
            elif info["kind"] == "family":
                name = "families"
                values.append(cases)
            if self.call(sparse[4], GRAPH + name, len(values)) != values:
                raise ValueError("the sparse graph uses different constraints")
        self.call(data, MODULE + ".demands", 0)
        return self.records(self.defs[MODULE + ".demands"], k//2), observed


def obligations(info, demands, extra):
    """Expand exactly the coordinates required by the Lean binding predicate."""
    for i, t in enumerate(demands):
        if t:
            yield 2*i, 2*i+1, t
    if info["kind"] == "base":
        return
    if info["kind"] == "star":
        integer(extra["center"], info["sites"])
        for pair in extra["ties"]:
            for i, a, b in pair:
                yield 2*i, 2*i+1, a
                yield 2*i, 2*i+1, b
        for i, t in extra["active"]:
            yield 2*i, 2*i+1, t
        for j, t in enumerate(extra["blocked"]):
            if j != extra["row"]:
                yield extra["row"], j, t
    else:
        for case in extra:
            c = case["clause"]
            for x in c["chain"]:
                integer(x, info["sites"])
            for i, a, b in case["links"]:
                yield 2*i, 2*i+1, a
                yield 2*i, 2*i+1, b
            row = c["row"]
            for j, t in enumerate(case["blocked"]):
                donor = c["restricted"] and j//2 != row//2 and not demands[j//2]
                if row != j and not donor:
                    yield row, j, t


def check_bindings(sites, entry, base, info, demands, extra):
    """Second read of the signed bytes. No risk search or matching code is used."""
    by_site = [{} for _ in sites]
    count = 0
    def bind(i, j, token):
        integer(token, 2**48)
        bucket = by_site[integer(token >> 40, len(sites))]
        column = (token >> 16) & 0xffffff
        for r, b in ((i, token & 255), (j, (token >> 8) & 255)):
            if bucket.setdefault((r, column), b) != b:
                raise ValueError("conflicting bytes in sparse proof")

    for i, j, token in obligations(info, demands, extra):
        count += 1
        bind(i, j, token)
    result = dict(witnesses=count, distinct_bytes=sum(map(len, by_site)))
    if "trace" in info:
        if info["owners"] != entry["owners"] or len(info["trace"]) != len(sites):
            raise ValueError("schedule owners or trace length differ")
        for i, token in info["trace"]:
            if token:
                bind(2*i, 2*i+1, token)
        result["distinct_bytes_with_routes"] = sum(map(len, by_site))
    for group, expected, cells in zip(sites, entry["sites"], by_site):
        w = orders.concatenate(group, base)
        if orders.digest(w) != expected["weights_sha256"] or len(w) != info["k"]:
            raise ValueError("model changed during replay")
        for (r, c), b in cells.items():
            if r >= len(w) or c >= w.shape[1] or int(w[r, c]) % 256 != b:
                raise ValueError(f"unbound weight at {expected['indices']} row {r} column {c}")
    return result


def prove(directory, sites, entry, base, routes=False, plan=None):
    info, demands, extra = collect(sites, entry, base, routes, plan)
    return replay_roots(directory, info, demands, extra,
                        lambda records, detail: check_bindings(sites, entry, base, info, records, detail))


def replay_roots(directory, info, demands, extra, bind, project=False):
    routes = "trace" in info
    src = directory / f"{MODULE}.lean"
    src.write_text(source(info, demands, extra, project), encoding="utf-8")
    run(directory, "lean", "-s65536", "-DwarningAsError=true", f"--root={directory}",
        "-o", src.with_suffix(".olean"), src)
    run(directory, "leanchecker", MODULE)
    config = directory / "nanoda.json"
    config.write_text(json.dumps(CONFIG), encoding="utf-8")
    roots = [MODULE + ".checked", MODULE + ".certified"]
    if info["minimum_nonidentity"] is not None:
        roots.append(MODULE + ".fewest")
    if routes:
        roots.append(MODULE + ".routes")
    if project:
        roots += [MODULE + ".graph", MODULE + ".sparse"]
    with (directory / "export.jsonl").open("w+b") as stream_out:
        run(directory, "leanexport", MODULE, "--", *roots, stdout=stream_out)
        stream_out.seek(0)
        confirm(stream_out, roots)
        stream_out.seek(0)
        bound = Reader(stream_out).recover(info, extra, project)
        if bound != (demands, extra):
            raise ValueError("exported theorem refers to different witnesses")
        bindings = bind(*bound)
        stream_out.seek(0)
        log = run(directory, "nanoda_bin", config, stdin=stream_out).decode()
    match = re.search(r"Checked ([0-9]+) declarations with no errors", log)
    if not match or int(match[1]) < len(roots):
        raise ValueError(f"incomplete Nanoda replay\n{log[-1000:]}")
    summary = {k: v for k, v in info.items() if k not in ("tables", "trace", "owners")}
    return dict(**summary, **bindings, leanchecker=True, source_bytes=src.stat().st_size,
                nanoda_declarations=int(match[1]))


def site_layout(w, entry, index, directory=None):
    """Replay all columns using exactly the shared order of this site."""
    import numpy as np

    expected = entry["sites"][index]
    k, n = w.shape
    if k != entry["k"] or orders.digest(w) != expected["weights_sha256"]:
        raise ValueError("matrix changed before layout replay")
    owner = integer(entry["owners"][index], len(entry["tables"]))
    moves = entry["tables"][owner]
    order = orders.expand(k, moves)
    cost = sum(i != j for i, j in enumerate(order))
    pieces = []
    # Large vocabularies can make one generated Lean definition enormous.
    # Split only along N. Every part uses the very same K permutation.
    for start in range(0, n, 8192):
        part = np.ascontiguousarray(w[:, start:start + 8192])
        if directory:
            folder = directory / f"site{index}" / str(start)
            folder.mkdir(parents=True, exist_ok=False)
            report = layout(folder, part, moves)
        else:
            with tempfile.TemporaryDirectory() as tmp:
                report = layout(Path(tmp), part, moves)
        if (report["moved"] != cost or report["rewritten_sha256"] != orders.digest(part[order])
                or (report["k"], report["n"]) != part.shape):
            raise ValueError("layout replay differs from the shared order")
        pieces.append(dict(start=start, n=part.shape[1], nanoda_declarations=report["nanoda_declarations"]))
    return dict(**expected, owner=owner, k=k, n=n, moved=cost,
                rewritten_sha256=orders.digest(w[order]), pieces=pieces)


def check_layouts(sites, entry, base, target, directory=None, jobs=1):
    def check(index, site):
        print(f"Checking full site {[i for i, _ in site]}", file=sys.stderr, flush=True)
        return site_layout(orders.concatenate(site, base), entry, index, directory)

    records = check_groups(sites, check, jobs)
    costs = {}
    for record in records:
        if costs.setdefault(record["owner"], record["moved"]) != record["moved"]:
            raise ValueError("inconsistent movement for shared table")
    if len(costs) != len(entry["tables"]) or sum(costs.values()) != target:
        raise ValueError("assigned orders do not attain the lower bound")
    return records


def plan_groups(path, archive):
    plan = json.loads(path.read_text(encoding="utf-8"))
    if any(plan[key] != archive[key] for key in ("schema", "model_sha256", "unit")):
        raise ValueError("plan and cover archive headers differ")
    groups = {entry["k"]: [] for entry in archive["groups"]}
    for group in plan["groups"]:
        k = integer(group["k"], 16385)
        if k not in groups:
            raise ValueError("unknown width in plan")
        groups[k].append(group)
    for entry in archive["groups"]:
        if len(groups[entry["k"]]) != len(entry["sites"]):
            raise ValueError("plan has missing or extra sites")
    return groups


def replay(model_path, archive, widths=None, keep=None, layouts=False, elide=False, jobs=1, plan=None):
    import onnx

    if archive["schema"] != ordercover.SCHEMA or archive["model_sha256"] != orders.file_hash(model_path):
        raise ValueError("unsupported or mismatched cover archive")
    unit = archive["unit"]
    if unit not in ("activation", "individual"):
        raise ValueError("invalid cover policy")
    model = onnx.load(model_path, load_external_data=False)
    sites, _ = orders.jobs(model, unit, set(), model_path.parent)
    groups = {}
    for site in sites:
        groups.setdefault(site[0][1].dims[0], []).append(site)
    if [r["k"] for r in archive["groups"]] != list(groups):
        raise ValueError("wrong cover widths")
    if widths and (len(set(widths)) != len(widths) or not set(widths) <= groups.keys()):
        raise ValueError("missing or duplicate K")
    if plan:
        plan_hash = orders.file_hash(plan)
        plans = plan_groups(plan, archive)
    results = []
    for entry in archive["groups"]:
        k = integer(entry["k"], 16385)
        if widths and k not in widths:
            continue
        print(f"Checking K={k} for {len(groups[k])} sites", file=sys.stderr, flush=True)
        if elide:
            entry = ordercover.elide(groups[k], entry, model_path.parent)
        selected = plans[k] if plan else None
        if keep:
            folder = keep / str(k)
            folder.mkdir(parents=True, exist_ok=False)
            result = prove(folder, groups[k], entry, model_path.parent, elide, selected)
        else:
            with tempfile.TemporaryDirectory() as tmp:
                result = prove(Path(tmp), groups[k], entry, model_path.parent, elide, selected)
        if layouts:
            result["layouts"] = check_layouts(groups[k], entry, model_path.parent,
                                               result["moved"], folder if keep else None, jobs)
        results.append(result)
    counts = [result["minimum_nonidentity"] for result in results]
    totals = {}
    if elide:
        totals["minimum_changed_sites"] = sum(result["minimum_changed_sites"] for result in results)
    if plan:
        if orders.file_hash(plan) != plan_hash:
            raise ValueError("plan changed during replay")
        totals["plan_sha256"] = plan_hash
    return dict(model_sha256=archive["model_sha256"], unit=unit, groups=results, **totals,
                lower_bound=sum(result["moved"] for result in results),
                minimum_nonidentity=sum(counts) if None not in counts else None)


def compact(result):
    """Summarize a fresh full replay independently of proof sizes and worker scheduling."""
    fields = ("k", "sites", "projections", "bytes", "forced", "kind", "moved", "table_costs",
              "minimum_nonidentity", "minimum_changed_sites", "distinct_bytes",
              "distinct_bytes_with_routes")
    records = []
    for group in result["groups"]:
        if len(group.get("layouts", [])) != group["sites"]:
            raise ValueError("a layout digest requires every site at this width")
        layouts = []
        for site in group["layouts"]:
            # The indices and hashes bind the site, owner binds the selected order.
            # Record column ranges but exclude version-dependent declaration counts.
            ranges = [[p["start"], p["n"]] for p in site["pieces"]]
            layouts.append(dict(site, pieces=ranges))
        raw = json.dumps(layouts, sort_keys=True, separators=(",", ":")).encode("ascii")
        summary = {key: group[key] for key in fields if key in group}
        records.append(dict(**summary, panels=sum(len(x["pieces"]) for x in layouts),
                            layouts_sha256=sha256(raw).hexdigest()))
    return dict(result, schema="order-layout-v1", groups=records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("certificates", type=Path, help="archive from ordercover.py")
    parser.add_argument("--widths", type=int, nargs="+", help="only these K dimensions")
    parser.add_argument("--keep", type=Path, help="new directory for literal witnesses and proof exports")
    parser.add_argument("--layouts", action="store_true",
                        help="also replay the full weight bytes for all assigned orders")
    parser.add_argument("--compact", action="store_true",
                        help="report stable counts and digests after a full --layouts replay")
    parser.add_argument("--elide", action="store_true",
                        help="prove pointwise optimal use of identity on clean sites")
    parser.add_argument("--plan", type=Path, help="also match each selected site in an ordercover.py plan")
    parser.add_argument("--jobs", type=int, default=1,
                        help="independent site workers for --layouts (default 1)")
    args = parser.parse_args()
    keep = args.keep.resolve() if args.keep else None
    if keep and keep.exists():
        parser.error("--keep requires a new directory")
    if args.jobs < 1 or (args.jobs > 1 and not args.layouts):
        parser.error("--jobs must be positive and parallelism requires --layouts")
    if args.compact and not args.layouts:
        parser.error("--compact requires --layouts")
    archive = json.loads(args.certificates.read_text(encoding="utf-8"))
    subprocess.run(["lake", "--wfail", "build", "Quantization.Pair.OrderWitnessRoutes"],
                   cwd=ROOT, check=True, stdout=sys.stderr)
    result = replay(args.model, archive, args.widths, keep, args.layouts, args.elide, args.jobs, args.plan)
    print(json.dumps(compact(result) if args.compact else result, indent=2, sort_keys=args.compact))


if __name__ == "__main__":
    main()
