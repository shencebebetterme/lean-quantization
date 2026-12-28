"""Untrusted exact-order proposals. The Lean verifier checks the original weight bytes."""

from fractions import Fraction
from math import lcm

import networkx as nx
import numpy as np


def bad_pairs(w):
    """Evaluate adjacent pairs in bounded chunks even for wide shared matrices."""
    bad = np.zeros(len(w) // 2, dtype=bool)
    for start in range(0, w.shape[1], 2048):
        block = w[:, start:start + 2048]
        bad |= (np.abs(block[::2].astype(np.int16) + block[1::2]) > 128).any(axis=1)
    return np.flatnonzero(bad).tolist()


def compatibility(w, rows):
    """A violation has at least one operand outside [-64, 64]."""
    block = w if list(rows) == list(range(len(w))) else w[rows]
    blocked = np.zeros((len(rows), len(rows)), dtype=bool)
    for i, row in enumerate(block):
        hot = np.flatnonzero(np.abs(row.astype(np.int16)) > 64)
        chunk = max(1, 4000000 // len(block))
        for start in range(0, len(hot), chunk):
            cols = hot[start:start + chunk]
            other = block[:, cols].astype(np.int16)
            blocked[i] |= (np.abs(other + row[cols]) > 128).any(axis=1)
    np.fill_diagonal(blocked, True)
    return ~(blocked | blocked.T)


def safe(w, i, j):
    return not (np.abs(w[i].astype(np.int16) + w[j]) > 128).any()


def isolated(w, i):
    """Check whether the row has any legal partner, with bounded working memory."""
    for start in range(0, len(w), 64):
        block = w[start:start + 64]
        good = ~(np.abs(block.astype(np.int16) + w[i]) > 128).any(axis=1)
        if start <= i < start + len(block):
            good[i - start] = False
        if good.any():
            return False
    return True


def graph(vertices, edges):
    g = nx.Graph()
    g.add_nodes_from(vertices)
    g.add_edges_from((vertices[i], vertices[j]) for i, j in zip(*np.where(np.triu(edges, 1))))
    return g


def maximum(g):
    return nx.max_weight_matching(g, maxcardinality=True)


def barrier(g, matching):
    """Find a Tutte barrier by the Gallai–Edmonds decomposition.

    A vertex is exposable iff deleting it leaves the matching number
    unchanged. Prefer the empty separator when it already certifies the
    observed deficiency. No theorem about the decomposition is trusted.
    """
    missing = len(g) - 2 * len(matching)
    odd = [c for c in nx.connected_components(g) if len(c) % 2]
    if len(odd) == missing:
        return set(), odd
    exposed = set(g) - {i for edge in matching for i in edge}
    for i in sorted(set(g) - exposed):
        h = nx.restricted_view(g, [i], [])
        if len(maximum(h)) == len(matching):
            exposed.add(i)
    separator = {j for i in exposed for j in g[i]} - exposed
    rest = g.subgraph(set(g) - separator)
    odd = [c for c in nx.connected_components(rest) if len(c) % 2]
    if len(odd) - len(separator) != missing:
        raise ArithmeticError("failed to recover the matching deficiency")
    return separator, odd


def orient(k, pairs):
    """Follow cycles alternating original and proposed edges.

    Retain both slots of untouched pairs. In every other original pair,
    retain the endpoint reached after the original edge and move the
    partner selected by the new matching into the other slot.
    """
    mate = {}
    for i, j in pairs:
        if i == j or i in mate or j in mate:
            raise ValueError("overlapping matching edges")
        mate[i], mate[j] = j, i
    order = list(range(k))
    done = set()
    for first in range(0, k, 2):
        u = first
        while u // 2 not in done:
            done.add(u // 2)
            v = mate.get(u, u ^ 1)
            order[u ^ 1] = v
            u = v ^ 1
    if sorted(order) != list(range(k)):
        raise ArithmeticError("edges do not cover whole original pairs")
    return order


def proof(w, scale, y, cuts, matching=None):
    k, n = w.shape
    order = orient(k, matching) if matching is not None else list(range(k))
    return dict(k=k, n=n, scale=scale,
                vertex=[[i, v] for i, v in sorted(y.items()) if v],
                cuts=[dict(price=z, members=sorted(c)) for z, c in cuts if z],
                moves=[[i, j] for i, j in enumerate(order) if i != j])


def donors(w, forced, exposed):
    """Try one originally safe pair per two unmatched endpoints."""
    remaining = sorted(set(range(len(w) // 2)) - set(forced))
    extra = []
    for u, v in zip(exposed[::2], exposed[1::2]):
        for i in remaining:
            a, b = 2*i, 2*i+1
            if safe(w, u, a) and safe(w, v, b):
                extra.extend([(u, a), (v, b)])
            elif safe(w, u, b) and safe(w, v, a):
                extra.extend([(u, b), (v, a)])
            else:
                continue
            remaining.remove(i)
            break
        else:
            return None
    return extra


def propose(w):
    """Return a sparse dual and either an attaining order or no-order proof."""
    if w.dtype != np.int8 or w.ndim != 2 or not w.size or len(w) % 2 or len(w) > 16384:
        raise ValueError("expected a nonempty K×N int8 matrix, K even and at most 16384")
    forced = bad_pairs(w)
    if not forced:
        return proof(w, 2, {}, [], []), "identity"
    vertices = [u for i in forced for u in (2*i, 2*i+1)]
    edges = compatibility(w, vertices)
    for local in np.flatnonzero(~edges.any(axis=1)):
        v = vertices[local]
        if isolated(w, v):
            return proof(w, 0, {v: 1}, []), "isolated"
    g = graph(vertices, edges)
    matching = maximum(g)
    free = sorted(set(vertices) - {u for pair in matching for u in pair})
    if not free:
        return proof(w, 2, {i: 1 for i in g}, [], matching), "forced"
    extra = donors(w, forced, free)
    if extra is not None:
        separator, odd = barrier(g, matching)
        y = {i: 1 for i in g if i not in separator}
        return proof(w, 2, y, [(1, c) for c in odd], [*matching, *extra]), "barrier"
    return cutting_plane(w)


def separate(k, left, right, flow):
    """Separate odd cuts of a fractional perfect matching on its support."""
    support = nx.Graph()
    support.add_nodes_from(range(k))
    support.add_weighted_edges_from((int(left[t]), int(right[t]), float(flow[t]))
                                    for t in np.flatnonzero(flow > 1e-8))
    for component in nx.connected_components(support):
        if len(component) % 2:
            yield component
        elif len(component) > 2:
            tree = nx.gomory_hu_tree(support.subgraph(component), capacity="weight")
            for a, b, capacity in tree.edges(data="weight"):
                if capacity < 1 - 1e-7:
                    cut = nx.restricted_view(tree, [], [(a, b)])
                    shore = nx.node_connected_component(cut, a)
                    if len(shore) % 2:
                        yield shore


def rationalize(potentials, prices, sets):
    """Recover integer prices without depending on private solver state."""
    vals = [Fraction(float(v)).limit_denominator(65536) for v in [*potentials, *prices]]
    scale = lcm(*(f.denominator for f in vals))
    y = {i: int(scale*v) for i, v in enumerate(vals[:len(potentials)])}
    cuts = [(int(scale*v), s) for v, s in zip(vals[len(potentials):], sets)]
    return scale, y, cuts


def cutting_plane(w):
    """General weighted fallback. Solve over all legal edges and add violated odd cuts."""
    from scipy.optimize import linprog
    from scipy.sparse import coo_matrix, csr_matrix, vstack

    k = len(w)
    legal = compatibility(w, list(range(k)))
    left, right = np.where(np.triu(legal, 1))
    cost = (left // 2 != right // 2).astype(np.float64)
    incidence = coo_matrix((np.ones(2*len(left)), (np.r_[left, right],
                            np.tile(np.arange(len(left)), 2))), shape=(k, len(left))).tocsc()
    rows, sets, seen = [], [], set()
    while True:
        if len(left):
            lp = linprog(cost, A_ub=vstack(rows) if rows else None,
                         b_ub=-np.ones(len(rows)) if rows else None,
                         A_eq=incidence, b_eq=np.ones(k), method="highs-ds")
        if not len(left) or lp.status == 2:
            g = graph(list(range(k)), legal)
            match = maximum(g)
            if 2 * len(match) == k:
                raise ArithmeticError("LP contradicted a perfect matching")
            sep, odd = barrier(g, match)
            return proof(w, 0, {i: -1 for i in sep}, [(1, c) for c in odd]), "tutte"
        if not lp.success:
            raise ArithmeticError(lp.message)
        chosen = np.flatnonzero(lp.x > 1 - 1e-7)
        if 2 * len(chosen) == k:
            pairs = [(int(left[t]), int(right[t])) for t in chosen]
            scale, y, cuts = rationalize(lp.eqlin.marginals, -lp.ineqlin.marginals, sets)
            return proof(w, scale, y, cuts, pairs), "weighted"
        before = len(sets)
        for shore in separate(k, left, right, lp.x):
            if 0 in shore:
                shore = set(range(k)) - shore
            key = frozenset(shore)
            if key not in seen:
                mask = np.zeros(k, dtype=bool)
                mask[list(shore)] = True
                rows.append(csr_matrix(-(mask[left] != mask[right]).astype(np.float64)))
                sets.append(shore)
                seen.add(key)
        if len(sets) == before:
            raise ArithmeticError("no new violated odd cut for the fractional LP solution")
