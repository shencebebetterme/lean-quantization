"""Propose MiniLM matching certificates using only public SciPy and NetworkX APIs."""

import networkx as nx
import numpy as np
from scipy.optimize import linear_sum_assignment


def costs(w):
    """Count bad columns after widening each signed byte, one row at a time."""
    x = w.astype(np.int16)
    return np.vstack([np.sum(np.abs(x + row) > 128, axis=1, dtype=np.int64) for row in x])


def assignment_bound(c):
    """Relax symmetric pairing to a fixed-point-free permutation on the original K rows."""
    k = len(c)
    m = c.copy()
    np.fill_diagonal(m, k * int(c.max()) + 1)
    i, p = linear_sum_assignment(m)
    # Feasibility and equality on the optimal permutation give difference constraints.
    v = np.zeros(k, dtype=np.int64)
    for _ in range(k):
        u = m[i, p] - v[p]
        improved = (m - u[:, None]).min(axis=0)
        if np.array_equal(improved, v):
            # Adding both directed inequalities gives y_i + y_j <= 2 c_ij.
            return u + v
        v = improved
    raise ArithmeticError("failed to recover assignment potentials")


def sparse_edges(mask, degree):
    """Keep a few candidate partners per row. Lean checks all edges of the complete graph."""
    rng = np.random.default_rng(115)
    for i, row in enumerate(mask):
        js = np.flatnonzero(row)
        if js.size > degree:
            js = rng.choice(js, size=degree, replace=False)
        for j in js:
            yield i, int(j)


def price_odd_components(slack, gap):
    """Charge an odd connected component of the tight edges until a new edge is tight.

    The cut is valid on every edge because its price is the minimum slack
    across it. This sufficient heuristic closes all gaps in the pinned model.
    """
    cuts = []
    while gap > 0:
        graph = nx.from_numpy_array(slack == 0)
        odd = [s for s in nx.connected_components(graph) if len(s) % 2]
        if not odd:
            raise ArithmeticError("no odd tight component can close the remaining gap")
        members = np.zeros(len(slack), dtype=bool)
        members[list(min(odd, key=lambda s: (len(s), min(s))))] = True
        crosses = members[:, None] != members[None, :]
        price = int(slack[crosses].min())
        if price <= 0:
            raise ArithmeticError("expected positive slack across this component")
        slack[crosses] -= price
        gap -= price
        cuts.append((price, members))
    if gap != 0:
        raise ArithmeticError("odd cuts overshot the proposed matching cost")
    return cuts


def solve(c):
    """Try tight edges first. An attained dual bound certifies the search on a sparse graph."""
    k = len(c)
    if not k or k % 2 or c.shape != (k, k) or not np.array_equal(c, c.T) or np.min(c) < 0:
        raise ValueError("expected an even-order, symmetric, nonnegative cost matrix")
    y = assignment_bound(c)
    slack = 2*c - y[:, None] - y[None, :]
    np.fill_diagonal(slack, 0)
    if np.min(slack) < 0:
        raise ArithmeticError("infeasible assignment potentials")
    np.fill_diagonal(slack, -1)
    tight = slack == 0
    for degree in (12, 64):
        graph = nx.Graph()
        graph.add_nodes_from(range(k))
        graph.add_edges_from(sparse_edges(tight, degree))
        pairs = nx.max_weight_matching(graph, maxcardinality=True)
        if len(pairs) * 2 == k:
            return pairs, 2, y, []

    limit = 2
    while True:
        graph = nx.Graph()
        graph.add_nodes_from(range(k))
        candidates = np.triu(slack <= limit, 1)
        graph.add_weighted_edges_from((int(i), int(j), -int(slack[i, j]))
                                      for i, j in zip(*np.where(candidates)))
        pairs = nx.max_weight_matching(graph, maxcardinality=True)
        if len(pairs) * 2 == k:
            gap = sum(int(slack[i, j]) for i, j in pairs)
            return pairs, 2, y, price_odd_components(slack, gap)
        limit *= 2
