"""Find small inconsistent connected families for the Lean clause checker."""

import numpy as np


def bits(mask):
    return int.from_bytes(np.packbits(mask, bitorder="little").tobytes(), "little")


def members(mask):
    while mask:
        bit = mask & -mask
        yield bit.bit_length() - 1
        mask ^= bit


def propose(bad, allowed, depth):
    """Search for a lower bound of |union| + depth.

    bad[a,i] records whether site a needs to modify original pair i.
    allowed[r][a,j] tells whether row r may safely pair with j in site a.
    Only a few rows r are needed. Every final clause is checked from W.
    """
    labels = {j: bits(bad[:, j]) for j in np.flatnonzero(bad.sum(axis=0) > 1).tolist()}
    preference = sorted(labels, key=lambda j: labels[j].bit_count())
    all_rows = (1 << (2*bad.shape[1])) - 1
    forced = bits(np.repeat(bad.any(axis=0), 2))
    safe = {r: [bits(s) for s in mask] for r, mask in allowed.items()}

    def conflicting(selected, row, restricted):
        # A label connects all sites for which that pair is bad. Compute
        # components in the bipartite graph with sites on the opposite side.
        seen = 0
        for i in selected:
            if seen & labels[i]:
                continue
            cluster = labels[i]
            while True:
                before = cluster
                for j in selected:
                    if cluster & labels[j]:
                        cluster |= labels[j]
                if before == cluster:
                    break
            seen |= cluster
            neighbors = forced if restricted else all_rows
            for site in members(cluster):
                neighbors &= safe[row][site]
            if not neighbors:
                return list(members(cluster))
        # A single site can already require a donor from outside the
        # demanded pairs, even if it has no remaining link to another site.
        for site, mask in enumerate(safe[row]):
            if not (mask & (forced if restricted else all_rows)):
                return [site]
        return None

    def clause(used, last):
        # Try to remove less frequent labels first. A restricted clause
        # may require an otherwise optional donor, so use it only at leaves.
        for restricted in ([False, True] if last else [False]):
            for row in safe:
                selected = set(labels) - used
                if not conflicting(selected, row, restricted):
                    continue
                for i in preference:
                    if i in selected and conflicting(selected - {i}, row, restricted):
                        selected.remove(i)
                choices = sorted(selected)
                sites = conflicting(selected, row, restricted)
                # The Lean induction goes from the suffix to the head.
                chain = [sites.pop(0)]
                while sites:
                    reached = bad[chain][:, choices].any(axis=0)
                    j = next(j for j in sites if (reached & bad[j, choices]).any())
                    sites.remove(j)
                    chain.insert(0, j)
                return dict(row=row, restricted=restricted, labels=choices, chain=chain)
        return None

    clauses = []

    def prove(used):
        if len(used) == depth:
            return True
        last = len(used) + 1 == depth
        proof = next((c for c in clauses if used.isdisjoint(c["labels"])
                      and (last or not c["restricted"])), None)
        if proof is None:
            proof = clause(used, last)
            if proof is None:
                return False
            clauses.append(proof)
        return all(prove(used | {i}) for i in proof["labels"])

    return [depth, clauses] if prove(set()) else None
