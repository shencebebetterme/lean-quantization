"""Precommitted search order and cost metric. No model or runtime dependencies."""
from plan import HERE, read, require
from collections import Counter
from itertools import combinations

PLAN = read(HERE / "plan.json")
CATALOGUE = PLAN["catalogue"]
PRICES = tuple(p["bytes"] for p in CATALOGUE)

def payload(ids):
    return sum(PRICES[i] for i in ids)


def valid(ids):
    return (list(ids) == sorted(set(ids)) and
            all(type(i) is int and 0 <= i < len(CATALOGUE) for i in ids))

def order():
    return sorted(combinations(range(len(PRICES)), 2), key=lambda p: (payload(p), p))


def blocked(recovered, singles):
    for size in range(1, len(recovered)+1):
        for targets in combinations(recovered, size):
            if all(not set(targets) <= set(good) for good in singles):
                return list(targets)
    return None


def find_first(evaluate):
    require(evaluate(()) == [], "empty intervention already restored a development anchor")
    singles = [evaluate((i,)) for i in range(len(PRICES))]
    best = min(range(len(singles)), key=lambda i: (-len(singles[i]), PRICES[i], i))
    if len(singles[best]) < len(PLAN["anchors"]):
        for ids in order():
            recovered = evaluate(ids)
            target = blocked(recovered, singles)
            if target:
                return list(ids), target
    require(singles[best], "no repair within two projections")
    return [best], singles[best]


def calls(ids, utterances, steps):
    """Expected oneDNN calls. The newly recoded sites run inside stock ORT."""
    result = Counter()
    for group in CATALOGUE:
        if group["id"] in ids:
            continue
        for site in group["sites"]:
            if site["part"] == "decoder_with_past":
                m, count = 1, steps - utterances
            elif site["part"] == "encoder" or len(group["sites"]) == 1:
                m, count = 1500, utterances
            else:
                m, count = 2, utterances
            k, n = site["k"], site["n"]
            result[f"{m}x{k}:{k}x{n}"] += count
    return result
