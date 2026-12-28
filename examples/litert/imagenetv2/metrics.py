"""Paired, stable top-k statistics on every emitted score. No ML packages needed."""

from collections import Counter
from dataclasses import dataclass, field
from hashlib import sha256

from corpus import CLASSES, check
from protocol import ALL, WIDTH


# Convert a row of signed int8 bytes to a monotone offset representation.
# This preserves ranks and all pairwise differences in code units.
OFFSET = bytes(i ^ 128 for i in range(256))
GREATER = tuple(bytes(int(i > j) for i in range(256)) for j in range(256))


@dataclass(frozen=True)
class Order:
    leaders: tuple[int, ...]
    rank: int
    best: int
    worst: int
    ties: tuple[bool, bool]


def order(row, label):
    """Ranks are zero-based. Smaller output indices win ties, including at k=5."""
    check(len(row) == WIDTH and 1 <= label <= CLASSES, "bad shape or label")
    indices = sorted(range(WIDTH), key=row.__getitem__, reverse=True)
    value = row[label]
    best = row.translate(GREATER[value]).count(1)
    rank = best + row.count(value, 0, label)
    worst = best + row.count(value) - 1
    check(indices[rank] == label and indices[0] == row.index(max(row)), "rank cross-check")
    ties = tuple(row[indices[k - 1]] == row[indices[k]] for k in (1, 5))
    return Order(tuple(indices[:5]), rank, best, worst, ties)


@dataclass
class Changes:
    changed: int = 0
    rows: int = 0
    absolute_sum: int = 0
    squared_sum: int = 0
    maximum: int = 0
    largest_row_count: int = 0

    def add(self, old, new):
        if old == new:
            return
        errors = [abs(a - b) for a, b in zip(old, new, strict=True) if a != b]
        self.changed += len(errors)
        self.rows += 1
        self.absolute_sum += sum(errors)
        self.squared_sum += sum(e * e for e in errors)
        self.maximum = max(self.maximum, max(errors))
        self.largest_row_count = max(self.largest_row_count, len(errors))


@dataclass
class Paired:
    k: int
    table: Counter = field(default_factory=Counter)
    class_delta: Counter = field(default_factory=Counter)
    changed_classes: set = field(default_factory=set)

    def add(self, label, original, deployed, tie_slot):
        old = original.rank < self.k
        new = deployed.rank < self.k
        changed = set(original.leaders[:self.k]) != set(deployed.leaders[:self.k])
        if changed:
            self.changed_classes.add(label)
        self.class_delta[label] += int(new) - int(old)
        self.table.update({
            "correct": new,
            "both_correct": old and new,
            "lost": old and not new,
            "gained": not old and new,
            "both_wrong": not old and not new,
            "changed_set": changed,
            "changed_untied": changed and not (original.ties[tie_slot] or deployed.ties[tie_slot]),
            "tied_cutoff": deployed.ties[tie_slot],
            "guaranteed_correct": deployed.worst < self.k,
            "possibly_correct": deployed.best < self.k,
            "guaranteed_lost": original.worst < self.k <= deployed.best,
            "guaranteed_gained": deployed.worst < self.k <= original.best,
        })

    def report(self):
        return {
            **{key: int(value) for key, value in self.table.items()},
            "classes_changed_set": len(self.changed_classes),
            "classes_net_gain": sum(d > 0 for d in self.class_delta.values()),
            "classes_net_loss": sum(d < 0 for d in self.class_delta.values()),
            "classes_no_net_change": sum(d == 0 for d in self.class_delta.values()),
        }


class Measurement:
    """One split and one output boundary, always paired against the first named runtime."""

    def __init__(self, signed=False, start=0, modes=ALL, repaired=True):
        self.modes = modes
        self.corrections = modes[-2:] if repaired else ()
        self.start = start
        self.signed = signed
        self.n = 0
        self.hashes = {name: sha256() for name in self.modes}
        self.errors = {name: Changes() for name in self.modes}
        self.pairs = {name: [Paired(1), Paired(5)] for name in self.modes}

    def observe(self, rows):
        label = (self.start + self.n) % CLASSES + 1
        reference = rows[self.modes[0]]
        for name in self.corrections:
            check(rows[name] == reference, f"{name} differs from LiteRT on row {self.n}")
        if self.signed:
            reference = reference.translate(OFFSET)
        source_order = order(reference, label)
        observations = {}
        for name in self.modes:
            self.hashes[name].update(rows[name])
            row = rows[name].translate(OFFSET) if self.signed else rows[name]
            obs = source_order if row == reference else order(row, label)
            self.errors[name].add(reference, row)
            for slot, pair in enumerate(self.pairs[name]):
                pair.add(label, source_order, obs, slot)
            observations[name] = obs
        self.n += 1
        return observations

    def report(self):
        result = {}
        for name in self.modes:
            result[name] = {
                "sha256": self.hashes[name].hexdigest(),
                "errors": vars(self.errors[name]),
                **{f"top{p.k}": p.report() for p in self.pairs[name]},
            }
        return {"rows": self.n, "codes_per_mode": self.n * WIDTH, "modes": result}
