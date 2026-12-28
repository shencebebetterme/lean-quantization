"""Replay an exploratory one-cell, two-read Whisper counterfactual."""
from common import (ROOT, START, corpus, decoder, digest, fingerprint, masks,
                    validate, write_json)
import subprocess

import numpy as np

from cross import TREATMENTS, intervene
from evidence import distance, first_change, save
from export import checked
from measure import capture, divergence
from probe import inspect_cell
import recognize as r


# First value-cache substitution in the pinned sample that increased edit cost.
# This coordinate was localized by bisecting changed cells in C order.
UID = "5639-40744-0032"
KEY = "past_key_values.1.encoder.value"
SLOT = (0, 5, 147, 23)
PULSES = (12, 13)


class TimedReads:
    """A cached call sees one alternate V tensor only at specified generation steps."""

    def __init__(self, engine, alternate, schedule, reset=None):
        self.engine = engine
        self.alternate = alternate
        self.schedule = schedule
        self.reset = reset
        self.at = 0
        self.applied = []
        self.self_changed = {}

    def get_outputs(self):
        return self.engine.get_outputs()

    def run(self, outputs, feed):
        self.at += 1
        if self.at in self.schedule:
            feed = feed | {KEY: self.alternate}
            self.applied.append(self.at)
        result = self.engine.run(outputs, feed)
        if self.reset is not None and self.at == self.schedule[-1]:
            # Retain *all* current logits. Restore only the next self-attention state.
            for i, spec in enumerate(self.get_outputs()[1:], 1):
                key = spec.name.replace("present.", "past_key_values.")
                previous = self.reset[key]
                self.self_changed[key] = int(np.count_nonzero(
                    result[i].view("<u4") != previous.view("<u4")))
                result[i] = previous
        return result


def ranked_cell(base, donor):
    counts = {}
    rank = 0
    for name in TREATMENTS["values"]:
        diff = base[name].view("<u4") != donor[name].view("<u4")
        counts[name] = int(diff.sum())
        if name == KEY:
            validate(diff[SLOT], "selected cell no longer differs")
            rank += int(diff.ravel()[:np.ravel_multi_index(SLOT, diff.shape)].sum())
        elif KEY not in counts:
            rank += counts[name]
    return dict(key=KEY, position=list(SLOT), changed_values=counts, rank=rank)


def locate_values(base, donor, evaluate):
    """Find neighboring C-order prefixes with costs on opposite sides of the baseline."""
    slots = [(k, np.flatnonzero(base[k].view("<u4") != donor[k].view("<u4")))
             for k in TREATMENTS["values"]]
    samples = []

    def probe(n):
        state = base.copy()
        remaining = n
        for k, indices in slots:
            if remaining <= 0:
                break
            state[k] = base[k].copy()
            take = indices[:remaining]
            state[k].flat[take] = donor[k].flat[take]
            remaining -= len(take)
        cost = evaluate(state)
        samples.append([n, cost])
        return cost

    lo, hi = 0, sum(len(ix) for _, ix in slots)
    baseline = probe(lo)
    validate(probe(hi) > baseline, "this utterance does not get worse after value substitution")
    while hi > lo+1:
        mid = (lo+hi)//2
        if probe(mid) > baseline:
            hi = mid
        else:
            lo = mid
    rank = lo
    for name, indices in slots:
        if lo < len(indices):
            slot = np.unravel_index(indices[lo], base[name].shape)
            return dict(key=name, position=[int(x) for x in slot], rank=rank, probes=samples)
        lo -= len(indices)
    raise ValueError("missing differing cell")


def measure(cache, out, *, locate=None):
    checked(cache, out)
    subprocess.run(["lake", "--wfail", "build", "qgreedy"], check=True, cwd=ROOT)
    tok, normalize = decoder(cache)
    mask = masks(cache)
    uid, text, size, x = next(corpus(cache, [locate or UID]))
    words = normalize(text).split()
    enc, prompt, step = r.sessions(cache, out, "recode")
    raw = r.session(out / "decoder.raw.onnx", out / "kernel.so")
    hidden = r.features_to_hidden(enc, x)
    row, state = r.decode_stage(prompt, START, hidden=hidden)
    _, donor = r.decode_stage(raw, START, hidden=hidden)
    if locate is not None:
        def evaluate(initial):
            test = r.complete(row, initial, step, mask, tok, normalize)
            return distance(words, test.words)
        result = locate_values(state, donor, evaluate)
        print(uid, result, flush=True)
        write_json(out / "location.json", dict(uid=uid, **result))
        return
    detail = ranked_cell(state, donor)
    detail.update(inspect_cell(out, hidden, state, donor, KEY, SLOT))
    alt = state[KEY].copy()
    alt[SLOT] = donor[KEY][SLOT]
    validate(np.count_nonzero(alt.view("<u4") != state[KEY].view("<u4")) == 1,
             "pulse must change exactly one stored binary32 cell")
    baseline = r.complete(row, state, step, mask, tok, normalize)
    observed = {"recode": capture(baseline, hidden)}
    events = {}

    def add(key, trace):
        observed[key] = capture(trace, hidden)
        events[key] = divergence(trace, baseline)
        return distance(words, trace.words)

    def timed(key, schedule, reset=None):
        wrapped = TimedReads(step, alt, schedule, reset)
        t = r.complete(row, state, wrapped, mask, tok, normalize)
        validate(tuple(wrapped.applied) == schedule, "missing scheduled reads")
        return add(key, t), t, wrapped.self_changed

    base_cost = distance(words, baseline.words)
    values = intervene(state, donor, TREATMENTS["values"])
    add("values", r.complete(row, values, step, mask, tok, normalize))
    add("isolated", r.complete(row, state | {KEY: alt}, step, mask, tok, normalize))
    restore = donor[KEY].copy()
    restore[SLOT] = state[KEY][SLOT]
    add("restore", r.complete(row, values | {KEY: restore}, step, mask, tok, normalize))
    worse, later, _ = timed("pair", PULSES)
    first = first_change(later.tokens, baseline.tokens)
    validate(worse > base_cost and first is not None and first > PULSES[-1],
             "delayed edit-cost increase did not reproduce on this host")
    pristine = state.copy()
    for i in range(PULSES[-1]):
        _, update = r.decode_stage(step, baseline.tokens[i:i+1], state=pristine)
        pristine.update(update)
    _, reset, changed = timed("reset", PULSES, pristine)
    start = PULSES[-1]+1
    validate(sum(changed.values()) > 0 and reset.tokens == baseline.tokens and
             reset.logits[:start].tobytes() == later.logits[:start].tobytes() and
             reset.logits[start:].tobytes() == baseline.logits[start:].tobytes(),
             "reset did not block the change")
    singles = []
    for t in range(1, len(baseline.tokens)):
        k = f"read{t:02}"
        cost, _, _ = timed(k, (t,))
        singles.append(cost)
        if t % 8 == 0:
            print(f"tested {t}/{len(baseline.tokens)-1} singleton schedules", flush=True)
    detail.update(schedule=list(PULSES), self_changes_at_reset=changed,
                  solo_costs=singles, trigger_step=first)
    record = dict(uid=uid, samples=size, reference=words, features=fingerprint(x),
                  observed=observed, versus_recode=events)
    write_json(out / "cell.json", record)
    metadata = dict(cell=detail, graphs_sha256=digest(out / "graphs.json"))
    save(out / "cell-evidence", [record], metadata)
    print("isolated cell", UID, KEY, SLOT, "baseline", base_cost, "pair", worse,
          "singletons", sorted(set(singles)), "first differing decision", first, flush=True)
