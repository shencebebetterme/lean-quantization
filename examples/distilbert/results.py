"""Canonical output bytes, paired changes and an independently checkable decision report."""
import csv
from hashlib import sha256
import json
import re

import numpy as np

from sst2 import N, digest, schedules, validate, write_json
from proof import prove

BASE = ("recode", "raw", "reduced", "fp32")
EXTRA = ("split", "full", "reduced-raw", "head-raw", "encoder-raw", "optimized-full",
         "optimized-recode", "optimized-fp32")
DNNL = ("dnnl-avx2", "dnnl-vnni")


def names(schedule, dnnl):
    return BASE if schedule != "ordered" else BASE + EXTRA + (DNNL if dnnl else ())


def keys(dnnl):
    return sorted(f"{s}/{name}" for s in schedules() for name in names(s, dnnl))


def compare(a, b, labels):
    p, q = a.argmax(1), b.argmax(1)
    first, second = p == labels, q == labels
    absdiff = np.abs(a.astype("f8") - b.astype("f8"))
    diff = a.view("<u4") != b.view("<u4")
    changed = p != q
    return dict(before=int(first.sum()), after=int(second.sum()),
                changes=int(changed.sum()), lost=int((first & ~second).sum()),
                gained=int((~first & second).sum()), equal=not diff.any(),
                differing_words=int(diff.sum()), differing_rows=int(diff.any(axis=1).sum()),
                mean_absolute=float(absdiff.mean()), maximum_absolute=float(absdiff.max()))


def comparisons(scores, labels):
    refs = [(s + "/fp32", s + "/recode") for s in schedules()]
    for key in sorted(scores):
        group, name = key.split("/")
        targets = [group + "/recode", group + "/fp32"]
        if group != "ordered":
            targets.append("ordered/" + name)
        if name.startswith("optimized-") and name != "optimized-fp32":
            targets.append("ordered/optimized-fp32")
        for other in targets:
            if key != other and (key, other) not in refs and (other, key) not in refs:
                refs.append((other, key))
    refs += [("ordered/" + a, "ordered/" + b)
             for a, b in [("reduced", "reduced-raw"), ("raw", "encoder-raw"),
                          ("optimized-recode", "optimized-full"), ("raw", "dnnl-avx2")]
             if "ordered/" + b in scores]
    return [(a, b, compare(scores[a], scores[b], labels)) for a, b in refs]


def summarize(scores, labels, links=None):
    validate(len(labels) == N and set(labels.tolist()) == {0, 1}, "bad validation labels")
    results = {}
    for name, a in sorted(scores.items()):
        validate(a.shape == (N, 2) and a.dtype == np.dtype("<f4")
                 and np.isfinite(a).all(), "invalid score array")
        pred = a.argmax(1).astype("u1")
        cm = np.bincount(2*labels + pred, minlength=4).reshape(2, 2)
        result = dict(correct=int((pred == labels).sum()), accuracy=float((pred == labels).mean()),
                      confusion=cm.tolist(), ties=int((a[:, 0] == a[:, 1]).sum()),
                      scores_sha256=sha256(a.tobytes()).hexdigest(),
                      predictions_sha256=sha256(pred.tobytes()).hexdigest())
        results[name] = result
    pairs = (comparisons(scores, labels) if links is None else
             [(a, b, compare(scores[a], scores[b], labels)) for a, b in links])
    report = dict(rows=N, labels_sha256=sha256(labels.tobytes()).hexdigest(),
                  results=results, comparisons=[dict(source=a, target=b, **r) for a, b, r in pairs])
    return report, pairs


def save(path, scores, columns=None):
    header = keys("ordered/dnnl-vnni" in scores) if columns is None else sorted(columns)
    validate(sorted(scores) == header, "missing or extra variants")
    with path.open("w", newline="", encoding="ascii") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["idx", *header])
        words = [scores[key].view("<u4") for key in header]
        for i in range(N):
            writer.writerow([i, *(f"{w[i,0]:08x}/{w[i,1]:08x}" for w in words)])


def read(path, columns=None):
    with path.open(newline="", encoding="ascii") as f:
        rows = csv.reader(f)
        header = next(rows)
        valid = (["idx", *keys(True)], ["idx", *keys(False)]) if columns is None else (
            ["idx", *sorted(columns)],)
        validate(header in valid, "bad result header")
        names = header[1:]
        scores = {k: np.empty((N, 2), dtype="<u4") for k in names}
        for i in range(N):
            row = next(rows, [])
            validate(len(row) == len(header) and row[0] == str(i), "wrong row width, ID or row count")
            for key, value in zip(names, row[1:], strict=True):
                validate(re.fullmatch(r"[0-9a-f]{8}/[0-9a-f]{8}", value), "bad logit bits")
                scores[key][i] = [int(v, 16) for v in value.split("/")]
        validate(next(rows, None) is None, "unexpected rows")
    return {k: v.view("<f4") for k, v in scores.items()}


def replay(evidence, output, labels, *, nanoda=False, create=False, columns=None, links=None,
           identical=None):
    path = evidence / "logits.csv"
    scores = read(path, columns)
    report, pairs = summarize(scores, labels, links)
    report["logits_sha256"] = digest(path)
    path = evidence / "decisions.json"
    if create:
        write_json(path, report)
    else:
        validate(json.loads(path.read_text(encoding="utf-8")) == report, "decision report changed")
    if identical is None:
        identical = [("ordered/" + a, "ordered/" + b) for a, b in [
            ("recode", "split"), ("reduced", "reduced-raw"), ("raw", "dnnl-avx2"),
            ("recode", "dnnl-vnni")] if "ordered/" + b in scores]
    for reference, target in identical:
        validate(scores[reference].tobytes() == scores[target].tobytes(),
                 f"{reference} and {target} logits differ")
    checked = prove(output, labels, scores, pairs, nanoda=nanoda)
    print(f"Checked {N} rows × {len(scores)} runs and {len(pairs)} comparisons", flush=True)
    write_json(output / "replay.json", checked)
    if not create:
        published = json.loads((evidence / "capture.json").read_text(encoding="utf-8"))
        validate(checked["proof_sha256"] == published["logits"]["proof_sha256"],
                 "proof regeneration hash mismatch")
    return checked
