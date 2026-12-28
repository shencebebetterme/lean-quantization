#!/usr/bin/env python3
"""Train a small digit classifier and certify the impact of lowering its last DQ → Q."""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from certificate import certificate, counts
from dataset import DIGEST, DOI, NOTICE, fit, load, require
from model import ROOT, onnx_outputs, tosa_outputs

EXPECTED = dict(rows=1797, reference_correct=1589, direct_correct=1601, changes=40,
                improvements=24, regressions=12, wrong_switches=4, robust=1587)


def decisions(folder, codes, q, direct, a, b, c):
    body = "".join(json.dumps(row) + "\n" for row in codes.tolist())
    (folder / "scores.jsonl").write_text(body)
    gate = subprocess.run([ROOT / ".lake/build/bin/qaudit", "argmax", "1073741824", "31", "0", "0"],
                          input=body, text=True, capture_output=True, timeout=60)
    require(gate.returncode == int(np.any(a != b)), f"unexpected ArgMax gate status {gate.stderr}")
    received = [json.loads(line) for line in gate.stdout.splitlines()]
    # In the independent check, increase every competitor by one. An earlier
    # competitor wins a tie and a later one needs to exceed the current winner.
    cols = np.arange(codes.shape[1])
    reference = q[np.arange(len(q)), a].astype(np.int32)
    slack = reference[:, None] - q
    threshold = (cols[None, :] < a[:, None]).astype(np.int32) + (cols[None, :] != a[:, None])
    robust = np.all(slack >= threshold, axis=1)
    mismatch = (q != direct).sum(axis=1)
    for i, (row, r, d, fixed, margin, different) in enumerate(
            zip(received, a, b, c, robust, mismatch, strict=True)):
        want = dict(row=i, class_count=len(cols), onnx=int(r), tosa=int(d), corrected=int(fixed),
                    robust=bool(margin), winner_changed=bool(r != d), mismatching_codes=int(different))
        require(row == want, f"unexpected Lean decision on row {i}")
    require(not np.any(robust & (a != b)), "a certified stable row changed")
    (folder / "decisions.jsonl").write_text(gate.stdout)
    return robust


def experiment(folder, train, test, *, uci=True):
    tx, ty = train
    x, labels = test
    if uci:
        (folder / "NOTICE.txt").write_text(NOTICE, encoding="utf-8")
    w, bias, step = fit(tx, ty)
    scores, codes, q, a = onnx_outputs(folder, x, w, bias, step)
    (d, b), (corrected, c) = tosa_outputs(folder, codes)
    np.testing.assert_array_equal(corrected, q, strict=True)
    np.testing.assert_array_equal(c, a, strict=True)
    robust = decisions(folder, codes, q, d, a, b, c)
    total = counts(labels, a, b, robust)
    changed = np.where(a != b)[0]
    with (folder / "changed.csv").open("w", newline="") as fp:
        writer = csv.writer(fp)
        writer.writerow(["row", "label", "onnx", "direct", "corrected", "effect"])
        for i in changed:
            effect = "regression" if a[i] == labels[i] else (
                "improvement" if b[i] == labels[i] else "wrong_switch")
            writer.writerow([i, labels[i], a[i], b[i], c[i], effect])
    difference = q != d
    result = dict(dataset=DOI if uci else "test_fixture",
                  archive_sha256=DIGEST if uci else None, training_rows=len(tx),
                  first_scale=step, second_scale=2 * step, classes=codes.shape[1],
                  score_count=codes.size, changed_codes=int(difference.sum()),
                  affected_rows=int(difference.any(1).sum()),
                  corrected_changed_codes=int((q != corrected).sum()),
                  corrected_changed_decisions=int((a != c).sum()),
                  corrected_correct=int((c == labels).sum()), **total)
    if uci:
        require(total == EXPECTED and step == 16384 and result["changed_codes"] == 4411 and
                result["affected_rows"] == 1677, f"UCI regression {result}")
    np.savez_compressed(folder / "io.npz", x=x.astype(np.int32), weight=w, bias=bias, scale=step,
                        scores=scores.astype(np.int32), codes=codes, labels=labels,
                        reference_scores=q, direct_scores=d, corrected_scores=corrected,
                        onnx=a, direct=b, corrected=c, robust=robust)
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    print("Replaying the labeled score blocks in the Lean kernel", flush=True)
    certificate(folder, codes, labels, a, b, robust, independent=uci)
    if uci:
        for name in ("Cohort.lean", "NOTICE.txt"):
            require((folder / name).read_bytes() == Path(__file__).with_name(name).read_bytes(),
                    f"generated {name} differs from the checked-in fixture")
    (folder / "report.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    data = parser.add_mutually_exclusive_group(required=True)
    data.add_argument("--archive", type=Path, help="local copy of the original UCI ZIP")
    data.add_argument("--download", action="store_true", help="fetch the checksum-pinned archive from UCI")
    parser.add_argument("--output", type=Path, help="new directory to keep models, proofs and predictions")
    args = parser.parse_args()
    if args.output and args.output.exists():
        parser.error("output directory already exists")
    train, test = load(args.archive)
    if args.output:
        args.output.mkdir(parents=True)
        experiment(args.output.resolve(), train, test)
    else:
        with tempfile.TemporaryDirectory() as tmp:
            experiment(Path(tmp), train, test)


if __name__ == "__main__":
    main()
