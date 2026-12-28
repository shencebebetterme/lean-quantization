"""Audit the published score rows offline, or reduce a fresh ImageNetV2 run."""

import argparse
from contextlib import ExitStack
from hashlib import sha256
from itertools import combinations, repeat
import json
import lzma
from math import prod
from pathlib import Path

from corpus import CLASSES, SPLITS, TOTAL, check
from metrics import Measurement
from protocol import (ALL, CPU, CPU_FIELDS, DIAGNOSTICS, HEADER, HERE, LAYERS, ROW_BYTES, WIDTH,
                      STEM, WITNESS, unpack)
from witnesses import Cases, COUNTS, lane_rows


EVIDENCE = HERE / "evidence"
SCORE_BYTES = len(ALL) * WIDTH
CPU_VS_REFERENCE = ("reference", "builtin", "default")


def directory(modes):
    return {ALL: EVIDENCE, CPU: EVIDENCE / "cpu", STEM: EVIDENCE / "stem"}[modes]


def profile(manifest):
    names = set(manifest["tosa_sha256"])
    if names == set(STEM[1:]):
        return STEM
    for modes in (ALL, CPU):
        compiled = modes[-2:] if modes == CPU else modes[1:]
        if names == {name + suffix for name in compiled for suffix in ("", "-taps")}:
            return modes
    raise ValueError("unknown deployments in manifest")


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, data):
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def score_rows(path, digest, modes=ALL):
    """Read the exact 5 × 1001 byte vectors in each row, including both corrected outputs."""
    h = sha256()
    with lzma.open(path, "rb") as src:
        for i in range(TOTAL):
            raw = src.read(SCORE_BYTES)
            check(len(raw) == SCORE_BYTES, f"truncated scores at row {i}")
            h.update(raw)
            yield {mode: raw[j * WIDTH:(j + 1) * WIDTH] for j, mode in enumerate(modes)}
        check(not src.read(1), "extra scores after end of split")
    check(h.hexdigest() == digest, f"score bytes changed in {path}")


def summarize(split, measurement):
    anchor = next(iter(measurement["modes"]))
    print(f"{split} ({measurement['rows']} rows). Counts, with transitions vs {anchor}:")
    for name, stats in measurement["modes"].items():
        def short(k):
            table = stats[f"top{k}"]
            return (f"top-{k} {table['correct']:5d} "
                    f"(lost {table['lost']:3d}, gained {table['gained']:3d})")
        print(f"  {name:8s} {short(1)}  {short(5)}  {stats['errors']['changed']:7d} changed codes")


def same_baseline(document, baseline, left="reference", right="source"):
    """The second run must use identical inputs and reproduce the first reference run."""
    check(document["ordered_crop_hashes_sha256"] == baseline["ordered_crop_hashes_sha256"],
          "input crop order or bytes changed")
    for boundary, key in (("scores", "sha256"), ("logits", "sha256"),
                          ("body", "digest_of_row_digests")):
        check(document[boundary]["modes"][left][key] ==
              baseline[boundary]["modes"][right][key], f"{left} drift in {boundary}")


def offline(split, modes):
    folder = directory(modes)
    document = load(folder / f"{split}.json")
    check(document["run"]["archive_sha256"] == SPLITS[split][2], "wrong dataset digest")
    measurement = Measurement(modes=modes)
    alternate = Measurement(modes=CPU_VS_REFERENCE, repaired=False)
    if modes == STEM:
        cases = Cases(load(folder / "channels.json"))
        diagnostics = lane_rows(folder / f"{split}.lanes.xz", document["cases"]["lane_sha256"])
    else:
        diagnostics = repeat(None, TOTAL)
    records = score_rows(folder / f"{split}.scores.xz", document["scores_sha256"], modes)
    for i, (rows, raw) in enumerate(zip(records, diagnostics, strict=True)):
        orders = measurement.observe(rows)
        if modes == STEM:
            cases.observe(i, raw, rows, orders)
        if modes == CPU:
            alternate.observe(rows)
    check(measurement.report() == document["scores"], f"{split}: output statistics mismatch")
    if modes == CPU:
        same_baseline(document, load(EVIDENCE / f"{split}.json"))
        check(alternate.report() == document["cpu_vs_reference"], "CPU pair mismatch")
    if modes == STEM:
        same_baseline(document, load(directory(CPU) / f"{split}.json"), "default", "default")
        report = cases.report(document["body"]["modes"]["single"],
                              document["logits"]["modes"]["single"]["errors"])
        check(document["cases"] == report, "counterfactual lane report mismatch")
    summarize(split, measurement.report())


class Layers:
    def __init__(self, sizes):
        self.sizes = sizes
        self.changes = [0] * LAYERS
        self.changed_rows = [0] * LAYERS
        self.h = sha256()

    def observe(self, digest, logits, source, changes):
        self.h.update(digest)
        if not changes:
            return
        for j, (count, size) in enumerate(zip(changes, self.sizes, strict=True)):
            check(count <= size, f"impossible difference count at layer {j + 1}")
            self.changes[j] += count
            self.changed_rows[j] += int(count > 0)
        check(changes[-1] == sum(a != b for a, b in zip(logits, source[1], strict=True)),
              "classifier activation counts disagree with logits")
        check((sum(changes) == 0) == (digest == source[0]), "inconsistent activation digest")

    def report(self):
        return {
            "digest_of_row_digests": self.h.hexdigest(),
            "changed_per_layer": self.changes,
            "rows_changed_per_layer": self.changed_rows,
            "changed": sum(self.changes),
        }


def derive(output, split, manifest, views, modes):
    run = manifest["splits"][split]
    n = run["count"]
    check(1 <= n <= TOTAL and run["archive_sha256"] == SPLITS[split][2], "bad split manifest")
    pinned = load(HERE.parent / "results.json")
    check(manifest["packages"] == pinned["packages"], "wrong runtime/compiler version")
    check(len(manifest["coral_sha256"]) == 2 and all(
        pinned["assets_sha256"].get(k) == v for k, v in manifest["coral_sha256"].items()),
        "wrong Coral inputs")
    sizes = [prod(layer[1:]) for layer in pinned["body"]["layout"]]
    check(len(sizes) == LAYERS and sum(sizes) == pinned["body"]["activation_count"],
          "unexpected body layout")
    layers = {name: Layers(sizes) for name in modes}
    logits, scores = Measurement(signed=True, modes=modes), Measurement(modes=modes)
    alternate = Measurement(modes=CPU_VS_REFERENCE, repaired=False)
    diagnostics = {key: {"rows": 0, "changed": 0} for key in CPU_FIELDS}
    raw_hash, score_hash, crop_hash = sha256(), sha256(), sha256()
    with ExitStack() as files:
        src = files.enter_context((output / f"{split}.rows").open("rb"))
        out = files.enter_context(lzma.open(output / f"{split}.scores.xz", "wb", preset=5))
        if modes == STEM:
            channels = load(output / "channels.json")
            check(channels == load(directory(STEM) / "channels.json"), "stem parameters changed")
            cases = Cases(channels)
            lanes = files.enter_context(lzma.open(output / f"{split}.lanes.xz", "wb", preset=5))
        for i in range(n):
            row = src.read(ROW_BYTES)
            if modes == CPU:
                row += src.read(DIAGNOSTICS.size)
                details = DIAGNOSTICS.unpack(row[ROW_BYTES:])
                for key, count in zip(CPU_FIELDS, details, strict=True):
                    diagnostics[key]["rows"] += int(count > 0)
                    diagnostics[key]["changed"] += count
            if modes == STEM:
                row += src.read(WITNESS.size)
            label, photo, crop, data = unpack(row[:ROW_BYTES], modes)
            raw_hash.update(row)
            check(label == i % CLASSES + 1, f"wrong label on row {i}")
            crop_hash.update(crop)
            views[split].append((photo, crop, label, sha256(row[HEADER.size:]).digest()))
            for mode in modes:
                digest, values, _, changes = data[mode]
                layers[mode].observe(digest, values, data[modes[0]], changes)
                if mode in modes[-2:]:
                    check(digest == data[modes[0]][0] and not any(changes),
                          f"corrected activations differ on row {i}")
            if modes == CPU:
                check(data["reference"][3][:3] == (0, 0, details[2]), "op 3 counts disagree")
            if modes == ALL:
                check(data["single"][3][0] == data["first"][3][0], "stem counts disagree")
            logits.observe({mode: data[mode][1] for mode in modes})
            outputs = {mode: data[mode][2] for mode in modes}
            orders = scores.observe(outputs)
            if modes == STEM:
                changes = data["single"][3]
                raw = COUNTS.pack(changes[0], changes[-1], sum(changes)) + row[ROW_BYTES:]
                cases.observe(i, raw, outputs, orders)
                lanes.write(raw)
            if modes == CPU:
                alternate.observe(outputs)
            block = b"".join(outputs.values())
            score_hash.update(block)
            out.write(block)
        check(not src.read(1), "trailing capture rows")
    check(raw_hash.hexdigest() == run["rows_sha256"], "corrupted capture")
    report = {
        **{k: v for k, v in manifest.items() if k != "splits"},
        "run": run,
        "split": split,
        "ordered_crop_hashes_sha256": crop_hash.hexdigest(),
        "body": {"codes_per_mode": n * sum(sizes), "codes_per_image_per_layer": sizes,
                 "modes": {mode: layers[mode].report() for mode in modes}},
        "logits": logits.report(),
        "scores": scores.report(),
        "scores_sha256": score_hash.hexdigest(),
    }
    if modes == CPU:
        report["cpu_vs_reference"] = alternate.report()
        report["diagnostics"] = diagnostics
    if modes == STEM:
        report["cases"] = cases.report(report["body"]["modes"]["single"],
                                       report["logits"]["modes"]["single"]["errors"])
    write(output / f"{split}.json", report)
    summarize(split, scores.report())
    return report


def overlap(views):
    """Exact raw-byte and post-crop intersections. This is not a near-duplicate detector."""
    result = {}
    seen = {}
    for items in views.values():
        for _, crop, _, digest in items:
            check(seen.setdefault(crop, digest) == digest, "same crop, inconsistent output")
    for index, name in enumerate(("encoded", "cropped")):
        hashes = {key: {r[index] for r in value} for key, value in views.items()}
        labels = {}
        for items in views.values():
            for row in items:
                labels.setdefault(row[index], set()).add(row[2])
        result[name] = {
            "distinct": len(labels),
            "with_multiple_labels": sum(len(v) > 1 for v in labels.values()),
            "intersection": {
                "+".join(group): len(set.intersection(*(hashes[key] for key in group)))
                for length in range(1, len(hashes) + 1)
                for group in combinations(hashes, length)
            },
        }
    return result


def smoke(output, name, modes, report):
    """Compare a partial run byte for byte with the same published prefix."""
    folder = directory(modes)
    baseline = load(folder / f"{name}.json")
    for key in ("tosa_sha256", "coral_sha256", "packages"):
        check(report[key] == baseline[key], f"unexpected {key} in smoke test")
    count = report["run"]["count"]
    scores = f"{name}.scores.xz"
    with lzma.open(output / scores, "rb") as src:
        for i, row in enumerate(score_rows(folder / scores, baseline["scores_sha256"], modes)):
            if i < count:
                check(src.read(SCORE_BYTES) == b"".join(row.values()), f"score drift on row {i}")
        check(not src.read(1), "extra smoke-test scores")
    if modes == STEM:
        lanes = f"{name}.lanes.xz"
        with lzma.open(output / lanes, "rb") as src:
            for i, raw in enumerate(lane_rows(folder / lanes, baseline["cases"]["lane_sha256"])):
                if i < count:
                    check(src.read(len(raw)) == raw, f"stem drift on row {i}")
            check(not src.read(1), "extra smoke-test diagnostics")


def audit(output):
    manifest = load(output / "manifest.json")
    names = manifest["splits"]
    modes = profile(manifest)
    folder = directory(modes)
    check(names and set(names) <= set(SPLITS), "bad split list")
    views = {name: [] for name in SPLITS if name in names}
    full = []
    for name in views:
        report = derive(output, name, manifest, views, modes)
        if report["run"]["count"] == TOTAL:
            full.append(name)
        else:
            smoke(output, name, modes, report)
    if len(full) == len(SPLITS):
        write(output / "overlap.json", overlap(views))
        full.append("overlap")
    for name in full:
        filename = f"{name}.json"
        expected = EVIDENCE if name == "overlap" else folder
        check(load(output / filename) == load(expected / filename),
              f"{filename} differs from checked-in results")
    if full:
        print("Full splits matched pinned results.")
    if any(name not in full for name in views):
        print("Smoke-test prefixes matched. No accuracy claim for partial splits.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, help="audit a new capture, CPU or stem run")
    parser.add_argument("--split", choices=[*SPLITS, "all"], help="default: matched")
    parser.add_argument("--profile", choices=["all", "reference", "cpu", "stem"], default="all")
    args = parser.parse_args()
    if args.run:
        if args.profile != "all" or args.split is not None:
            parser.error("a fresh run selects its own profile and splits")
        audit(args.run)
    else:
        for profile_name, modes in (("reference", ALL), ("cpu", CPU), ("stem", STEM)):
            if args.profile in ("all", profile_name):
                for name in SPLITS if args.split == "all" else [args.split or "matched"]:
                    offline(name, modes)


if __name__ == "__main__":
    main()
