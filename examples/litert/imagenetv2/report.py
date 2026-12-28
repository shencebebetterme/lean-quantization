"""Rebuild or verify the data embedded in the standalone bilingual experiment page."""

import argparse
from base64 import b64encode
from hashlib import sha256
import json
from pathlib import Path

import catalog
import sparse_core
from audit import EVIDENCE, directory, load, same_baseline, score_rows
from corpus import CLASSES, SPLITS, TOTAL, check
from metrics import Measurement
from protocol import ALL, CPU, HERE, STEM, WITNESS
from witnesses import Cases, COUNTS, lane_rows, real


PAGE = HERE / "index.html"
OPEN = '<script id="observations" type="application/json">'
CLOSE = '</script>'
PROFILES = {"reference": ALL, "cpu": CPU, "stem": STEM}


def encode(a, b):
    """One byte per example. Two correctness pairs, two switches and two tie flags."""
    flags = [a.rank < 1, b.rank < 1, a.rank < 5, b.rank < 5, a.leaders[0] != b.leaders[0],
             set(a.leaders) != set(b.leaders), a.ties[0] or b.ties[0], a.ties[1] or b.ties[1]]
    return sum(int(hit) << i for i, hit in enumerate(flags))


def event(raw, i, orders, rows, cases):
    """Only emit diagnostics for a switch with one measured change at the cut."""
    cases.observe(i, raw, rows, orders)
    n, logits, body = COUNTS.unpack_from(raw)
    a, b = orders["default"].leaders[0], orders["single"].leaders[0]
    if n != 1 or a == b:
        return None
    lane, x, old, new, m, s, bits, product = WITNESS.unpack_from(raw, COUNTS.size)
    c = (lane - 1) % 32
    q = new + 128
    before, after = rows["default"], rows["single"]
    return {
        "row": i, "winners": [a, b],
        "pairs": [[before[a], before[b]], [after[a], after[b]]],
        "offset": lane - 1, "values": [old, new],
        "acc": x, "scale": real(bits), "rounded": real(product), "fixed": x * m / (1 << s),
        "thresholds": cases.tables[c][q:q + 2],
        "body": body, "logits": logits,
        "scores": sum(v != w for v, w in zip(before, after, strict=True)),
        "tied": orders["default"].ties[0] or orders["single"].ties[0],
    }


def bounds(m):
    return [[m[f"top{k}"][key] for key in ("guaranteed_correct", "possibly_correct", "tied_cutoff")]
            for k in (1, 5)]


def run(split, modes, document, masks):
    folder = directory(modes)
    rows = score_rows(folder / f"{split}.scores.xz", document["scores_sha256"], modes)
    stats = Measurement(modes=modes)
    mask = {key: bytearray() for key in modes[1:]}
    results = {"variants": {}, "sha256": document["scores_sha256"]}
    if modes == STEM:
        diagnostics = lane_rows(folder / f"{split}.lanes.xz", document["cases"]["lane_sha256"])
        cases = Cases(load(folder / "channels.json"))
        events = []
    else:
        diagnostics = [None] * TOTAL
    for i, (vectors, raw) in enumerate(zip(rows, diagnostics, strict=True)):
        orders = stats.observe(vectors)
        for key, field in mask.items():
            field.append(encode(orders[modes[0]], orders[key]))
        if modes == STEM:
            item = event(raw, i, orders, vectors, cases)
            if item:
                events.append(item)
    check(stats.report() == document["scores"], "score report differs from observations")
    if modes == STEM:
        summary = cases.report(document["body"]["modes"]["single"],
                               document["logits"]["modes"]["single"]["errors"])
        check(summary == document["cases"], "lane report differs from observations")
        check(len(events) == cases.histogram_flips[1], "missing one-byte switches")
        results.update({"events": events, "one": cases.histogram[1]})
    results["anchorBounds"] = bounds(document["scores"]["modes"][modes[0]])
    for key, field in mask.items():
        measured = document["scores"]["modes"][key]
        scores = measured["errors"]
        logits = document["logits"]["modes"][key]["errors"]
        layers = document["body"]["modes"][key]["changed_per_layer"]
        check(layers[-1] == logits["changed"], "inconsistent logit counts")
        encoded = b64encode(field).decode("ascii")
        if encoded not in masks:
            masks.append(encoded)
        results["variants"][key] = {
            "mask": masks.index(encoded), "layers": layers, "bounds": bounds(measured),
            "scores": [scores["changed"], scores["rows"], scores["maximum"]],
            "logitMax": logits["maximum"],
        }
    return results


def probe_data():
    trials, raw, ref, alt = catalog.catalogue()
    summary = catalog.summary(trials, raw, ref, alt)
    summary["observed"] = {
        s: catalog.census(s, catalog.ROOT / f"{s}.sites.xz") for s in SPLITS
    }
    check(summary == load(catalog.REPORT), "stale first-layer evidence")
    channels = load(catalog.ROOT / "channels.json")
    left, right, change = sparse_core.constants()
    keys = []
    for k, (c, x, patch) in enumerate(trials):
        event = summary["cases"][k]
        bits, _, _, m, s, *_ = channels[c]
        keys.append({
            "channel": c, "acc": x, "patch": patch, "scale": real(bits), "m": m, "s": s,
            "values": [event["mixed"], event["single"]],
            "compare": [left[c], right[c]], "delta": change[c],
            "counts": [summary["observed"][name]["by_key"][k] for name in SPLITS],
        })
    return {"keys": keys, "sha256": summary["input_i8_sha256"]}


def data(labels=None):
    classes = EVIDENCE / "classes.json"
    names = load(classes)
    check(len(names) == CLASSES + 1 and names[0] == "background", "bad labels")
    pinned = load(HERE.parent / "results.json")
    if labels:
        raw = labels.read_bytes()
        check(sha256(raw).hexdigest() == pinned["assets_sha256"]["imagenet_labels.txt"],
              "label file digest mismatch")
        check(names == [name.split(",")[0] for name in raw.decode().splitlines()],
              "label extracts differ")
    overlap = load(EVIDENCE / "overlap.json")
    check(overlap["encoded"] == overlap["cropped"], "input overlap changed")
    result = {"layout": pinned["body"]["layout"], "names": names, "masks": [], "splits": {},
              "overlap": overlap["cropped"], "probe": probe_data()}
    for name in SPLITS:
        reports = {p: load(directory(modes) / f"{name}.json") for p, modes in PROFILES.items()}
        same_baseline(reports["cpu"], reports["reference"])
        same_baseline(reports["stem"], reports["cpu"], "default", "default")
        result["splits"][name] = {
            p: run(name, modes, reports[p], result["masks"]) for p, modes in PROFILES.items()
        }
    return result


def replace(page, observations):
    check(page.count(OPEN) == 1 and CLOSE in page.split(OPEN)[1], "missing embedded data")
    before, after = page.split(OPEN)
    payload = json.dumps(observations, separators=(",", ":"), sort_keys=True)
    return before + OPEN + payload.replace("<", "\\u003c") + CLOSE + after.split(CLOSE, 1)[1]


def result_table(profile, chinese):
    modes = PROFILES[profile]
    title = {
        "reference": ("LiteRT reference vs IREE", "LiteRT 参考内核与 IREE"),
        "cpu": ("Optimized builtins vs other intact LiteRT runs", "LiteRT 优化内核与其他原版运行路径"),
        "stem": ("Default XNNPACK vs IREE at the first convolution", "默认 XNNPACK 与 IREE 首层替换"),
    }[profile][int(chinese)]
    columns = ("分组 | 路径 | 命中 1 / 5 | 换首选（无并列） | 失 / 得 1 | 失 / 得 5 | 变化 logits / 分数"
               if chinese else
               "Split | Run | Hits 1 / 5 | Switches (untied) | Lost / gained 1 | Lost / gained 5 | Δ logits / scores")
    table = [f"### {title}", "", f"| {columns} |", "|---|---|---:|---:|---:|---:|---:|"]
    for split in SPLITS:
        folder = directory(modes)
        doc = load(folder / f"{split}.json")
        for m in modes[:3]:
            stats = doc["scores"]["modes"][m]
            logits = doc["logits"]["modes"][m]
            t, f = stats["top1"], stats["top5"]
            link = (folder / f"{split}.json").relative_to(HERE).as_posix()
            name = f"[{split}]({link})" if m == modes[0] else ""
            errors = (
                f"{t['changed_set']} ({t['changed_untied']}) | {t['lost']} / {t['gained']} | "
                f"{f['lost']} / {f['gained']} | {logits['errors']['changed']:,} / {stats['errors']['changed']:,}")
            if m == modes[0]:
                errors = "— | — | — | —"
            table.append(f"| {name} | `{m}` | {t['correct']:,} / {f['correct']:,} | {errors} |")
    return "\n".join(table)


def table_section(text, chinese):
    left, right = "<!-- begin:paired -->", "<!-- end:paired -->"
    check(text.count(left) == text.count(right) == 1, "missing paired table markers")
    block = "\n\n".join(result_table(profile, chinese) for profile in PROFILES)
    return text.split(left)[0] + left + "\n\n" + block + "\n\n" + right + text.split(right)[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="refresh index.html and README tables")
    parser.add_argument("--labels", type=Path, help="also check the original Coral label file")
    args = parser.parse_args()
    page = PAGE.read_text(encoding="utf-8")
    fresh = replace(page, data(args.labels))
    if args.write:
        PAGE.write_text(fresh, encoding="utf-8")
    else:
        check(page == fresh, "embedded evidence is stale")
    for name in ("README.md", "README.zh-CN.md"):
        path = HERE / name
        previous = path.read_text(encoding="utf-8")
        updated = table_section(previous, "zh" in name)
        if args.write:
            path.write_text(updated, encoding="utf-8")
        else:
            check(updated == previous, f"{name}: stale paired results")
    print("Matched 9 runs, 36 comparisons, all one-byte switches and 12 reachable exceptions.")


if __name__ == "__main__":
    main()
