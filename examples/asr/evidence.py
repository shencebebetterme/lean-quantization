"""Speech-free evidence format and independent reference computation. Only stdlib is needed."""
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations
import argparse
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
WORK = ROOT / ".work/asr"
EOS = 50256
VOCAB = 51864
BUDGET = 128
HASHES = {"raw", "masked", "tokens", "cross", "history", "hidden"}


def require(test, message):
    if not test:
        raise ValueError(message)


def dump(path, obj):
    path.write_text(json.dumps(obj, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf8")


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def distance(xs, ys):
    """Prefix recurrence in Python. The Lean implementation works on suffixes."""
    costs = list(range(len(ys)+1))
    for x in xs:
        current = [costs[0]+1]
        for j, y in enumerate(ys):
            current.append(min(costs[j+1]+1, current[-1]+1, costs[j]+int(x != y)))
        costs = current
    return costs[-1]


def first_change(before, after):
    for i, (x, y) in enumerate(zip(before, after)):
        if x != y:
            return i
    require(len(before) == len(after), "truncated common prefix")
    return None


def anonymize(row):
    """Separate alphabets for words and tokens, reset for each utterance. Zero marks EOS."""
    words, tokens, route, streams = {}, {}, {}, []

    def alias(xs, vocab, *, ids=False):
        coded = []
        for value in xs:
            if ids:
                require(type(value) is int and 0 <= value <= EOS, "suppressed token class")
            else:
                require(type(value) is str and value, "empty normalized word")
            coded.append(0 if ids and value == EOS else vocab.setdefault(value, len(vocab)+1))
        return coded

    ref = alias(row["reference"], words)
    results = row["observed"]
    base = results["recode"]
    for key in ["recode", *sorted(set(results) - {"recode"})]:
        r = results[key]
        item = dict(words=alias(r["words"], words), tokens=alias(r["tokens"], tokens, ids=True),
                    hashes=r["hashes"])
        require(distance(row["reference"], r["words"]) == distance(ref, item["words"]),
                "alias changed distance")
        if r != base:
            item["versus_recode"] = row["versus_recode"][key]
        if item not in streams:
            streams.append(item)
        route[key] = streams.index(item)
    return dict(uid=row["uid"], samples=row["samples"], features=row["features"],
                reference=ref, route=route, streams=streams)


def sha(value):
    return (type(value) is str and len(value) == 64 and
            all(c in "0123456789abcdef" for c in value))


def valid_aliases(values, minimum):
    return type(values) is list and all(type(t) is int and minimum <= t <= 65535 for t in values)


def check_record(row, keys):
    route, streams = row["route"], row["streams"]
    require(set(route) == keys and route["recode"] == 0 and
            all(type(i) is int for i in route.values()) and
            set(route.values()) == set(range(len(streams))), "unbound trajectory")
    require(0 < row["samples"] <= 480000 and sha(row["features"]) and
            valid_aliases(row["reference"], 1), "invalid feature or reference")
    for a, b in combinations(streams, 2):
        same = a["tokens"] == b["tokens"]
        ha, hb = a["hashes"], b["hashes"]
        require(same == (ha["tokens"] == hb["tokens"]) and
                (not same or a["words"] == b["words"]), "inconsistent token equality")
        require(same or (ha["masked"] != hb["masked"] and ha["raw"] != hb["raw"]),
                "same scores diverged")
    for i, t in enumerate(streams):
        h = t["hashes"]
        require(set(h) == HASHES and all(sha(v) for v in h.values()), "invalid trace hashes")
        ids = t["tokens"]
        require(valid_aliases(t["words"], 1) and valid_aliases(ids, 0) and
                1 <= len(ids) <= BUDGET and ids[0] != 0 and 0 not in ids[:-1] and
                (ids[-1] == 0 or len(ids) == BUDGET), "invalid stop or alias")
        if i == 0:
            require("versus_recode" not in t, "baseline cannot diverge from itself")
            continue
        b = streams[0]
        event = t["versus_recode"]
        k = first_change(ids, b["tokens"])
        end = len(ids) if k is None else k + 1
        require(event["step"] == k and event["common_steps"] == end and
                0 <= event["different_cells"] <= end*VOCAB, "inconsistent divergence")
        if k is not None:
            (a, a_alt), (b_alt, winner) = event["scores"]
            require(all(math.isfinite(v) for v in (a, a_alt, b_alt, winner)) and
                    a >= a_alt and winner >= b_alt and (a > a_alt or winner > b_alt) and
                    event["different_cells"] > 0, "wrong first-divergence winners")
        if h["raw"] == b["hashes"]["raw"]:
            require(not event["different_cells"], "identical digest but changed logits")


def summarize(rows):
    keys = set(rows[0]["route"])
    require("recode" in keys and len({r["uid"] for r in rows}) == len(rows),
            "missing baseline or duplicate utterance")
    for row in rows:
        check_record(row, keys)
    words = sum(len(r["reference"]) for r in rows)
    require(words > 0, "no reference words")
    result = {}
    for key in sorted(keys):
        changes, pairs, first = Counter(), defaultdict(int), []
        total = tokens = distance_to_base = cells = changed = 0
        for r in rows:
            base, t = r["streams"][0], r["streams"][r["route"][key]]
            errors = distance(r["reference"], t["words"])
            reference_errors = distance(r["reference"], base["words"])
            delta = errors - reference_errors
            total += errors
            distance_to_base += distance(base["words"], t["words"])
            tokens += len(t["tokens"])
            changes["token_sequences"] += t["tokens"] != base["tokens"]
            changes["token_lengths"] += len(t["tokens"]) != len(base["tokens"])
            changes["texts"] += t["words"] != base["words"]
            changes["word_lengths"] += len(t["words"]) != len(base["words"])
            changes["more_errors"] += delta > 0
            changes["fewer_errors"] += delta < 0
            changes["different_text_equal_cost"] += delta == 0 and t["words"] != base["words"]
            changes["exact_to_wrong"] += reference_errors == 0 and errors > 0
            changes["wrong_to_exact"] += reference_errors > 0 and errors == 0
            for field in HASHES:
                changes[field + "_digests"] += t["hashes"][field] != base["hashes"][field]
            pairs[r["uid"].split("-")[0]] += delta
            e = t.get("versus_recode")
            if e and e["step"] is not None:
                first.append(e["step"])
            cells += VOCAB * (e["common_steps"] if e else len(t["tokens"]))
            changed += e["different_cells"] if e else 0
        changes["first_token"] = first.count(0)
        changes["common_prefix_cells"] = cells
        changes["changed_common_prefix_cells"] = changed
        changes["word_edits"] = distance_to_base
        changes["net_errors"] = sum(pairs.values())
        changes["speakers_more_errors"] = sum(v > 0 for v in pairs.values())
        changes["speakers_fewer_errors"] = sum(v < 0 for v in pairs.values())
        result[key] = dict(decisions=tokens, checked_scores=tokens*VOCAB,
                           capped_without_eos=sum(
                               r["streams"][r["route"][key]]["tokens"][-1] != 0 for r in rows),
                           minimum_edits=total, wer_percent=round(100*total/words, 6),
                           versus_recode=dict(changes))
    identical = {f"{a}={b}": sum(r["route"][a] == r["route"][b] for r in rows)
                 for a in sorted(keys) for b in sorted(keys) if a < b}
    return dict(utterances=len(rows), speakers=len({r["uid"].split("-")[0] for r in rows}),
                samples=sum(r["samples"] for r in rows), reference_words=words,
                all_scores=sum(v["checked_scores"] for v in result.values()),
                all_decisions=sum(v["decisions"] for v in result.values()),
                identical_captures=identical, systems=result)


def save(directory, rows, metadata):
    directory.mkdir(parents=True, exist_ok=True)
    table = directory / "utterances.jsonl"
    records = [anonymize(r) for r in rows]
    summary = summarize(records)
    table.write_text("".join(json.dumps(r, separators=(",", ":"), sort_keys=True,
                                        allow_nan=False) + "\n" for r in records))
    dump(directory / "result.json", dict(utterances_sha256=digest(table), metadata=metadata,
                                         summary=summary))
    return summary


def load(directory):
    info = read(directory / "result.json")
    table = directory / "utterances.jsonl"
    require(digest(table) == info["utterances_sha256"], "table digest mismatch")
    rows = [json.loads(line) for line in table.read_text().splitlines()]
    require(summarize(rows) == info["summary"], "inconsistent ASR summary")
    return rows, info["summary"]


def audit_release(root):
    """Cross-check the three published experiments without any backend dependencies."""
    main = root / "evidence"
    records, counts = load(main)
    metadata = read(main / "result.json")["metadata"]
    interventions, cache_counts = load(root / "cross-evidence")
    cross = read(root / "cross-evidence/result.json")["metadata"]
    (cell,), cell_counts = load(root / "cell-evidence")
    extra = read(root / "cell-evidence/result.json")["metadata"]
    require(metadata["pins"] == {k: p["sha256"] for k, p in read(root / "assets.json").items()},
            "source pins changed")
    require(metadata["graphs_sha256"] == cross["graphs_sha256"] == extra["graphs_sha256"] and
            digest(main / "utterances.jsonl") == cross["baseline_sha256"], "stale controls")
    speakers = Counter(t["uid"].split("-")[0] for t in records)
    require(len(speakers) == 40 and set(speakers.values()) == {8} and
            set(counts["systems"]) == {"signed", "fp32", "raw", "split", "dnnl", "recode"},
            "incomplete release")
    calls = 32*(len(records) + counts["systems"]["dnnl"]["decisions"])
    require(calls == metadata["onednn"]["calls"] == sum(metadata["onednn"]["shape_counts"].values()),
            "oneDNN call counts disagree")
    profiles = {"encoder": (24, 7077888, 13824), "decoder": (40, 9437184, 19968),
                "decoder_with_past": (32, 8257536, 16896)}
    require(set(metadata["recode"]) == set(profiles), "missing graph")
    for k, proof in metadata["recode"].items():
        models = metadata["graphs"]["models"]
        require(tuple(proof[x] for x in ("layers", "weights", "zero_points")) == profiles[k] and
                proof["status"] == "proved" and proof["source_sha256"] == models[f"{k}.signed.onnx"]
                and proof["target_sha256"] == models[f"{k}.recode.onnx"], "unbound weight proof")

    def get(row, mode):
        return row["streams"][row["route"][mode]]

    selection = []
    for a, b in zip(records, interventions, strict=True):
        require(all(a[k] == b[k] for k in ("uid", "samples", "features", "reference")) and
                get(a, "recode") == get(b, "recode"), "paired experiment mismatch")
        require(get(a, "dnnl") == get(a, "raw") and
                get(a, "recode") == get(a, "signed") == get(a, "split"),
                "controlled trajectories differ")
        ref = b["reference"]
        if distance(ref, get(b, "values")["words"]) > distance(ref, get(b, "recode")["words"]):
            selection.append((a, b))
    a, b = selection[0]
    require(cell["uid"] == a["uid"] and cell["features"] == a["features"] and
            cell["reference"] == a["reference"] and get(a, "dnnl")["tokens"] == get(a, "recode")["tokens"]
            and get(a, "recode") == get(cell, "recode") and
            get(cell, "values")["hashes"] == get(b, "values")["hashes"], "cell controls differ")
    locator = read(root / "cell-evidence/location.json")
    require(locator["uid"] == cell["uid"] and
            all(locator[k] == extra["cell"][k] for k in ("key", "position", "rank")),
            "exploratory location mismatch")
    start, terminal, *probes = locator["probes"]
    lo, baseline = start
    hi, end = terminal
    require(lo == 0 and baseline == distance(cell["reference"], get(cell, "recode")["words"]) and
            hi == sum(extra["cell"]["changed_values"].values()) and end > baseline and
            end == distance(cell["reference"], get(cell, "values")["words"]),
            "invalid bisection endpoints")
    for n, cost in probes:
        require(hi > lo+1 and n == (lo+hi)//2, "invalid bisection cut")
        if cost > baseline:
            hi = n
        else:
            lo = n
    require(lo == locator["rank"] and hi == lo+1, "invalid bisection endpoint")
    print("Three matched ASR experiments,", len(records), "paired utterances,", cell["uid"], "cell control")

    return {"main": (records, counts), "cache": (interventions, cache_counts),
            "cell": ([cell], cell_counts)}


def score_with_jiwer(rows, summary):
    """Optional independent ASR metric, evaluated per utterance on local word labels."""
    import jiwer

    def words(xs):
        return " ".join(map(str, xs))

    refs = [words(r["reference"]) for r in rows]
    for key, target in summary["systems"].items():
        hyps = [words(r["streams"][r["route"][key]]["words"]) for r in rows]
        metric = jiwer.process_words(refs, hyps)
        require(metric.insertions + metric.deletions + metric.substitutions == target["minimum_edits"]
                and round(100*metric.wer, 6) == target["wer_percent"], f"{key} JiWER mismatch")


def show(rows, summary, uid):
    t = next((r for r in rows if r["uid"] == uid), None)
    if t is None:
        raise ValueError("unknown utterance ID")
    print(uid, len(t["reference"]), "reference words. Steps are zero based.")
    print("path     decisions  edits  first different step vs recode")
    for name in sorted(summary["systems"]):
        x = t["streams"][t["route"][name]]
        first = first_change(x["tokens"], t["streams"][0]["tokens"])
        step = "-" if first is None else str(first)
        print(f"{name:8} {len(x['tokens']):9} {distance(t['reference'], x['words']):6}  {step}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--uid", help="show a main-table utterance without revealing transcript strings")
    p.add_argument("--jiwer", action="store_true", help="also require JiWER to agree on all three tables")
    args = p.parse_args()
    results = audit_release(HERE)
    if args.uid:
        show(*results["main"], args.uid)
    if args.jiwer:
        for key, (rows, counts) in results.items():
            score_with_jiwer(rows, counts)
            print(key, len(rows), "utterances,", len(counts["systems"]), "paths matched JiWER")
