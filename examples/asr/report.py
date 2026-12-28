"""Bind measured utterances to the pinned sample plan, models and live backend logs."""
from common import PARTS, PINS, digest, plan, read_json, validate
import json

from evidence import distance, load, save
from export import checked
from measure import check_trace


def run_records(cache, out, intervention=False):
    basename = "cross" if intervention else "runs"
    meta = read_json(out / ("cross.json" if intervention else "measurement.json"))
    table = out / f"{basename}.jsonl"
    validate(meta["runs_sha256"] == digest(table) and
             meta["graphs_sha256"] == digest(out / "graphs.json"), "stale measurement")
    rows = [json.loads(line) for line in table.read_text().splitlines()]
    validate(len(rows) == meta["n"] and
             [r["uid"] for r in rows] == plan(cache, meta["per_speaker"]), "sample plan changed")
    return rows, meta


def weight_summary(out, graphs):
    measures = read_json(out / "weights.json")
    summary = {}
    for k in PARTS:
        m, g = measures[k], graphs["controls"][k]
        validate(m["status"] == "proved" and m["weights"] == 2*g["pairs"] and
                 m["zero_points"] == g["columns"] and m["layers"] == g["checked"] and
                 m["source_sha256"] == graphs["models"][f"{k}.signed.onnx"] and
                 m["target_sha256"] == graphs["models"][f"{k}.recode.onnx"],
                 f"{k} disagrees with weight proof")
        summary[k] = dict(m, potentially_unsafe_pairs=g["unsafe"])
    return summary


def report(cache, out):
    graphs = checked(cache, out)
    rows, meta = run_records(cache, out)
    validate(meta["pins"] == {k: s["sha256"] for k, s in PINS.items()}, "input pins changed")
    meta["graphs"] = {k: graphs[k] for k in ("build", "models")}
    meta["recode"] = weight_summary(out, graphs)
    if graphs["build"]["with_onednn"]:
        steps = sum(len(r["observed"]["dnnl"]["tokens"]) for r in rows)
        with (out / "onednn.log").open() as log:
            validate(check_trace(log, len(rows), steps) == meta["onednn"], "oneDNN log changed")
    result = save(out / "evidence", rows, meta)
    print(result["utterances"], "utterances,", result["all_decisions"], "greedy decisions")
    for name, counts in result["systems"].items():
        print(name, counts["minimum_edits"], "edits,", counts["wer_percent"], "% WER,",
              counts["versus_recode"]["texts"], "texts differ from recode")
    if not (out / "cross.json").is_file():
        return
    trials, cross = run_records(cache, out, True)
    for r, t in zip(rows, trials, strict=True):
        validate(all(r[k] == t[k] for k in ["uid", "samples", "reference", "features"]) and
                 r["observed"]["recode"] == t["observed"]["recode"],
                 "interventions do not share exactly the measured baseline")
        validate(all(v["step"] != 0 for v in t["versus_recode"].values()),
                 "intervention changed the prefill decision")
    for key, count in cross["changed_by_projection"].items():
        validate(count == sum(r["changed"][key] for r in trials), "wrong projection difference count")
    cross["baseline_sha256"] = digest(out / "evidence/utterances.jsonl")
    stats = save(out / "cross-evidence", trials, cross)
    print("cache-only tests", stats["all_decisions"], "greedy decisions")
    if (out / "cell.json").is_file():
        cell = read_json(out / "cell.json")
        row = next((t for t in trials if t["uid"] == cell["uid"]), None)
        if row is not None:
            validate(all(row["observed"][k] == cell["observed"][k] for k in ("recode", "values"))
                     and row["features"] == cell["features"] and row["reference"] == cell["reference"],
                     "cell probe and intervention do not share controls")
            if cross["per_speaker"] == 8:
                first = next(t for t in trials if
                             distance(t["reference"], t["observed"]["values"]["words"]) >
                             distance(t["reference"], t["observed"]["recode"]["words"]))
                validate(first["uid"] == row["uid"], "exploratory selection changed")


def compare(out, reference):
    for name in ("evidence", "cross-evidence", "cell-evidence"):
        current, _ = load(out / name)
        published, _ = load(reference / name)
        validate(current == published, f"{name} differs from the published trajectories")
        a = read_json(out / name / "result.json")["metadata"]
        b = read_json(reference / name / "result.json")["metadata"]
        fields = {"evidence": ["pins", "onednn"], "cross-evidence": ["changed_by_projection"],
                  "cell-evidence": ["cell"]}[name]
        validate(all(a.get(k) == b.get(k) for k in fields), f"{name} measurement differs")
        if name == "evidence":
            validate(a["graphs"]["models"] == b["graphs"]["models"], "model bytes differ")
        print(name, len(current), "matching rows")
