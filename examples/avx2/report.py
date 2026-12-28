#!/usr/bin/env python3
"""Publish compact counts and commitments. No customer text, model bytes or activation tensors."""
import argparse
from collections import Counter
import json
from pathlib import Path

from assets import write_json, digest
from lower import validate


def load(out, key):
    return json.loads((out/f"{key}.json").read_text(encoding="utf-8"))


def summary(out):
    data = load(out, "evaluation")
    models = load(out, "models")
    train = load(out, "training")
    results = data.pop("results")
    for cohort in list(results.values()) + [train]:
        cohort.pop("inference_seconds")
        cohort.pop("batch_sha256")
    ids = [event["sample_id"] for event in results["raw"]["changes"]]
    data.update(training=train, build=load(out, "build"), capture=load(out, "capture"),
                decisions=results["raw"]["changes"], results=results, graph=models)
    for arm in results.values():
        changes = arm.pop("changes")
        validate(len(changes) == arm["flips"] == arm["lost"]+arm["gained"]+arm["changed_wrong"],
                 "inconsistent transition counts")
    for key in ("recode", "raw"):
        validate(results[key]["prediction_sha256"] == digest(out/f"{key}.pred.bin"),
                 f"prediction digest for {key}")
    if (out/"scores.json").exists():
        proof = load(out, "scores")
        validate(proof["summary"]["changes"] == ids, "the score proof covers different IDs")
        data["scores"] = proof
    data["interventions"] = []
    for file in sorted(out.glob("intervention-*.json")):
        info = load(out, file.stem)
        events = info.pop("events")
        info.pop("classes")
        info.pop("baseline_scores")
        changed = [e for e in events if e["prediction"] != info["baseline_id"]]
        info["first_changed"] = changed[0] if changed else None
        info["by_node"] = dict(Counter(e["node"] for e in changed))
        info["sha256"] = digest(file)
        data["interventions"].append(info)
    return data


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("destination", type=Path)
    args = p.parse_args()
    write_json(args.destination, summary(args.output))
