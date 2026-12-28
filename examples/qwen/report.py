#!/usr/bin/env python3
"""Reconcile per-prompt, per-window and intervention evidence without exporting request text."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

import decode
from assets import PINS, digest, write_json
from lower import validate


def load(out, key):
    return json.loads((out/f"{key}.json").read_text(encoding="utf-8"))


def first(a, b):
    """One-based first difference, including a strict prefix."""
    for pos, (x, y) in enumerate(zip(a, b), start=1):
        if x != y:
            return pos
    return min(len(a), len(b))+1 if len(a) != len(b) else None


def commitment(rows, name):
    return sha256(b"".join(bytes.fromhex(r[name]) for r in rows)).hexdigest()


def generation(out, key, base):
    result = load(out, f"{key}.generations")
    rows = result["rows"]
    validate(len(rows) == len(base) and result["budget"] == decode.BUDGET, f"wrong cohort {key}")
    diffs = []
    for i, (x, y) in enumerate(zip(base, rows, strict=True)):
        validate(i == x["sample_id"] == y["sample_id"]
                 and all(x[f] == y[f] for f in ("banking77_row", "prompt_length", "prompt_sha256")),
                 "misaligned prompt")
        ids = y["tokens"]
        validate(1 <= len(ids) <= decode.BUDGET and all(0 <= t < decode.VOCAB for t in ids)
                 and (ids[-1] in decode.EOS) == y["eos"]
                 and (y["eos"] or len(ids) == decode.BUDGET)
                 and not set(ids[:-1]) & decode.EOS, "invalid generation")
        diffs.append(first(x["tokens"], ids))
    checks = load(out, f"{key}.greedy")

    validate(0 < len(checks) <= len(rows), "inconsistent Lean coverage")
    for i, v in enumerate(checks):
        validate(v["sample_id"] == i and v["accepted"] and v["tokens"] == rows[i]["tokens"]
                 and v["budget"] == decode.BUDGET
                 and v["vocab"] == decode.VOCAB and v["rows"] == len(v["tokens"]),
                 f"decision mismatch {key} row {i}")
    validate(checks[0]["sha256"] == digest(out/f"{key}.logits.f32"), "changed logit capture")
    a = np.fromfile(out/f"{key}.logits.f32", dtype="<f4").reshape(-1, decode.VOCAB)
    validate(a.argmax(axis=1).tolist() == rows[0]["tokens"], "greedy replay mismatch")
    validate([v["token"] for v in rows[0]["trace"]] == rows[0]["tokens"], "step trace mismatch")
    for i, (scores, event) in enumerate(zip(a, rows[0]["trace"], strict=True)):
        top = np.argsort(-scores, kind="stable")[:5]
        validate(event["pos"] == i and event["length"] == rows[0]["prompt_length"]+i
                 and event["top"] == top.tolist() and event["logits"] == scores[top].tolist()
                 and (i == 0 or event["logits_sha256"] == sha256(scores.tobytes()).hexdigest()),
                 "inconsistent logit trace")
    detail = rows[0].copy()
    if key not in {"recode", "raw"}:
        del detail["trace"]
    if len(a) >= 6:
        detail["decision_6"] = dict(token_12095=float(a[5, 12095]), token_279=float(a[5, 279]))
    return dict(requests=len(rows), changed=sum(bool(x) for x in diffs),
                first_difference_1_based=dict(sorted(Counter(x for x in diffs if x).items())),
                tokens=sum(len(x["tokens"]) for x in rows), eos=sum(x["eos"] for x in rows),
                france=detail, threads=result["threads"],
                logits_commitment=commitment(rows, "logits_sha256"),
                kv_commitment=commitment(rows, "kv_sha256"),
                generations_sha256=digest(out/f"{key}.generations.json"),
                greedy=dict(requests=len(checks), decisions=sum(c["rows"] for c in checks),
                            sha256=digest(out/f"{key}.greedy.json")))

def wiki(out, key, gold, base, losses):
    stats = load(out, f"{key}.wiki")
    chunks = stats.pop("chunks")
    ids = np.fromfile(out/f"{key}.wiki.i32", "<i4")
    nll = np.fromfile(out/f"{key}.nll.f64", "<f8")
    validate(len(ids) == len(gold) == len(nll) == stats["predictions"]
             and digest(out/f"{key}.wiki.i32") == stats["winners_sha256"]
             and int((gold == ids).sum()) == stats["correct"]
             and stats["context"] == 128 and float(np.exp(nll.mean())) == stats["perplexity"]
             and float(nll.mean()) == stats["mean_nll"]
             and np.isfinite(nll).all() and np.all(nll >= 0), f"wrong wiki output {key}")
    delta = nll-losses
    means = []
    for j, block in enumerate(chunks):
        start, n = 128*j, min(128, len(ids)-128*j)
        validate(block["start"] == start and block["count"] == n and n > 0 and
                 block["total_nll"] == float(nll[start:start+n].sum()) and
                 block["correct"] == int((ids[start:start+n] == gold[start:start+n]).sum()),
                 "inconsistent window")
        means.append(float(delta[start:start+n].mean()))
    validate(len(chunks) == stats["blocks"] == (len(gold)+127)//128, "missing windows")
    stats.update(changed=int(np.count_nonzero(ids != base)), nll_sha256=digest(out/f"{key}.nll.f64"),
                 lost=int(np.sum((base == gold) & (ids != gold))),
                 gained=int(np.sum((base != gold) & (ids == gold))),
                 nll_higher=int(np.sum(delta > 0)), worse_blocks=sum(x > 0 for x in means),
                 block_mean_delta_min_median_max=[min(means), float(np.median(means)), max(means)],
                 chunks_sha256=digest(out/f"{key}.wiki.json"))

    if (out/f"{key}.wiki-checked.json").exists():
        proof = load(out, f"{key}.wiki-checked")
        validate(proof["accepted"] and proof["rows"] == len(ids)
                 and proof["cells"] == len(ids)*decode.VOCAB
                 and all(proof[k] == stats[k] for k in ("winners_sha256", "logits_sha256",
                                                         "corpus_ids_sha256", "blocks")),
                 "wiki replay covers different results")
        stats["greedy"] = proof
    return stats


def diagnosis(out):
    events = load(out, "independent-events")
    trials = load(out, "isolation")
    sites = load(out, "sites")
    validate(events == [{k: v for k, v in r.items() if k != "result"} for r in trials],
             "missing single-event trials")
    affected = [v for v in trials if v["result"]["divergence"]]
    for e in events:
        pos = sites[e["site"]]
        value = sum(a*b for a, b in zip(e["activation"], e["weights"], strict=True))
        validate(all(e[k] == pos[k] for k in ("k", "n", "index", "weights")) and
                 e["raw"] == value and
                 e["after"]-e["before"] == e["delta"] == min(max(value, -32768), 32767)-value
                 and e["delta"] != 0, "inconsistent trial")
    data = dict(unsafe_sites=len(sites), eligible=len(events), changed=len(affected),
                interventions=affected, steps_0_based=dict(Counter(v["step"] for v in events)),
                trials_sha256=digest(out/"isolation.json"),
                snapshots=load(out, "witness"), sites_sha256=digest(out/"sites.json"),
                node630=sum(e["index"] == 630 for e in events),
                node2963_col490=sum(e["index"] == 2963 and e["n"] == 490 for e in events))

    if (out/"zero.json").exists():
        proof = load(out, "zero")
        validate(proof["inputs"] == data["snapshots"] and
                 proof["direct"] == [e["after"] for e in affected] and
                 proof["reference"] == [e["before"] for e in affected],
                 "different column proof")
        data["proof"] = proof
    return data


def parity(stats, fields):
    """Do not assume which ISA the unmodified CPU provider chooses."""
    for key, anchor in [("safe", "recode"), ("perm", "recode"), ("sparse", "recode"),
                        ("dnnl", "raw"), ("dnnl-safe", "recode")]:
        if key in stats:
            validate(all(stats[key][f] == stats[anchor][f] for f in fields),
                     f"deployment {key} differs from {anchor}")


def report(cache, out, full=False):
    graphs = load(out, "models")
    layout = load(out, "layout")
    validate(layout["rewritten_sha256"] == graphs["variants"]["perm"]["sha256"]
             and graphs["model_sha256"] == PINS[decode.MODEL]["sha256"], "model digest mismatch")
    result = dict(layout=layout, graphs=graphs, build=load(out, "build"),
                  system=load(out, "generate-system"), reference="recode",
                  source={k: v for k, v in PINS.items()
                          if k in {decode.TEST, decode.WIKI} or v["group"] == "qwen05"})
    base = load(out, "recode.generations")["rows"]
    tokenizer = decode.Tokenizer.from_file(str(cache/"qwen05/tokenizer.json"))
    prompts = list(decode.questions(cache, tokenizer))[:len(base)]
    validate(0 < len(prompts) == len(base), "bad cohort size")
    for row, (idx, src, tokens) in zip(base, prompts, strict=True):
        validate((row["sample_id"], row["banking77_row"]) == (idx, src)
                 and row["prompt_sha256"] == sha256(np.array(tokens, "<i4").tobytes()).hexdigest(),
                 "bad prompt commitment")

    result["prompt_ids"] = prompts[0][2]
    result["prompt_commitment"] = commitment(base, "prompt_sha256")
    runs = ["stock", *graphs["variants"], "fix167", "only167", "fix490", "only490"]
    for name in ("fix167", "only167", "fix490", "only490"):
        if (out/f"{name}.generations.json").exists():
            result.setdefault("ablations_sha256", {})[name] = digest(out/f"{name}.onnx")
    result["generate"] = {name: generation(out, name, base) for name in runs
                          if (out/f"{name}.generations.json").exists()}
    parity(result["generate"], ["changed", "kv_commitment", "logits_commitment"])
    if (out/"isolation.json").exists():
        result["diagnosis"] = diagnosis(out)

    if (out/"recode.wiki.json").exists():
        ids = decode.read_wiki(cache)
        corpus_id = sha256(np.array(ids, "<i4").tobytes()).hexdigest()
        top = np.fromfile(out/"recode.wiki.i32", "<i4")
        losses = np.fromfile(out/"recode.nll.f64", "<f8")
        gold = np.array(ids[1:1+len(top)])
        reports = {name: wiki(out, name, gold, top, losses) for name in runs
                   if (out/f"{name}.wiki.json").exists()}
        validate(all(v["corpus_ids_sha256"] == corpus_id for v in reports.values()), "split changed")
        parity(reports, ["winners_sha256", "logits_sha256", "nll_sha256"])
        result["wiki"] = reports
    if full:
        expected = {"stock", "perm", "recode", "raw", "safe", "dnnl", "dnnl-safe"}
        validate(len(base) == 128 and set(result["generate"]) == expected |
                 {"sparse", "fix167", "only167", "fix490", "only490"}
                 and "proof" in result.get("diagnosis", {})
                 and set(result.get("wiki", {})) == expected
                 and len(ids) == 299078 and len(top) == len(ids)-1, "incomplete full experiment")

        for key in ("raw", "recode", "safe"):
            validate(result["generate"][key]["greedy"]["requests"] == len(base)
                     and result["wiki"][key].get("greedy", {}).get("rows") == 299077,
                     f"incomplete Lean coverage {key}")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--full", action="store_true")
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    write_json(args.destination, report(args.cache, args.output, args.full))
