"""Exhaust singletons, then try pairs in payload order until a new recovery is observed."""
from plan import ASR, dump, load, read, require
from common import corpus, decoder, fingerprint, masks
from collections import Counter
import json
from pathlib import Path
import sys

from graphs import Model, check_log
from policy import PLAN, calls, find_first, payload
from measure import capture
import recognize as r


def run(cache, graphs, work):
    model = Model(graphs)
    samples = {row[0]: row[1:] for row in corpus(cache, PLAN["anchors"])}
    published = {row["uid"]: row for row in load(ASR / "evidence")[0]}
    tok, normalize = decoder(cache)
    mask = masks(cache)
    exact = r.sessions(cache, graphs, "recode")
    prepared, backing = [], []
    for uid in PLAN["anchors"]:
        text, size, features = samples[uid]
        source = published[uid]
        require(fingerprint(features) == source["features"], "feature drift")
        hidden = r.features_to_hidden(exact[0], features)
        t = r.decode(hidden, exact[1], exact[2], mask, tok, normalize)
        rec = capture(t, hidden)
        target = normalize(text).split()
        require(t.words == target and rec["hashes"] == source["streams"][0]["hashes"],
                "reference or unsigned baseline drift")
        prepared.append((features, target, source))
        backing.append(dict(uid=uid, samples=size, features=fingerprint(features),
                            reference=target, recode=rec))
    del exact
    dump(work / "inputs.json", backing)
    count = 0
    with (work / "trials.jsonl").open("w") as f:
        def evaluate(ids):
            nonlocal count
            enc, prompt, step = model.engines(ids)
            outputs, hit = [], []
            for i, (features, target, source) in enumerate(prepared):
                hidden = r.features_to_hidden(enc, features)
                t = r.decode(hidden, prompt, step, mask, tok, normalize)
                rec = capture(t, hidden)
                if not ids:
                    dnnl = source["streams"][source["route"]["dnnl"]]
                    require(rec["hashes"] == dnnl["hashes"], "signed baseline drift")
                if t.words == target:
                    hit.append(i)
                outputs.append(rec)
            f.write(json.dumps(dict(ids=ids, outputs=outputs, restored=hit),
                               sort_keys=True, allow_nan=False)+"\n")
            f.flush()
            count += 1
            print(count, ids, "restored", hit, file=sys.stderr, flush=True)
            return hit
        ids, target = find_first(evaluate)
    dump(work / "selection.json", dict(ids=ids, target=target, trials=count, payload=payload(ids)))


def inventory(work):
    rows = [json.loads(line) for line in (work / "trials.jsonl").read_text().splitlines()]
    counts = Counter()
    decisions = 0
    for t in rows:
        steps = sum(len(output["tokens"]) for output in t["outputs"])
        decisions += steps
        counts.update(calls(t["ids"], len(t["outputs"]), steps))
    info = check_log(work / "onednn.log", counts)
    selected = read(work / "selection.json")
    require(selected["trials"] == len(rows), "incomplete search")
    return dict(selected, onednn=info, decisions=decisions)


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
