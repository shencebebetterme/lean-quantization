"""Model-free search replay and Lean minimum-recovery certificate."""
from plan import ASR, HERE, digest, dump, load, read, require
from policy import CATALOGUE, PLAN, calls, find_first, payload, valid
from collections import Counter
from hashlib import sha256
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile

from evidence import BUDGET, EOS, ROOT, WORK, sha, valid_aliases

MODULE = "WhisperOpt"
THEOREM = "WhisperRepair.Case.checked"


def signature(hashes):
    return sha256(json.dumps(hashes, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def publish(search, dest):
    inputs = read(search / "inputs.json")
    require([r["uid"] for r in inputs] == PLAN["anchors"], "wrong anchors")
    local = [({}, {}) for _ in inputs]

    def mask(i, trace):
        words, ids = local[i]
        return dict(words=[words.setdefault(w, len(words)+1) for w in trace["words"]],
                    tokens=[0 if t == EOS else ids.setdefault(t, len(ids)+1) for t in trace["tokens"]],
                    capture=signature(trace["hashes"]))

    anchors = [dict(uid=r["uid"], features=r["features"], **mask(i, r["recode"]))
               for i, r in enumerate(inputs)]
    trials = []
    for line in (search / "trials.jsonl").read_text().splitlines():
        t = json.loads(line)
        trials.append(dict(ids=t["ids"], restored=t["restored"],
                           traces=[mask(i, r) for i, r in enumerate(t["outputs"])]))
    record = dict(plan_sha256=digest(HERE / "plan.json"), inputs=anchors, trials=trials,
                  summary=read(search / "report.json"))
    validate(record)
    dest.mkdir(exist_ok=True, parents=True)
    dump(dest / "search.json", record)
    return record


def validate(record):
    require(digest(HERE / "plan.json") == record["plan_sha256"] and
            digest(ASR / "evidence/utterances.jsonl") == PLAN["source_sha256"], "changed plan or inputs")
    anchors, trials, summary = record["inputs"], record["trials"], record["summary"]
    require([r["uid"] for r in anchors] == PLAN["anchors"], "anchor IDs changed")
    published = {row["uid"]: row for row in load(ASR / "evidence")[0]}
    for i, a in enumerate(anchors):
        prior = published[a["uid"]]
        exact = prior["streams"][0]
        direct = prior["streams"][prior["route"]["dnnl"]]
        first = trials[0]["traces"][i]
        require(a["features"] == prior["features"] and
                a["words"] == prior["reference"] == exact["words"] and
                a["tokens"] == exact["tokens"] and a["capture"] == signature(exact["hashes"]) and
                first["words"] == direct["words"] and first["tokens"] == direct["tokens"] and
                first["capture"] == signature(direct["hashes"]),
                "anchor control drift")
    expected = Counter()
    index, decisions = 0, 0
    observed = [{tuple(a["tokens"]): a["words"]} for a in anchors]
    aliases = [{key: dict.fromkeys(a[key]) for key in ("words", "tokens")} for a in anchors]
    for names in aliases:
        names["tokens"].pop(0, None)

    def evaluate(ids):
        nonlocal index, decisions
        require(index < len(trials), "missing trial")
        t = trials[index]
        index += 1
        require(valid(t["ids"]) and t["ids"] == list(ids), "wrong search order")
        good, steps = [], 0
        for j, (a, r) in enumerate(zip(anchors, t["traces"], strict=True)):
            tokens = r["tokens"]
            require(valid_aliases(r["words"], 1) and valid_aliases(tokens, 0) and sha(r["capture"])
                    and 1 <= len(tokens) <= BUDGET and tokens[0] != 0 and 0 not in tokens[:-1]
                    and (tokens[-1] == 0 or len(tokens) == BUDGET), "invalid capture")
            for key in ("tokens", "words"):
                names = aliases[j][key]
                for v in r[key]:
                    if v and v not in names:
                        require(v == len(names) + 1, "noncanonical alias")
                        names[v] = None
            steps += len(tokens)
            if r["words"] == a["words"]:
                good.append(j)
            prior = observed[j].setdefault(tuple(tokens), r["words"])
            require(prior == r["words"], "duplicate token stream with different text")
        require(t["restored"] == good, "wrong recovery mask")
        decisions += steps
        expected.update(calls(ids, len(anchors), steps))
        return good

    selected, target = find_first(evaluate)
    require(valid(summary["ids"]) and valid(summary["target"]) and
            len(trials) == index == summary["trials"] and selected == summary["ids"] and
            target == summary["target"] and payload(selected) == summary["payload"] and
            decisions == summary["decisions"], "wrong chosen repair")
    require(summary["onednn"] == dict(isa="AVX2", version="3.15.0", implementation="gemm:jit",
                                      calls=sum(expected.values()), shapes=dict(expected)),
            "wrong dispatch inventory")


def check_graphs(summary, graphs):
    """Check the public manifest. Rehashing models and replaying weight proofs needs local assets."""
    ids = summary["ids"]
    require(graphs["ids"] == ids and graphs["payload"] == payload(ids), "wrong deployment")
    expected = read(ASR / "evidence/result.json")["metadata"]["graphs"]["models"]
    require(set(graphs["parts"]) == {"encoder", "decoder", "decoder_with_past"}, "incomplete export")
    for part, g in graphs["parts"].items():
        require(g["signed"] == expected[f"{part}.signed.onnx"], "wrong source graph")
        sites = [s for i in ids for s in CATALOGUE[i]["sites"] if s["part"] == part]
        if not sites:
            require("proof" not in g and g["stock"] == g["signed"] and
                    all(g[k] == expected[f"{part}.{k}.onnx"] for k in ("raw", "dnnl")),
                    "unselected file changed")
        else:
            p = g["proof"]
            require(p["root"] == "LinearRecode.checked" and sha(p["proof_sha256"]) and
                    p["sites"] == sorted(s["index"] for s in sites) and
                    p["weights"] == sum(s["n"]*s["k"] for s in sites) and
                    p["zeros"] == sum(s["n"] for s in sites) and
                    all(sha(g[k]) and g[k] != g["signed"] for k in ("stock", "raw", "dnnl")),
                    "selected payload manifest mismatch")


def nums(xs):
    return "[" + ",".join(str(int(n)) for n in xs) + "]"


def source(record):
    lines = [(HERE / "Optimal.lean").read_text(), "namespace WhisperRepair.Case",
             "set_option maxRecDepth 16384", "set_option maxHeartbeats 20000000"]
    summary = record["summary"]
    ids, targets = summary["ids"], summary["target"]
    shapes = []
    for i, entry in enumerate(CATALOGUE):
        copies = entry["sites"]
        k, n = int(copies[0]["k"]), int(copies[0]["n"])
        require(i == entry["id"] and len(copies)*(k*n+n) == entry["bytes"] and
                all((site["k"], site["n"]) == (k, n) for site in copies), "wrong coefficient count")
        shapes.append(f"⟨{k},{n},{len(copies)}⟩")
    lines.append("def projections : List Projection := [" + ",".join(shapes) + "]")
    literals = {}

    def batch(traces, key):
        terms = []
        for i in targets:
            tokens = tuple(traces[i][key])
            if tokens not in literals:
                name = f"x{len(literals)}"
                lines.append(f"def {name} : List Nat := {nums(tokens)}")
                literals[tokens] = name
            terms.append(literals[tokens])
        return "[" + ",".join(terms) + "]"

    chosen = next(t for t in record["trials"] if t["ids"] == ids)
    token_exact = all(chosen["traces"][i]["tokens"] == record["inputs"][i]["tokens"] for i in targets)
    goals = []
    for key in (["words", "tokens"] if token_exact else ["words"]):
        gold = batch(record["inputs"], key)
        rows = []
        for trial in record["trials"]:
            rows.append("⟨" + nums(trial["ids"]) + "," + batch(trial["traces"], key) + "⟩")
        lines.append(f"def {key} : Sheet := ⟨projections, {gold},\n[" + ",\n".join(rows) +
                     "], " + nums(ids) + "⟩")
        goals.append(f"Optimal {key}")
    sizes = f"words.chosen.length = {len(ids)} ∧ words.charge words.chosen = {payload(ids)}"
    lines += ["theorem checked : " + " ∧ ".join([*goals, sizes]) + " :=",
              "  ⟨" + "sound (by decide +kernel), "*len(goals) + "by decide +kernel⟩",
              "#print axioms checked", "end WhisperRepair.Case", ""]
    return "\n".join(lines), token_exact


def prove(directory, dest, nanoda):
    table = directory / "search.json"
    record = read(table)
    validate(record)
    check_graphs(record["summary"], read(directory / "graphs.json"))
    text, token_exact = source(record)
    require(directory.resolve() != dest.resolve(), "choose a separate verification directory")
    dest.mkdir(exist_ok=True, parents=True)
    (dest / "verified.json").unlink(missing_ok=True)
    path = dest / f"{MODULE}.lean"
    path.write_text(text, encoding="utf8")
    result = dict(root=THEOREM, token_optimum=token_exact, proof_sha256=digest(path),
                  search_sha256=digest(table), graphs_sha256=digest(directory / "graphs.json"))
    with tempfile.TemporaryDirectory() as tmp:
        cmd = ["lake", "env", "lean", "-DwarningAsError=true", "-R", dest,
               "-o", Path(tmp) / f"{MODULE}.olean", path]
        p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=900)
        (dest / "lean.log").write_text(p.stdout + p.stderr)
        require(p.returncode == 0 and not p.stderr and
                f"'{THEOREM}' depends on axioms: [propext, Classical.choice, Quot.sound]" in p.stdout,
                "Lean rejected the search: " + (p.stderr + p.stdout)[:1000])
        if nanoda:
            sys.path.insert(1, str(ROOT / "scripts"))
            from linear_replay import replay_module
            result["independent"] = replay_module(MODULE, THEOREM, Path(tmp))
    prior = directory / "verified.json"
    if prior.exists():
        locked = read(prior)
        require(all(locked[k] == v for k, v in result.items()), "proof differs from release")
    dump(dest / "verified.json", result)
    h = record["summary"]
    print(THEOREM, h["ids"], h["payload"], "coefficient bytes", h["trials"], "evaluations")
    for i in h["target"]:
        print("recovered", PLAN["anchors"][i])
    print("token optimum also proved", token_exact)
    if nanoda:
        print("Nanoda", result["independent"]["declarations"], "declarations")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--decision", type=Path, default=HERE / "decision")
    p.add_argument("--out", type=Path, default=WORK / "repair-replay")
    p.add_argument("--nanoda", action="store_true")
    a = p.parse_args()
    prove(a.decision.resolve(), a.out.resolve(), a.nanoda)
