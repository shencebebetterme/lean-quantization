"""One transfer test after freezing the selected projection set and all 160 IDs."""
from plan import require
from common import PARTS, corpus, decoder, digest, fingerprint, masks
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import platform
import sys

from evidence import save
from graphs import Model, check_log
from locked import DECISION, LOCK, frozen
from measure import capture, divergence
from policy import PLAN, calls
import recognize as r


def check_graphs(model, bundle):
    ids = bundle["ids"]
    for part in PARTS:
        for key in ("stock", "raw", "dnnl"):
            blob = model.render(part, ids, "ort" if key == "stock" else key)
            require(sha256(blob).hexdigest() == bundle["parts"][part][key],
                    f"{part} {key} graph differs from locked patch")


def run(cache, graphs, work):
    bundle = frozen()
    model = Model(graphs)
    check_graphs(model, bundle)
    ids = bundle["ids"]
    sessions = dict(recode=r.sessions(cache, graphs, "recode"),
                    dnnl=model.engines(()), repair=model.engines(ids),
                    raw_repair=model.engines(ids, "raw"))
    tok, normalize = decoder(cache)
    mask = masks(cache)
    cohort = PLAN["held_out"]
    with (work / "runs.jsonl").open("w", encoding="utf-8") as f:
        for i, (uid, text, size, x) in enumerate(corpus(cache, cohort), 1):
            traces, observations = {}, {}
            for key, (enc, prompt, step) in sessions.items():
                hidden = r.features_to_hidden(enc, x)
                traces[key] = r.decode(hidden, prompt, step, mask, tok, normalize)
                observations[key] = capture(traces[key], hidden)
            row = dict(uid=uid, samples=size, reference=normalize(text).split(),
                       features=fingerprint(x), observed=observations,
                       versus_recode={k: divergence(t, traces["recode"])
                                      for k, t in traces.items() if k != "recode"})
            f.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
            f.flush()
            if i == 1 or i % 10 == 0:
                print(f"locked transfer {i}/{len(cohort)}", file=sys.stderr, flush=True)


def report(graphs, work):
    bundle = frozen()
    rows = [json.loads(line) for line in (work / "runs.jsonl").read_text().splitlines()]
    require([r["uid"] for r in rows] == PLAN["held_out"], "wrong transfer cohort")
    def expected(ids, key):
        return calls(ids, len(rows), sum(len(r["observed"][key]["tokens"]) for r in rows))

    count = expected((), "dnnl")
    count.update(expected(bundle["ids"], "repair"))
    dispatch = check_log(work / "onednn.log", count)
    packages = ("numpy", "onnx", "onnxruntime", "protobuf", "pyarrow", "regex", "soundfile",
                "tokenizers", "transformers")
    cpu = Path("/proc/cpuinfo").read_text().split("\n\n")[0]
    model = next(line.split(":", 1)[1].strip() for line in cpu.splitlines()
                 if line.startswith("model name"))
    info = dict(decision=DECISION, lock=LOCK, cpu=model, python=platform.python_version(),
                vnni="avx512_vnni" in cpu.split(), versions={k: version(k) for k in packages},
                plugin_sha256=digest(graphs / "kernel.so"), runs_sha256=digest(work / "runs.jsonl"),
                onednn=dispatch)
    stats = save(work / "evidence", rows, info)
    print("held-out test", stats["utterances"], "utterances,", stats["reference_words"], "words")
    print("oneDNN calls", dispatch["calls"], "checked token decisions", stats["all_decisions"])
    for key, s in stats["systems"].items():
        print(key, s["minimum_edits"], "edits,", s["versus_recode"]["texts"], "texts changed")
    print("identical captures", stats["identical_captures"])


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
