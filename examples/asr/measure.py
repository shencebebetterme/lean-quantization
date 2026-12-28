"""Record six trajectories per utterance. Keep audio, transcripts and token IDs local."""
from common import (PINS, ROOT, corpus, decoder, digest, fingerprint, masks, plan,
                    validate, write_json)
from collections import Counter
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import subprocess
import sys

import numpy as np

from evidence import first_change
import recognize as r


def divergence(a, b):
    """Compare only scores computed with the same prefix, including the first divergent decision."""
    k = first_change(a.tokens, b.tokens)
    end = len(a.tokens) if k is None else k + 1
    same = a.logits[:end].view("<u4") == b.logits[:end].view("<u4")
    record = dict(common_steps=end, different_cells=int(same.size - same.sum()), step=k)
    if k is not None:
        pair = [a.tokens[k], b.tokens[k]]
        record["scores"] = [[float(t.logits[k, i]) for i in pair] for t in (a, b)]
    return record


def capture(t, hidden):
    return dict(tokens=t.tokens, words=t.words, hashes=dict(t.hashes, hidden=fingerprint(hidden)))


def main(cache, out, per_speaker):
    from export import checked
    info = checked(cache, out)
    names = [*r.DEFAULT, "dnnl"] if info["build"]["with_onednn"] else list(r.DEFAULT)
    tok, normalize = decoder(cache)
    mask = masks(cache)
    ids = plan(cache, per_speaker)
    engines = {k: r.sessions(cache, out, k) for k in names}
    with (out / "runs.jsonl").open("w", encoding="utf-8") as f:
        for i, (uid, text, size, x) in enumerate(corpus(cache, ids), 1):
            traces, observations = {}, {}
            for key, (enc, prompt, step) in engines.items():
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
                print(f"ASR {i}/{len(ids)}", file=sys.stderr, flush=True)


def check_trace(lines, n, steps):
    observed = Counter()
    isa = build = False
    for line in lines:
        line = line.strip()
        isa |= line == "onednn_verbose,v1,info,cpu,isa:Intel AVX2"
        build |= line.startswith("onednn_verbose,v1,info,oneDNN v3.15.0 ")
        if not line.startswith("onednn_verbose,v1,primitive,exec,"):
            continue
        fields = line.split(",")
        validate(len(fields) == 13 and fields[4:8] == ["cpu", "matmul", "gemm:jit", "undef"]
                 and fields[8] == ("src:u8::blocked:ab::f0 wei:s8::blocked:ab::f0 "
                                   "dst:s32::blocked:ab::f0")
                 and fields[9] == "attr-scratchpad:user attr-zero-points:src0:0:s32",
                 "unexpected oneDNN primitive")
        observed[fields[11]] += 1
    expected = Counter()
    for m, runs in ((1500, n), (2, n), (1, steps - n)):
        for shape, count in (("384:384x384", 24), ("384:384x1536", 4), ("1536:1536x384", 4)):
            expected[f"{m}x{shape}"] += runs * count
    validate(isa and build and observed == expected, "incomplete oneDNN AVX2 execution log")
    return dict(isa="AVX2", version="3.15.0", implementation="gemm:jit", calls=sum(observed.values()),
                shape_counts=dict(observed))


def measure(cache, out, per_speaker):
    subprocess.run(["lake", "--wfail", "build", "qgreedy"], check=True, cwd=ROOT)
    env = dict(os.environ, ONEDNN_VERBOSE="1", ONEDNN_MAX_CPU_ISA="AVX2")
    metadata = out / "measurement.json"
    metadata.unlink(missing_ok=True)
    log = out / "onednn.log"
    with log.open("wb") as f:
        subprocess.run([sys.executable, Path(__file__), cache, out, str(per_speaker)],
                       stdout=f, check=True, env=env)
    rows = [json.loads(line) for line in (out / "runs.jsonl").read_text().splitlines()]
    validate([row["uid"] for row in rows] == plan(cache, per_speaker), "missing utterance")
    cpu = Path("/proc/cpuinfo").read_text().split("\n\n")[0]
    model = next(line.split(":", 1)[1].strip() for line in cpu.splitlines()
                 if line.startswith("model name"))
    packages = ("numpy", "onnx", "onnxruntime", "protobuf", "pyarrow", "regex", "soundfile",
                "tokenizers", "transformers")
    metadata_record = dict(per_speaker=per_speaker, n=len(rows), cpu=model,
                           python=platform.python_version(), vnni="avx512_vnni" in cpu.split(),
                           versions={k: version(k) for k in packages},
                           graphs_sha256=digest(out / "graphs.json"),
                           pins={k: s["sha256"] for k, s in PINS.items()},
                           runs_sha256=digest(out / "runs.jsonl"))
    if "dnnl" in rows[0]["observed"]:
        steps = sum(len(row["observed"]["dnnl"]["tokens"]) for row in rows)
        with log.open() as f:
            metadata_record["onednn"] = check_trace(f, len(rows), steps)
    write_json(metadata, metadata_record)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]))
