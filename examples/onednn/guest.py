"""Check the folded standard ONNX graph on ORT under an emulated Haswell-v2 CPU."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from tokenizers import Tokenizer

from check import require

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "mlas"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "qwen"))
from verify import HERE, check_cpu, launch
from decode import CAPITAL, VOCAB, WIKI, encode, read_wiki
from assets import ROOT, digest, fetch, write_json

CONTROLS = json.loads((HERE / "qwen.json").read_text())
LEVELS = {"disabled": "perm", "all": "optimized-perm"}


def verify(folder, control, *, controls=CONTROLS):
    ref = controls["outputs"][control]
    tokens = json.loads((folder / "tokens.json").read_text())
    require(tokens == ref["tokens"], "different generated tokens")
    logits, kv, last = sha256(), sha256(), bytearray()
    for i in range(len(tokens)):
        size = len(controls["prompt"]) if i == 0 else 1
        x = np.fromfile(folder / f"{i}.logits", "<f4").reshape(size, VOCAB)
        logits.update(x)
        last.extend(x[-1].tobytes())
        kv.update((folder / f"{i}.kv").read_bytes())
    require(logits.hexdigest() == ref["logits_sha256"] and kv.hexdigest() == ref["kv_sha256"],
            "different logits or KV")
    for ext in ("logits", "kv"):
        require(digest(folder / f"wiki.{ext}") == ref["wiki"][ext + "_sha256"],
                f"different WikiText {ext}")
    binary = ROOT / ".lake/build/bin/qgreedy"
    path = folder / "last.f32"
    path.write_bytes(last)
    greedy = json.loads(subprocess.check_output([binary, path, *map(str, tokens)], text=True))
    require(greedy["accepted"] and greedy["tokens"] == tokens, "unverified generation")
    x = np.fromfile(folder / "wiki.logits", "<f4").reshape(128, VOCAB)
    predictions = folder / "wiki.i32"
    x.argmax(axis=1).astype("<i4").tofile(predictions)
    wiki = json.loads(subprocess.check_output(
        [binary, "--rows", folder / "wiki.logits", predictions], text=True))
    require(wiki["accepted"] and wiki["rows"] == 128, "unverified WikiText predictions")
    return dict(control=control, tokens=tokens, logits_sha256=logits.hexdigest(), kv_sha256=kv.hexdigest(),
                greedy=greedy, wiki=dict(**ref["wiki"], greedy=wiki, predictions_sha256=digest(predictions)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--graph", type=Path, required=True, help="standard folded.onnx")
    parser.add_argument("--output", type=Path, required=True, help="fresh output directory")
    parser.add_argument("--qemu", type=Path, required=True, help="path to qemu-x86_64")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--jobs", type=int, choices=(1, 2), default=1)
    args = parser.parse_args()
    pinned = json.loads((Path(__file__).parent / "evidence/portable.json").read_text())
    graph_sha = digest(args.graph)
    require(graph_sha == pinned["graph"]["model_sha256"]["folded"], "wrong exported graph")
    fetch(args.cache, {}, extra=[WIKI, "qwen05/tokenizer.json"], offline=args.offline)
    ids = read_wiki(args.cache)[:129]
    question = encode(Tokenizer.from_file(str(args.cache / "qwen05/tokenizer.json")), CAPITAL)
    require(sha256(np.asarray(ids, "<i8")).hexdigest() == CONTROLS["wiki_ids_sha256"]
            and question == CONTROLS["prompt"], "unexpected input tokens")
    work = args.output
    work.mkdir(parents=True, exist_ok=False)
    write_json(work / "inputs.json", dict(prompt=question, wiki=ids))
    prefix = [args.qemu, "-cpu", "Haswell-v2"]
    check_cpu(work, prefix, True)
    flags = subprocess.check_output([*prefix, work / "cpu"], text=True).strip()
    subprocess.run(["lake", "--wfail", "build", "qgreedy"], cwd=ROOT, check=True)

    def execute(level):
        command = [HERE / "qworker.py", args.graph, work / "inputs.json", work / level]
        if level == "all":
            command.append("--enable-all")
        launch(prefix, command)
        return verify(work / level, LEVELS[level])

    with ThreadPoolExecutor(args.jobs) as pool:
        results = dict(zip(LEVELS, pool.map(execute, LEVELS), strict=True))
    result = dict(model_sha256=graph_sha, guest=flags, qemu_sha256=digest(args.qemu),
                  qemu=subprocess.check_output([args.qemu, "--version"], text=True).splitlines()[0],
                  levels=results)
    write_json(work / "guest.json", result)


if __name__ == "__main__":
    main()
