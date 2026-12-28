#!/usr/bin/env python3
"""Run the complete AI2 ARC test splits under a fixed one-token answer protocol."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
import time

for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[name] = "1"
os.environ["ONEDNN_MAX_CPU_ISA"] = "AVX2"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from tokenizers import Tokenizer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"avx2"))
from assets import ROOT, digest, fetch, write_json
from lower import validate
from workload import environments, session

SPLITS = json.loads((HERE/"corpus.json").read_text())
LETTERS = "ABCDE"
SIZE = {"ARC-Challenge": 1172, "ARC-Easy": 2376}


def download(cache, offline=False):
    pins = {k: dict(group="arc", **v) for k, v in SPLITS.items()}
    return fetch(cache, {"arc"}, offline=offline, pins=pins)


def tokens(tokenizer, text):
    return tokenizer.encode(text, add_special_tokens=False).ids


def labels(tokenizer):
    prefix = tokens(tokenizer, "Answer:")
    ids = [tokens(tokenizer, "Answer: "+letter) for letter in LETTERS]
    validate(all(v[:-1] == prefix for v in ids), "requires single-token answer continuations")
    result = [v[-1] for v in ids]
    validate(len(set(result)) == 5, "non-distinct label tokens")
    return result


def examples(cache, tokenizer, codes, limit):
    seen = set()
    for name in SPLITS:
        split = Path(name).parent.name
        rows = pq.read_table(cache/name).to_pylist()
        validate(len(rows) == SIZE[split], "unexpected split size")
        for i, row in enumerate(rows[:limit]):
            choices = row["choices"]
            n = len(choices["text"])
            validate(3 <= n <= 5 and len(choices["label"]) == len(set(choices["label"])) == n,
                     "invalid choices")
            validate(row["id"] not in seen, "duplicate question ID")
            seen.add(row["id"])
            gold = choices["label"].index(row["answerKey"])
            body = "\n".join(f"{LETTERS[j]}. {text}" for j, text in enumerate(choices["text"]))
            prompt = f"Question: {row['question']}\n{body}\nAnswer:"
            ids = tokens(tokenizer, prompt)
            for j in range(n):
                validate(ids+[codes[j]] == tokens(tokenizer, prompt+" "+LETTERS[j]),
                         f"non-compositional answer token at {split} {i}")
            yield split, i, n, gold, ids


def inputs(s):
    """Construct empty per-layer KV state from this exported CPU signature."""
    past = {}
    for arg in s.get_inputs():
        if not arg.name.startswith("past_key_values."):
            validate(arg.name in {"input_ids", "attention_mask", "position_ids"}, "unknown input")
            continue
        _, h, _, width = arg.shape
        validate(isinstance(h, int) and isinstance(width, int) and arg.type == "tensor(float)",
                 "requires float32 KV caches with known head counts and widths")
        past[arg.name] = np.empty((1, h, 0, width), np.float32)
    validate(len(past) > 0 and len(past)%2 == 0, "invalid cache count")
    return past


def model_files(path):
    """Include the external payload of a large model in every run commitment."""
    sys.path.insert(0, str(HERE.parent/"deploy"))
    from tensors import inspect
    from rewrite import hashes
    _, spans = inspect(path, candidate=True, extensions=True)
    return hashes(path, spans)


def run(args):
    out = args.output
    out.mkdir(exist_ok=True, parents=True)
    validate(not any(out.iterdir()), "expected a fresh output directory")
    download(args.cache, args.offline)
    source = model_files(args.model)
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    codes = labels(tokenizer)
    questions = list(examples(args.cache, tokenizer, codes, args.limit))
    disable = sorted(getattr(args, "disable", ()))
    snapshot = out/"compiled.onnx" if getattr(args, "snapshot", False) else None
    s = session(args.model, args.threads, args.plugin, args.optimized,
                disable=disable, snapshot=snapshot)
    past = inputs(s)
    stats = {}
    prompts = sha256()
    positions = sha256()
    start = time.monotonic()
    selected = []
    result = []
    full = None
    vocab = None
    for idx, (key, row, width, gold, ids) in enumerate(questions):
        prompts.update(np.array([len(ids), *ids], "<i4").tobytes())
        x = dict(past, input_ids=np.array([ids], np.int64),
                 attention_mask=np.ones((1, len(ids)), np.int64),
                 position_ids=np.arange(len(ids), dtype="i8")[None, :])
        logits = s.run(["logits"], x)[0][0, -1]
        validate(logits.dtype == np.dtype("<f4") and np.all(np.isfinite(logits)),
                 "non-finite logits or unexpected dtype")
        positions.update(memoryview(logits))
        if idx == 0:
            vocab = len(logits)
            if getattr(args, "capture", False):
                full = np.memmap(out/"full.f32", "<f4", "w+", shape=(len(questions), vocab))
        validate(logits.shape == (vocab,), "vocabulary changed")
        if full is not None:
            full[idx] = logits
        scores = logits[codes].copy()
        scores[width:] = np.finfo(np.float32).min
        winner = int(np.argmax(scores))
        validate(winner < width, "padding won")
        selected.append(scores)
        result.append(dict(sample_id=idx, split=key, row=row, choices=width, gold=gold,
                           prediction=winner, length=len(ids),
                           last_sha256=sha256(memoryview(logits)).hexdigest()))
        stats.setdefault(key, dict(correct=0, rows=0))
        stats[key]["rows"] += 1
        stats[key]["correct"] += int(gold == winner)
        if (idx+1)%100 == 0:
            print(key, idx+1, "/", len(questions), round(time.monotonic()-start, 1), "s", flush=True)

    if full is not None:
        full.flush()
        validate(digest(out/"full.f32") == positions.hexdigest(), "vocabulary capture mismatch")
    np.stack(selected).astype("<f4").tofile(out/"choices.f32")
    np.array([r["prediction"] for r in result], "<i4").tofile(out/"predicted.i32")
    binary = ROOT/".lake/build/bin/qgreedy"
    verdict = subprocess.check_output([binary, "--rows", out/"choices.f32",
                                       out/"predicted.i32", "5"], text=True)
    lean = json.loads(verdict)
    validate(lean["accepted"] and lean["rows"] == len(result), "incomplete Lean decision check")
    rows = pa.Table.from_pylist(result)
    pq.write_table(rows, out/"decisions.parquet", row_group_size=128, compression="zstd")
    validate(source == model_files(args.model), "model changed during inference")
    info = dict(protocol="plain-v1", model_proto_sha256=source[args.model.name]["sha256"],
                files=source, vocab=vocab,
                tokenizer_sha256=digest(args.tokenizer), answer_ids=codes,
                requests=len(questions), tokens=sum(r["length"] for r in result),
                prompts_sha256=prompts.hexdigest(), final_logits_sha256=positions.hexdigest(),
                scores_sha256=digest(out/"choices.f32"), system=environments(),
                predicted_sha256=digest(out/"predicted.i32"), threads=args.threads,
                plugin_sha256=digest(args.plugin) if args.plugin else None,
                optimized=args.optimized, stats=stats, lean=lean)
    if disable:
        info["disabled"] = disable
    if snapshot is not None:
        info["snapshot_sha256"] = digest(snapshot)
    write_json(out/"summary.json", info)
    print(stats, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--tokenizer", type=Path, required=True)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--plugin", type=Path)
    p.add_argument("--threads", default=4, type=int)
    p.add_argument("--limit", type=int, help="first N questions per split")
    p.add_argument("--offline", action="store_true")
    p.add_argument("--optimized", action="store_true")
    p.add_argument("--disable", action="append", default=[], help="disable a specific ORT optimizer")
    p.add_argument("--snapshot", action="store_true", help="retain compiled.onnx for local inspection")
    p.add_argument("--capture", action="store_true", help="keep every final vocabulary row")

    args = p.parse_args()
    if args.disable and (not args.optimized or len(set(args.disable)) != len(args.disable)):
        p.error("select --optimized and distinct pass names")
    if args.threads < 1 or (args.limit is not None and args.limit < 1):
        p.error("positive threads and limit required")
    run(args)


if __name__ == "__main__":
    main()
