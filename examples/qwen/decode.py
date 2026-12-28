"""Qwen2.5 full decoder. Greedy generation keeps the exported per-layer KV cache."""
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"avx2"))
from assets import ROOT, write_json
from lower import validate
from workload import session

MODEL = "qwen05/onnx/model_int8.onnx"
TEST = "bank/data/test-00000-of-00001.parquet"
WIKI = "wiki/wikitext-2-raw-v1/test-00000-of-00001.parquet"
CAPITAL = "What is the capital of France?"
EOS = {151645, 151643}
LAYERS = 24
WIDTH = 64
HEADS = 2
VOCAB = 151936
BUDGET = 16


def encode(tokenizer, message):
    text = ("<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
            f"<|im_start|>user\n{message}<|im_end|>\n<|im_start|>assistant\n")
    return tokenizer.encode(text, add_special_tokens=False).ids


def questions(cache, tokenizer):
    """One fixed sanity prompt plus 127 real customer requests. Select without model outcomes."""
    yield 0, -1, encode(tokenizer, CAPITAL)
    table = pq.read_table(cache/TEST)
    labels = table["label"].to_numpy()
    # Round-robin by intent, preserving source order within each class.
    selected = [int(np.flatnonzero(labels == c)[r]) for r in range(2) for c in range(77)][:127]
    for i, row in enumerate(selected, start=1):
        source = table["text"][row].as_py()
        yield i, row, encode(tokenizer, "Summarize this customer request in a few words.\n"+source)


def feed(ids, past=None):
    length = 0 if past is None else past[0].shape[2]
    if past is None:
        past = [np.empty((1, HEADS, 0, WIDTH), np.float32)]*(2*LAYERS)
    x = {"input_ids": np.array([ids], np.int64),
         "attention_mask": np.ones((1, length+len(ids)), np.int64),
         "position_ids": np.arange(length, length+len(ids), dtype=np.int64)[None, :]}
    for j, state in enumerate(past):
        x[f"past_key_values.{j//2}." + ("value" if j%2 else "key")] = state
    return x


def runtime(cache, out, key, threads):
    graph = cache/MODEL if key == "stock" else out/f"{key}.onnx"
    library = None if key in ("stock", "perm", "recode") else out/"kernel.so"
    return session(graph, threads, library)


def generate(s, ids, detail=False, capture=None):
    generated, trace = [], []
    past = None
    current, length = ids, 0
    logits_hash, kv_hash = sha256(), sha256()
    for pos in range(BUDGET):
        logits, *present = s.run(None, feed(current, past))
        length += len(current)
        validate(len(present) == 2*LAYERS, "bad number of KV outputs")
        validate(logits.shape == (1, len(current), VOCAB), "bad logit shape")
        validate(logits.dtype == np.float32 and np.all(np.isfinite(logits)), "invalid logits")
        scores = logits[0, -1]
        if capture is not None:
            capture.extend(scores.astype("<f4", copy=False).tobytes())
        token = int(scores.argmax())
        logits_hash.update(logits.tobytes())
        for j, v in enumerate(present):
            validate(v.dtype == np.float32 and v.shape == (1, HEADS, length, WIDTH)
                     and np.all(np.isfinite(v)), "KV layout or nonfinite value")
            if past is not None:
                validate(np.array_equal(v[:, :, :-1, :].view("u4"), past[j].view("u4")),
                         f"cache prefix changed at {j}")
            kv_hash.update(v.tobytes())
        generated.append(token)
        if detail:
            top = np.argsort(-scores, kind="stable")[:5]
            trace.append(dict(pos=pos, length=length, token=token,
                              top=top.tolist(), logits=scores[top].tolist(),
                              logits_sha256=sha256(logits.tobytes()).hexdigest()))
        if token in EOS:
            break
        current, past = [token], present
    return dict(tokens=generated, eos=generated[-1] in EOS, trace=trace,
                logits_sha256=logits_hash.hexdigest(), kv_sha256=kv_hash.hexdigest())


def greedy(path, payload, tokens):
    path.write_bytes(payload)
    run = subprocess.run([ROOT/".lake/build/bin/qgreedy", path, *map(str, tokens)],
                         stdout=subprocess.PIPE, check=True, text=True)
    report = json.loads(run.stdout)
    validate(report["accepted"] and report["tokens"] == tokens and report["vocab"] == VOCAB,
             "different Lean greedy trace")
    return dict(**report, sha256=sha256(payload).hexdigest())


def run_generation(cache, out, key, threads=4, limit=128, *, check_all=False, graph=None):
    tokenizer = Tokenizer.from_file(str(cache/"qwen05/tokenizer.json"))
    s = session(graph, threads) if graph is not None else runtime(cache, out, key, threads)
    names = ["logits"] + [f"present.{i}.{suffix}" for i in range(LAYERS)
                          for suffix in ("key", "value")]
    validate(names == [o.name for o in s.get_outputs()], "unexpected KV order")
    start = time.monotonic()
    rows = []
    decisions = []
    for sample_id, row, prompt in list(questions(cache, tokenizer))[:limit]:
        payload = bytearray() if check_all or sample_id == 0 else None
        record = generate(s, prompt, detail=(sample_id == 0), capture=payload)
        if payload is not None:
            name = f"{key}.logits.f32" if sample_id == 0 else f"{key}.tmp.f32"
            verdict = greedy(out/name, payload, record["tokens"])
            decisions.append(dict(sample_id=sample_id, **verdict))
            if sample_id:
                (out/name).unlink()
        rows.append(dict(sample_id=sample_id, banking77_row=row, prompt_length=len(prompt),
                         prompt_sha256=sha256(np.array(prompt, dtype="<i4").tobytes()).hexdigest(),
                         **record))
        if sample_id == 0:
            print(key, len(prompt), rows[0]["tokens"], tokenizer.decode(rows[0]["tokens"]), flush=True)
        elif (sample_id+1) % 16 == 0:
            print(key, sample_id+1, "prompts", round(time.monotonic()-start, 1), "s", flush=True)
    write_json(out/f"{key}.greedy.json", decisions)
    write_json(out/f"{key}.generations.json", {"rows": rows, "threads": threads, "budget": BUDGET})
    # Exercise joins across request reordering and Parquet row group boundaries.
    if key in ("recode", "raw", "safe"):
        path = {"recode": "reference", "raw": "raw", "safe": "repaired"}[key]
        physical = rows if key == "recode" else rows[::-1]
        tbl = pa.table({"sample_id": pa.array([r["sample_id"] for r in physical], pa.int64()),
                        "tokens": pa.array([r["tokens"] for r in physical], pa.list_(pa.int32()))})
        pq.write_table(tbl, out/f"{path}.parquet", row_group_size=17, compression="zstd")
    return rows


def read_wiki(cache):
    # Fix both the public split and the exact text serialization.
    text = "\n\n".join(pq.read_table(cache/WIKI, columns=["text"])["text"].to_pylist())
    tokenizer = Tokenizer.from_file(str(cache/"qwen05/tokenizer.json"))
    return tokenizer.encode(text, add_special_tokens=False).ids


def run_wiki(cache, out, key, threads=4, *, limit=None):
    """Teacher-forced predictions, fresh cache every 128 inputs. Cover the final short block."""
    tokens = read_wiki(cache)
    size = len(tokens)-1 if limit is None else min(128*limit, len(tokens)-1)
    s = runtime(cache, out, key, threads)
    winners, losses, chunks = [], [], []
    start = time.monotonic()
    checksum = sha256()
    for i in range(0, size, 128):
        ids = tokens[i:min(i+128, size)]
        targets = tokens[i+1:i+1+len(ids)]
        matrix = s.run(["logits"], feed(ids))[0][0]
        validate(matrix.shape == (len(ids), VOCAB) and matrix.dtype == np.float32, "logits layout")
        payload = memoryview(np.ascontiguousarray(matrix)).cast("B")
        checksum.update(payload)
        top = matrix.argmax(1)
        # Convert to f64 before max subtraction to avoid accidental f32 rounding.
        gold = matrix[np.arange(len(ids)), targets].astype(np.float64)
        maximum = matrix.max(1).astype(np.float64)
        shifted = matrix-maximum[:, None]
        np.exp(shifted, out=shifted)
        nll = np.log(shifted.sum(1)) + maximum - gold
        validate(np.all(np.isfinite(nll)), "non-finite negative log likelihood")
        winners.append(top)
        losses.append(nll)
        chunks.append(dict(start=i, count=len(ids), logits_sha256=sha256(payload).hexdigest(),
                           correct=int(np.count_nonzero(top == targets)), total_nll=float(nll.sum())))
        if len(chunks) % 100 == 0:
            print(key, i+len(ids), "/", size, round(time.monotonic()-start, 1), "s", flush=True)
        del payload, matrix, shifted

    pred = np.concatenate(winners).astype("<i4")
    losses = np.concatenate(losses).astype("<f8")
    record = dict(inputs=len(tokens), predictions=size, context=128, blocks=len(chunks),
                  corpus_ids_sha256=sha256(np.asarray(tokens, dtype="<i4").tobytes()).hexdigest(),
                  logits_sha256=checksum.hexdigest(), correct=sum(b["correct"] for b in chunks),
                  winners_sha256=sha256(pred.tobytes()).hexdigest(), mean_nll=float(losses.mean()),
                  perplexity=float(np.exp(losses.mean())))
    pred.tofile(out/f"{key}.wiki.i32")
    losses.tofile(out/f"{key}.nll.f64")
    write_json(out/f"{key}.wiki.json", dict(**record, chunks=chunks))
    print(key, record, flush=True)
    return record

def replay_wiki(cache, out, key, threads=4, *, tmp=None, binary=None):
    """Stream the logits through compiled Lean and bind each block to a prior evaluation."""
    from tempfile import TemporaryDirectory
    binary = binary or ROOT/".lake/build/bin/qgreedy"
    record = json.loads((out/f"{key}.wiki.json").read_text())
    tokens = read_wiki(cache)
    validate(record["corpus_ids_sha256"] == sha256(np.array(tokens, "<i4").tobytes()).hexdigest(),
             "the encoded test split changed")
    winners = np.fromfile(out/f"{key}.wiki.i32", dtype="<i4")
    validate(len(winners) == record["predictions"]
             and record["winners_sha256"] == sha256(winners.tobytes()).hexdigest(),
             "the expected IDs changed")
    s = runtime(cache, out, key, threads)
    checksum = sha256()
    count = 0
    started = time.monotonic()
    with TemporaryDirectory(dir=tmp) as directory:
        rows = Path(directory)/"block.f32"
        ids = Path(directory)/"argmax.i32"
        for j, chunk in enumerate(record["chunks"]):
            start, n = chunk["start"], chunk["count"]
            validate(0 < n <= 128 and start == count and start+n <= len(winners), "bad chunk")
            matrix = s.run(["logits"], feed(tokens[start:start+n]))[0]
            validate(matrix.shape == (1, n, VOCAB) and matrix.dtype == np.dtype("<f4"),
                     "bad actual logits layout")
            payload = memoryview(np.ascontiguousarray(matrix)).cast("B")
            validate(sha256(payload).hexdigest() == chunk["logits_sha256"],
                     f"changed logits at offset {start}")
            rows.write_bytes(payload)
            checksum.update(payload)
            winners[start:start+n].tofile(ids)
            run = subprocess.run([binary, "--rows", rows, ids], stdout=subprocess.PIPE,
                                 check=True, text=True)
            verdict = json.loads(run.stdout)

            validate(verdict["accepted"] and verdict["vocab"] == VOCAB
                     and verdict["rows"] == n and verdict["blocks"] == 1, "wrong block verdict")
            count += n
            if (j+1) % 100 == 0:
                print(key, "checked", count, "/", len(winners),
                      round(time.monotonic()-started, 1), "s", flush=True)
            del payload, matrix
    validate(count == len(winners) and checksum.hexdigest() == record["logits_sha256"],
             "incomplete replay")
    certificate = dict(accepted=True, rows=count, vocab=VOCAB, cells=count*VOCAB,
                       blocks=len(record["chunks"]), logits_sha256=checksum.hexdigest(),
                       winners_sha256=record["winners_sha256"],
                       corpus_ids_sha256=record["corpus_ids_sha256"])
    write_json(out/f"{key}.wiki-checked.json", certificate)
    print(key, certificate, flush=True)
    return certificate
