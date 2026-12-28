"""Verify Qwen2.5 greedy generation and KV reuse on the stock ORT CPU provider."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import filecmp
from hashlib import sha256 as digest
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
from tokenizers import Tokenizer

from audit import check, check_trace
from qfusion import compare
from qproj import diagnose, local_graphs
from qworker import EOS, HEADS, LAYERS, VOCAB, WIDTH
from verify import HERE, check_cpu, launch, options, sha256

sys.path.insert(0, str(HERE.parent / "qwen"))
from decode import CAPITAL, MODEL, WIKI, encode, read_wiki
from assets import write_json

ROOT = HERE.parents[1]
PINS = json.loads((HERE / "qwen.json").read_text(encoding="utf-8"))
STANDARD = ("stock", "perm", "recode")
CUSTOM = ("raw", "safe", "sparse")


@dataclass(frozen=True)
class Job:
    name: str
    model: str
    reference: str
    native: bool = False
    prefill: str | None = None
    optimized: bool = False


def jobs(args):
    models = STANDARD + (CUSTOM if args.custom else ())
    for key in models:
        yield Job(key, key, "stock" if key in ("stock", "raw") else "perm")
    if not args.guest_only:
        for key in models:
            reference = "native-raw" if key == "raw" else "native-stock"
            yield Job(f"native-{key}", key, reference, native=True)


def inputs(args):
    for name, expected in PINS["assets"].items():
        if name != WIKI or args.wiki:
            check(sha256(args.cache / name) == expected, f"unexpected {name}")
    tokenizer = Tokenizer.from_file(str(args.cache / "qwen05/tokenizer.json"))
    data = dict(prompt=encode(tokenizer, CAPITAL))
    check(data["prompt"] == PINS["prompt"], "prompt differs from the 26-token fixture")
    if args.wiki:
        data["wiki"] = read_wiki(args.cache)[:129]
        check(id_hash(data["wiki"]) == PINS["wiki_ids_sha256"], "unexpected WikiText IDs")
    return tokenizer, data


def id_hash(ids):
    return digest(np.asarray(ids, dtype="<i8")).hexdigest()


def tensors(path, count, length):
    logits = np.fromfile(path.with_suffix(".logits"), dtype="<f4").reshape(count, VOCAB)
    kv = np.fromfile(path.with_suffix(".kv"), dtype="<f4").reshape(2 * LAYERS, 1, HEADS, length, WIDTH)
    check(np.isfinite(logits).all() and np.isfinite(kv).all(), f"nonfinite values in {path}")
    return logits, kv


def wiki(path, ids, expected, predictions):
    logits, kv = tensors(path, 128, 128)
    check(digest(logits).hexdigest() == expected["logits_sha256"] and
          digest(kv).hexdigest() == expected["kv_sha256"], "WikiText output mismatch")
    top = logits.argmax(1)
    top.astype("<i4").tofile(predictions)
    verified = json.loads(subprocess.check_output(
        [ROOT / ".lake/build/bin/qgreedy", "--rows", path.with_suffix(".logits"), predictions], text=True))
    check(verified == dict(accepted=True, rows=128, blocks=1, vocab=VOCAB), "Lean rejected WikiText rows")
    targets = ids[1:]
    maximum = logits.max(1).astype(np.float64)
    shifted = logits - maximum[:, None]
    np.exp(shifted, out=shifted)
    loss = np.log(shifted.sum(1)) + maximum - logits[np.arange(128), targets]
    return dict(**expected, top=top.tolist(), greedy=verified, predictions_sha256=sha256(predictions),
                correct=int(np.count_nonzero(top == targets)),
                mean_nll=float(loss.mean()), perplexity=float(np.exp(loss.mean())))


def summarize(job, work, out, data, tokenizer):
    path = work / job.name
    tokens = json.loads((path / "tokens.json").read_text(encoding="utf-8"))
    expected = PINS["outputs"][job.reference]
    check(tokens == expected["tokens"], f"unexpected token sequence in {job.name}")
    trace = []
    all_logits, all_kv = digest(), digest()
    previous, length = None, 0
    rows = out / f"{job.name}.logits.f32"
    with rows.open("wb") as stream:
        for i, token in enumerate(tokens):
            current = data["prompt"] if i == 0 else [tokens[i - 1]]
            length += len(current)
            part = work / job.prefill if job.prefill and i == 0 else path
            logits, kv = tensors(part / str(i), len(current), length)
            if previous is not None:
                check(np.array_equal(kv[:, :, :, :-1].view("<u4"), previous.view("<u4")),
                      f"cache prefix changed at {job.name} step {i}")
            previous = kv
            scores = logits[-1]
            top = np.argsort(-scores, kind="stable")[:5]
            check(token == top[0], f"wrong winner at {job.name} step {i}")
            scores.tofile(stream)
            all_logits.update(logits)
            all_kv.update(kv)
            trace.append(dict(pos=i, length=length, input_ids=current, token=token,
                              token_sha256=id_hash([token]), top=top.tolist(), logits=scores[top].tolist(),
                              logits_sha256=digest(logits).hexdigest(), kv_sha256=digest(kv).hexdigest()))
    check(all_logits.hexdigest() == expected["logits_sha256"], f"{job.name} logits mismatch")
    check(all_kv.hexdigest() == expected["kv_sha256"], f"{job.name} KV mismatch")
    verified = json.loads(subprocess.check_output(
        [ROOT / ".lake/build/bin/qgreedy", rows, *map(str, tokens)], text=True))
    check(verified["accepted"] and verified["tokens"] == tokens, f"Lean rejected {job.name}")
    result = dict(tokens=tokens, tokens_sha256=id_hash(tokens), trace=trace, eos=tokens[-1] in EOS,
                  logits_sha256=all_logits.hexdigest(), kv_sha256=all_kv.hexdigest(),
                  text=tokenizer.decode(tokens), greedy=verified, rows_sha256=sha256(rows))
    if "wiki" in expected and "wiki" in data:
        result["wiki"] = wiki(path / "wiki", data["wiki"], expected["wiki"], out / f"{job.name}.wiki.i32")
    if job.name != job.reference:
        for value in path.iterdir():
            check(filecmp.cmp(value, work / job.reference / value.name, shallow=False),
                  f"byte mismatch for {job.name} and {job.reference} at {value.name}")
        result["byte_equal_to"] = job.reference
    print(job.name, result["text"], result["logits_sha256"], flush=True)
    return result


def verify(args, work):
    guest = [args.qemu, "-cpu", "Haswell-v2"]
    check_cpu(work, guest, args.guest_only)
    tokenizer, data = inputs(args)
    write_json(work / "inputs.json", data)
    write_json(work / "prompt.json", dict(prompt=data["prompt"]))
    batch = list(jobs(args))
    graphs = {}
    for key in sorted({job.model for job in batch}):
        model = args.cache / MODEL if key == "stock" else args.output / f"{key}.onnx"
        check(sha256(model) == PINS["graphs"][key], f"wrong {key} graph")
        graphs[key] = model
    library = args.output / "kernel.so"
    report = dict(inputs=data, kernel_sha256=sha256(library) if args.custom else None)
    targets = ["qgreedy"] + (["qorder"] if args.adjacent or args.audit else [])
    subprocess.run(["lake", "--wfail", "build", *targets], cwd=ROOT, check=True)
    if args.adjacent:
        local, report["adjacent_order"] = local_graphs(graphs["stock"], graphs["perm"], work)
        for key, model in local.items():
            check(sha256(model) == PINS["graphs"][key], f"wrong {key} graph")
            graphs[key] = model
            batch.append(Job(key, key, key))
    report["graphs"] = {key: PINS["graphs"][key] for key in graphs}
    if args.optimized:
        additions = [Job("optimized-" + job.name, job.model, "optimized-" + job.reference,
                         native=job.native, optimized=True) for job in batch if job.model not in CUSTOM]
        batch.extend(additions)

    def execute(job):
        archive = "inputs.json" if "wiki" in PINS["outputs"][job.reference] else "prompt.json"
        cmd = [HERE / "qworker.py", graphs[job.model], work / archive, work / job.name]
        if job.model in CUSTOM:
            cmd.extend(["--library", library])
        if job.prefill:
            cmd.extend(["--prefill", work / job.prefill])
        if job.optimized:
            cmd.append("--enable-all")
        traced = args.exec_trace and not job.native and not job.prefill and job.model in STANDARD
        trace = work / f"{job.name}.blocks" if traced else None
        prefix = [] if job.native else guest
        launch(prefix, cmd, trace=trace, dynamic=bool(trace))
        if trace:
            check_trace(trace, {"U8U8" if job.model == "recode" else "U8S8"}, dynamic=True)
        if job.optimized:
            # Repeat in a separate session so saving the graph cannot silently
            # change the measured results of the default ORT execution.
            with tempfile.TemporaryDirectory(prefix="optimized-", dir=work) as tmp:
                capture = Path(tmp) / "outputs"
                launch(prefix, [HERE / "qworker.py", graphs[job.model], work / archive, capture,
                                "--enable-all", "--save-optimized", work / f"{job.name}.onnx"])
                production = work / job.name
                check(set(p.name for p in production.iterdir()) == set(p.name for p in capture.iterdir()),
                      "optimized session output files changed")
                for p in production.iterdir():
                    check(filecmp.cmp(p, capture / p.name, shallow=False),
                          f"saving the optimized graph changed {job.name}/{p.name}")

    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        list(pool.map(execute, batch))
        if args.switch:
            mixed = [Job("stock-then-perm", "perm", "stock-then-perm", prefill="stock"),
                     Job("perm-then-stock", "stock", "perm-then-stock", prefill="perm")]
            list(pool.map(execute, mixed))
            batch.extend(mixed)
    out = args.output / "mlas-qwen"
    out.mkdir(exist_ok=True)
    report["results"] = {job.name: summarize(job, work, out, data, tokenizer) for job in batch}
    if args.optimized:
        report["optimized"] = {}
        for job in batch:
            if job.optimized:
                details = compare(graphs[job.model], work / f"{job.name}.onnx")
                for key, expected in PINS["fusion"][job.model].items():
                    check(details[key] == expected, f"optimized graph changed {job.name} {key}")
                report["optimized"][job.name] = details
    if args.audit:
        report["integer_audit"] = diagnose(guest, graphs, work)
    write_json(out / "trace.json", report)
    print("PASS ", len(batch), "generation traces checked against complete FP32 rows")


if __name__ == "__main__":
    parser = options(__doc__)
    parser.add_argument("--jobs", type=int, choices=range(1, 5), default=1,
                        help="concurrent ORT sessions, 4 intra-op threads each")
    parser.add_argument("--wiki", action="store_true", help="also check the first 128 WikiText positions")
    parser.add_argument("--switch", action="store_true", help="swap stock and perm after prefill")
    parser.add_argument("--adjacent", action="store_true", help="test one swap and the other 167 projections")
    parser.add_argument("--audit", action="store_true", help="audit every guest stock and perm integer dot")
    parser.add_argument("--optimized", action="store_true",
                        help="also check standard graphs with ORT_ENABLE_ALL and inspect the fusions")
    parser.add_argument("--exec-trace", action="store_true", help="verify QEMU block entries")
    with tempfile.TemporaryDirectory(prefix="mlas-qwen-") as tmp:
        verify(parser.parse_args(), Path(tmp))
