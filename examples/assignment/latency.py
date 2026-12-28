#!/usr/bin/env python3
"""Measure four pinned CPU decoder deployments on identical ARC prompts and real KV state."""

import argparse
import gc
from hashlib import sha256
from itertools import permutations
import json
import os
from pathlib import Path
import random
import resource
import subprocess
import sys
import tempfile
import time

from elision import HERE, ROOT, digest, evaluate, load, report, suite, validate
import numpy as np

MODES = ("perm", "elide", "auto", "recode")
STAGES = ("prefill", "decode")
SEED = 20261228
LENGTH = 64
# All rows that have exactly 64 input tokens with each of the three pinned tokenizers.
QUESTIONS = (("ARC-Challenge", 930), ("ARC-Easy", 127), ("ARC-Easy", 927),
             ("ARC-Easy", 1666), ("ARC-Easy", 1860), ("ARC-Easy", 2017))


def schedule(quick=False):
    """Each prompt sees every order of the four deployments, in both stages."""
    rng = random.Random(SEED)
    orders = list(permutations(range(len(MODES))))
    stages = []
    for stage in STAGES:
        rows = [(stage, i, list(order)) for i in range(len(QUESTIONS))
                for order in (rng.sample(orders, 1) if quick else orders)]
        rng.shuffle(rows)
        stages.append(rows)
    trials = []
    for i, pair in enumerate(zip(*stages, strict=True)):
        trials.extend(pair if i % 2 == 0 else pair[::-1])
    return trials


def summary(rows, quick=False):
    result = {}
    data = {stage: {key: [] for key in MODES} for stage in STAGES}
    for row, (stage, index, order) in zip(rows, schedule(quick), strict=True):
        validate((row["stage"], row["prompt"], row["order"]) == (stage, index, order),
                 "unexpected round or method order")
        for name in ("ns", "cpu_ns", "involuntary"):
            values = row[name]
            validate(len(values) == len(MODES) and all(type(x) is int and
                     x >= (0 if name == "involuntary" else 1) for x in values), "invalid timing")
        for k, value in zip(order, row["ns"], strict=True):
            data[stage][MODES[k]].append(value)
    for stage, durations in data.items():
        result[stage] = {}
        for key, values in durations.items():
            ns = np.array(values, dtype=np.float64)
            ratios = ns / durations["perm"]
            p10, p50, p90, p95 = np.percentile(ns/1e6, [10, 50, 90, 95])
            lo, mid, hi = np.percentile(ratios, [10, 50, 90])
            result[stage][key] = dict(rounds=len(ns), p10_ms=float(p10), p50_ms=float(p50),
                                      p90_ms=float(p90), p95_ms=float(p95),
                                      paired_ratio_vs_perm=[float(lo), float(mid), float(hi)],
                                      faster_than_perm=int(np.count_nonzero(ratios < 1)))
    return result


def topology(cpu):
    folder = Path(f"/sys/devices/system/cpu/cpu{cpu}")
    siblings = []
    for part in (folder / "topology/thread_siblings_list").read_text().strip().split(","):
        ends = list(map(int, part.split("-")))
        siblings.extend(i for i in range(ends[0], ends[-1]+1) if i != cpu)
    domains = sorted(p.name for p in folder.glob("node[0-9]*"))
    l3 = folder / "cache/index3/shared_cpu_list"
    return dict(cpu=cpu, siblings=siblings, numa=domains, l3=l3.read_text().strip() if l3.exists() else None)


def usage(cpus):
    counters = {}
    for line in Path("/proc/stat").read_text().splitlines():
        name, *numbers = line.split()
        if name.startswith("cpu") and name[3:].isdigit() and int(name[3:]) in cpus:
            values = list(map(int, numbers[:8]))
            counters[int(name[3:])] = (sum(values), values[3]+values[4])
    validate(set(counters) == cpus, "CPU counters missing")
    return counters


def busy(before, after):
    result = {}
    for cpu, (total, idle) in before.items():
        t, i = after[cpu]
        validate(t > total and 0 <= i-idle <= t-total, "invalid CPU counters")
        result[str(cpu)] = 1 - (i-idle)/(t-total)
    return result


def tasks():
    return {int(p.name) for p in Path("/proc/self/task").iterdir()}


def pinned_sessions(paths, cpus):
    """Pin caller and each ORT worker separately. Use the same physical cores for all sessions."""
    validate(bool(cpus) and len(set(cpus)) == len(cpus) and set(cpus) <= os.sched_getaffinity(0),
             "choose distinct CPUs allowed by the current process")
    for entry in map(topology, cpus):
        validate(not set(cpus).intersection(entry["siblings"]), "use separate physical cores")
    os.sched_setaffinity(0, {cpus[0]})
    assignments = {os.getpid(): cpus[0]}
    sessions = {}
    for key in MODES:
        before = tasks()
        s = evaluate.session(paths[key], len(cpus))
        workers = sorted(tasks() - before)
        validate(len(workers) == len(cpus)-1, f"unexpected ORT worker count for {key}")
        for tid, cpu in zip(workers, cpus[1:], strict=True):
            os.sched_setaffinity(tid, {cpu})
            assignments[tid] = cpu
        sessions[key] = s
    return sessions, assignments


def check_pins(assignments):
    for tid, cpu in assignments.items():
        validate(os.sched_getaffinity(tid) == {cpu}, "unexpected thread affinity")


def approved(family):
    data = load(HERE / f"evidence/elision-{family}.json")
    result = {k: report.pinned(family, k)[1] for k in MODES if k != "elide"}
    validate(data["reference"] == result["recode"], "wrong elision control graph")
    result["elide"] = data["candidate"]
    return result


def prompts(family, cache):
    evaluate.download(cache, offline=True)
    token = cache / suite.FOLDERS[family] / "tokenizer.json"
    validate(digest(token) == report.pinned(family, "recode")[0], "unexpected tokenizer")
    tokenizer = evaluate.Tokenizer.from_file(str(token))
    codes = evaluate.labels(tokenizer)
    xs = {(s, i): ids for s, i, _, _, ids in evaluate.examples(cache, tokenizer, codes, None)
          if (s, i) in QUESTIONS}
    validate(set(xs) == set(QUESTIONS) and all(len(x) == LENGTH for x in xs.values()),
             "expected six pinned 64-token ARC prompts")
    return [xs[key] for key in QUESTIONS]


def feed(ids, state, past):
    return dict(state, input_ids=np.array([ids], np.int64),
                attention_mask=np.ones((1, past+len(ids)), np.int64),
                position_ids=np.arange(past, past+len(ids), dtype=np.int64)[None, :])


def fingerprint(outputs):
    h = sha256()
    for x in outputs:
        validate(x.dtype == np.dtype("<f4") and x.flags.c_contiguous and np.isfinite(x).all(),
                 "unexpected or non-finite output")
        h.update(memoryview(x))
    return h.hexdigest()


def identical(expected, observed):
    return len(expected) == len(observed) and all(
        a.shape == b.shape and a.dtype == b.dtype and np.array_equal(a.view("u4"), b.view("u4"))
        for a, b in zip(expected, observed))


def prepare(sessions, xs, vocab):
    reference = sessions["recode"]
    past = evaluate.inputs(reference)
    names = ["logits", *(key.replace("past_key_values.", "present.") for key in past)]
    validate(all([out.name for out in s.get_outputs()] == names for s in sessions.values()),
             "unexpected KV order")
    metadata, last, tokens, calls = [], [], [], {}
    for i, ids in enumerate(xs):
        split, index = QUESTIONS[i]
        record = dict(split=split, index=index, ids_sha256=sha256(np.array(ids, "<i4")).hexdigest())
        batch = feed(ids, past, 0)
        for stage, width in zip(STAGES, (LENGTH, 1), strict=True):
            result = reference.run(None, batch)
            validate(result[0].shape == (1, width, vocab), "wrong logit shape")
            for key, value in zip(past, result[1:], strict=True):
                _, h, _, d = past[key].shape
                validate(value.shape == (1, h, LENGTH + int(stage == "decode"), d), "wrong KV shape")
            logits = result[0][0, -1]
            token = int(logits.argmax())
            last.append(logits)
            tokens.append(token)
            record[stage] = dict(outputs_sha256=fingerprint(result), token=token)
            calls[stage, i] = batch, result
            if stage == "prefill":
                batch = feed([token], dict(zip(past, result[1:], strict=True)), LENGTH)
        metadata.append(record)
    with tempfile.TemporaryDirectory() as tmp:
        data, ids = Path(tmp) / "logits.f32", Path(tmp) / "tokens.i32"
        np.array(last, dtype="<f4").tofile(data)
        np.array(tokens, dtype="<i4").tofile(ids)
        proof = json.loads(subprocess.check_output([ROOT / ".lake/build/bin/qgreedy", "--rows",
                                                    data, ids, str(vocab)]))
        validate(proof["accepted"] and proof["rows"] == len(last) and proof["vocab"] == vocab,
                 "invalid greedy decision")
        proof.update(logits_sha256=digest(data), tokens_sha256=digest(ids))
    return calls, metadata, proof


def execute(sessions, calls, stage, i, order):
    batch, expected = calls[stage, i]
    row = dict(stage=stage, prompt=i, order=order, ns=[], cpu_ns=[], involuntary=[])
    pending = []
    for index in order:
        run = sessions[MODES[index]].run
        prior = resource.getrusage(resource.RUSAGE_SELF).ru_nivcsw
        cpu = time.process_time_ns()
        start = time.perf_counter_ns()
        outputs = run(None, batch)
        elapsed = time.perf_counter_ns()-start
        active = time.process_time_ns()-cpu
        switches = resource.getrusage(resource.RUSAGE_SELF).ru_nivcsw-prior
        row["ns"].append(elapsed)
        row["cpu_ns"].append(active)
        row["involuntary"].append(switches)
        pending.append(outputs)
    # Keep all four results alive until the end of the round. No comparison
    # or deallocation of the preceding result is inside the timed section.
    for index, outputs in zip(order, pending, strict=True):
        validate(identical(expected, outputs), f"changed {stage} tensors at {MODES[index]} prompt {i}")
    return row


def measure(args):
    family = args.family
    cpus = args.cpus
    setup = [topology(cpu) for cpu in cpus]
    observed = set(cpus).union(*(t["siblings"] for t in setup))
    paths = {k: args.elided / "model.onnx" if k == "elide" else
             suite.artifact(args.cache, args.qwen, args.deploy, family, k) for k in MODES}
    files = approved(family)
    xs = prompts(family, args.cache)
    for key, path in paths.items():
        validate(evaluate.model_files(path) == files[key], f"unexpected {key} model")
    print("Model and input checks passed", file=sys.stderr, flush=True)
    sessions, workers = pinned_sessions(paths, cpus)
    vocab = load(HERE / f"evidence/elision-{family}.json")["arc"]["vocab"]
    calls, questions, greedy = prepare(sessions, xs, vocab)
    check_pins(workers)
    trials = schedule(args.quick)
    warmup = schedule(True)
    gc.collect()
    gc.disable()
    try:
        for test in warmup:
            execute(sessions, calls, *test)
        check_pins(workers)
        load_start = list(os.getloadavg())
        before = usage(observed)
        start = time.perf_counter_ns()
        rows = []
        for test in trials:
            rows.append(execute(sessions, calls, *test))
            if len(rows) % 48 == 0:
                print(f"{len(rows)}/{len(trials)} rounds", file=sys.stderr, flush=True)
        elapsed = time.perf_counter_ns() - start
        utilization = busy(before, usage(observed))
        load_end = list(os.getloadavg())
        check_pins(workers)
    finally:
        gc.enable()
    for key, path in paths.items():
        validate(evaluate.model_files(path) == files[key], f"changed {key} model")
    return dict(schema="order-latency-v1", family=family, quick=args.quick, modes=list(MODES),
                files=files, prompts=questions, prefill_tokens=LENGTH, decode_tokens=1,
                threads=len(cpus), topology=setup, system=evaluate.environments(),
                optimized=False, plugin=None, seed=SEED, greedy=greedy, warmup_rounds=len(warmup),
                load_start=load_start, load_end=load_end, elapsed_ns=elapsed, busy_fraction=utilization,
                peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                summary=summary(rows, args.quick), rounds=rows)


def save(path, result):
    header = {k: v for k, v in result.items() if k != "rounds"}
    lines = [json.dumps(v, separators=(",", ":"), allow_nan=False) for v in result["rounds"]]
    text = json.dumps(header, allow_nan=False, indent=2, sort_keys=True)
    with path.open("x", encoding="utf-8") as stream:
        stream.write(text[:-2] + ',\n  "rounds": [\n    ' + ',\n    '.join(lines) + '\n  ]\n}\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("family", choices=("qwen", "q3", "he"))
    for key in ("cache", "qwen", "deploy", "elided", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--cpus", type=int, nargs="+", required=True, help="one logical CPU per core")
    parser.add_argument("--quick", action="store_true", help="smoke test, six measured rounds per stage")
    args = parser.parse_args()
    if not sys.platform.startswith("linux"):
        parser.error("per-worker affinity and host counters require Linux")
    if args.output.exists() or not args.output.parent.is_dir():
        parser.error("provide a new file in an existing directory")
    subprocess.run(["lake", "--wfail", "build", "qgreedy"], cwd=ROOT, check=True, stdout=sys.stderr)
    result = measure(args)
    save(args.output, result)
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
