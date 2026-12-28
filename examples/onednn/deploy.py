"""Build, audit, and time two complete Qwen decoders with identical oneDNN dispatch."""

import argparse
from collections import Counter
from functools import cache
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter_ns

import numpy as np
import onnx
import onnxruntime as ort
from tokenizers import Tokenizer

from check import CAPS, DEFAULT_RUNNER, require
from fold import fold, plan, verify
from reference import peak_weight

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "qwen"))
from assets import build, digest, fetch, write_json
from decode import MODEL, TEST, feed, generate, questions, run_generation, session
from layout import orders, rewrite

NAMES = ("explicit", "folded")
SHAPES = {(896, 896): 48, (896, 128): 48, (896, 4864): 48, (4864, 896): 24}


def bounds(model, *, expected=SHAPES):
    """Check all serialized constants again after moving both rows and columns."""
    constants = {t.name: t for t in model.graph.initializer}
    shapes = Counter()
    peak = 0
    for node in model.graph.node:
        if node.op_type != "PairDnnl":
            continue
        b = onnx.numpy_helper.to_array(constants[node.input[1]])
        require(b.dtype == np.int8 and b.shape in expected, "unexpected weight")
        require(not np.any(np.abs(b[::2].astype(np.int16) + b[1::2]) > 128), "unsafe pair")
        shapes[b.shape] += 1
        peak = max(peak, peak_weight(b))
    require(shapes == expected and 255*peak <= 2**24, "projection profile or accumulator range")
    return dict(projections=sum(shapes.values()), weights=sum(k*n*r for (k, n), r in shapes.items()),
                peak_magnitude=255*peak, unsafe=0)


def transformed(cache):
    model = onnx.load(cache / MODEL)
    base = rewrite(model, engine="dnnl", orders=orders(model), share_orders=True)
    del model
    return base, fold(base)


def prepare(args):
    cache, out = args.cache, args.output
    out.mkdir(parents=True, exist_ok=False)
    inputs = fetch(cache, {"qwen05", "build"}, extra=[TEST], offline=args.offline)
    build(cache, out, args.onednn_prefix)
    base, folded = transformed(cache)
    onnx.save(base, out / "explicit.onnx")
    onnx.save(folded, out / "folded.onnx")
    del base, folded
    a, b = (onnx.load(out / f"{name}.onnx") for name in NAMES)
    graph = verify(a, b)
    require(graph["layout_gathers"] == [96, 72], "expected exactly 24 eliminated gathers")
    graph.update(bounds(b))
    graph.update(model_sha256={name: digest(out / f"{name}.onnx") for name in NAMES},
                 input_sha256=inputs, onnx=onnx.__version__, onnxruntime=ort.__version__,
                 plugin=json.loads((out / "build.json").read_text()),
                 kernel_sha256=digest(Path(__file__).with_name("kernel.hpp")))
    write_json(out / "graph.json", graph)


def prompts(cache, limit):
    tokenizer = Tokenizer.from_file(str(cache / "qwen05/tokenizer.json"))
    return list(questions(cache, tokenizer))[:limit]


def transcript(rows):
    return sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()


def stock(cache_dir, out, count):
    """Re-run the unmodified checkpoint and check every selected token with qgreedy."""
    from assets import ROOT
    subprocess.run(["lake", "--wfail", "build", "qgreedy"], cwd=ROOT, check=True)
    rows = run_generation(cache_dir, out, "stock", 4, count, check_all=True)
    checks = json.loads((out / "stock.greedy.json").read_text())
    require(len(checks) == count and all(r["accepted"] and r["sample_id"] == i
            and r["tokens"] == rows[i]["tokens"] for i, r in enumerate(checks)), "greedy coverage")
    for row in rows:
        row.pop("trace")
        row["tokens_in"] = row.pop("prompt_length")
    records = {}
    for field in ("prompt", "logits", "kv"):
        content = b"".join(bytes.fromhex(r[field + "_sha256"]) for r in rows)
        records[field + "_commitment"] = sha256(content).hexdigest()
    return dict(**records, transcript_sha256=transcript(rows), greedy_sha256=digest(out / "stock.greedy.json"),
                requests=count, decisions=sum(r["rows"] for r in checks))


def records(runtime, requests, name, previous=None):
    rows = []
    for i, row, ids in requests:
        record = generate(runtime, ids)
        record.pop("trace")
        rows.append(dict(sample_id=i, banking77_row=row, tokens_in=len(ids),
                         prompt_sha256=sha256(np.asarray(ids, "<i4")).hexdigest(), **record))
        if previous is not None:
            require(rows[-1] == previous[i], f"generation differs at prompt {i}")
        if (i+1) % 16 == 0 or i+1 == len(requests):
            print(f"{name} {i+1}/{len(requests)} prompts", flush=True)
    return rows


def generations(cache, out, count):
    """Hash every logit and KV byte via the same decoder as the application."""
    requests = prompts(cache, count)
    rows = None
    for name in NAMES:
        runtime = session(out / f"{name}.onnx", 4, out / "kernel.so")
        rows = records(runtime, requests, name, rows)
        del runtime
    return dict(prompts=count, generated_tokens=sum(len(r["tokens"]) for r in rows),
                prefill_tokens=sum(r["tokens_in"] for r in rows),
                eos=sum(r["eos"] for r in rows), generation_threads=4,
                tokens_first=rows[0]["tokens"],
                transcript_sha256=transcript(rows),
                unequal_prompts=0)


@cache
def captured():
    return json.loads((Path(__file__).parent / "evidence/qwen.json").read_text())["phases"]


def check_result(outputs, phase, reference=None, *, layout=(24, 2, 64)):
    """Bind both instrumented and ordinary executions to the stock ORT capture."""
    expected = (captured() if reference is None else reference)[phase]
    layers, heads, width = layout
    logits, *kv = outputs
    require(logits.shape == (1, expected["rows"], 151936) and logits.dtype == np.float32
            and sha256(logits).hexdigest() == expected["logits_sha256"], f"{phase} logits differ")
    present = sha256()
    for x in kv:
        require(x.shape == (1, heads, expected["present_length"], width) and x.dtype == np.float32,
                "invalid KV cache")
        present.update(x)
    require(len(kv) == 2*layers and present.hexdigest() == expected["present_sha256"],
            f"{phase} KV cache differs")


def inspect_profile(path, folded):
    """Count executed Gather nodes by dtype and complete shape, excluding word embeddings."""
    counts = Counter()
    for event in json.loads(Path(path).read_text()):
        a = event.get("args", {})
        if a.get("op_name") != "Gather":
            continue
        for m in (26, 1):
            for k in (896, 4864):
                if a["input_type_shape"] == [{"uint8": [1, m, k]}, {"int64": [k]}]:
                    require(a["provider"] == "CPUExecutionProvider" and int(a["output_size"]) == m*k
                            and a["output_type_shape"] == [{"uint8": [1, m, k]}], "wrong Gather")
                    counts[m, k] += 1
    profile = {}
    for m in (26, 1):
        require(counts[m, 896] == 72 and counts[m, 4864] == (0 if folded else 24),
                "unexpected runtime layout Gather count")
        profile[str(m)] = dict(width_896=counts[m, 896], width_4864=counts[m, 4864],
                               bytes=sum(counts[m, k]*m*k for k in (896, 4864)))
    return profile


def instrument(model, blocks, out, label, folded):
    t = onnx.TensorProto
    types = [t.INT32, t.INT32, t.FLOAT, t.FLOAT, t.UINT8, t.UINT8, t.INT32]
    for block in blocks:
        names = [block.gate, block.up, block.product, block.scale, block.zero,
                 block.quantized if folded else block.gathered, block.output]
        model.graph.output.extend(onnx.helper.make_tensor_value_info(name, typ, None)
                                  for name, typ in zip(names, types, strict=True))
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    opts.register_custom_ops_library(str(out / "kernel.so"))
    opts.enable_profiling = True
    opts.profile_file_prefix = str(out / label)
    return ort.InferenceSession(model.SerializeToString(), opts, providers=["CPUExecutionProvider"])


def profile(cache, out, mode):
    model = onnx.load(out / "explicit.onnx")
    blocks = plan(model.graph)
    order, = (onnx.numpy_helper.to_array(t) for t in model.graph.initializer if t.name == blocks[0].table)
    _, _, ids = prompts(cache, 1)[0]
    expected, report = {}, {}
    for i, name in enumerate(NAMES):
        if i:
            model = onnx.load(out / f"{name}.onnx")
        runtime = instrument(model, blocks, out, f"{mode}-{name}", bool(i))
        del model
        past = None
        for phase, tokens in (("prefill", ids), ("decode", [785])):
            results = runtime.run(None, feed(tokens, past))
            check_result(results[:49], phase)
            past = results[1:49]
            taps = results[49:]
            require(len(taps) == 7*24, "missing taps")
            capture = sha256()
            for j, value in enumerate(taps):
                if j % 7 < 3 and not i:
                    value = np.take(value, order, axis=-1)
                require(np.isfinite(value).all(), "nonfinite tap")
                capture.update(value)
                if not i:
                    expected[phase, j] = value
                else:
                    ref = expected[phase, j]
                    require(value.shape == ref.shape and value.dtype == ref.dtype
                            and value.tobytes() == ref.tobytes(), f"{phase} layer {j//7} tap {j%7}")
            report[phase] = dict(tensors=len(taps), elements=sum(x.size for x in taps),
                                 bytes=sum(x.nbytes for x in taps), sha256=capture.hexdigest())
        report[name] = inspect_profile(runtime.end_profiling(), bool(i))
        del runtime
    return report


def dispatch(log, mode, *, matrices=SHAPES, calls_by_rows=None):
    """Match actual primitive executions to the expected matmul dimensions."""
    if calls_by_rows is None:
        calls_by_rows = {1: 2, 26: 2}
    require("oneDNN v3.15.0" in log and "runtime:sequential,nthr:1" in log, "unexpected build")
    calls = [s.split(",") for s in log.splitlines() if ",primitive,exec,cpu,matmul," in s]
    required = ["src:u8::blocked:ab", "wei:s8::blocked:ab", "dst:s32::blocked:ab",
                "attr-scratchpad:user", "attr-zero-points:src0:0:s32"]
    require(all(all(key in ",".join(line) for key in required) for line in calls), "wrong descriptors")
    shapes = Counter(c[-2] for c in calls)
    require(shapes == {f"{m}x{k}:{k}x{n}": count*r for (k, n), r in matrices.items()
                       for m, count in calls_by_rows.items()},
            "unexpected matmul executions")
    implementations = Counter(c[6] for c in calls)
    require(all(x == "gemm:jit" if mode == "avx2" else "vnni" in x for x in implementations),
            f"unexpected implementations {implementations}")
    return dict(implementations=implementations, shapes=shapes)


def timings(cache, out, pairs, cpu, *, optimized_stock=None):
    _, _, ids = prompts(cache, 1)[0]
    return paired_times(out, pairs, cpu, feed(ids), lambda past: feed([785], past),
                        reference=optimized_stock)


def paired_times(out, pairs, cpu, payload, next_token, *, reference=None, layout=(24, 2, 64)):
    """Two independent session builds, reversed construction and execution orders."""
    os.sched_setaffinity(0, {cpu})
    require(pairs >= 4 and pairs % 4 == 0, "pairs must be a positive multiple of four")
    samples = {"prefill": [], "decode": []}
    standard = reference is not None
    plugin = None if standard else out / "kernel.so"
    for creation in (NAMES, NAMES[::-1]):
        engines = {name: session(out / f"{name}.onnx", 1, plugin, optimized=standard)
                   for name in creation}
        warm = engines["explicit"].run(None, payload)
        check_result(warm, "prefill", reference, layout=layout)
        for phase, batch in (("prefill", payload), ("decode", next_token(warm[1:]))):
            for i in range(-4, pairs//2):
                elapsed = {}
                results = {}
                for name in (NAMES if i % 2 == 0 else NAMES[::-1]):
                    start = perf_counter_ns()
                    outputs = engines[name].run(None, batch)
                    elapsed[name] = perf_counter_ns() - start
                    results[name] = outputs
                    del outputs
                for name in NAMES:
                    check_result(results[name], phase, reference, layout=layout)
                if i >= 0:
                    samples[phase].append([elapsed[name] for name in NAMES])
                del results
        del engines
    report = {}
    for phase, data in samples.items():
        explicit, folded = np.asarray(data).T
        pct = 100*(folded / explicit - 1)
        report[phase] = dict(samples_ns=data, medians_ms=(np.median(data, axis=0)/1e6).tolist(),
                             paired_percentiles=np.percentile(pct, [10, 50, 90]).tolist(),
                             faster_pairs=int(np.count_nonzero(pct < 0)))
    return dict(cpu=cpu, threads=1, rounds=2, pairs=pairs, warmup_pairs_per_round=4, **report)


def run_worker(args, mode, kind):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("ONEDNN_", "DNNL_"))}
    env.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", TOKENIZERS_PARALLELISM="false")
    if CAPS[mode]:
        env["ONEDNN_MAX_CPU_ISA"] = CAPS[mode]
    if kind == "profile":
        env["ONEDNN_VERBOSE"] = "1"
    print(f"{mode} {kind}", flush=True)
    command = [sys.executable, __file__, "--worker", kind, "--cache", args.cache,
               "--output", args.output, "--isa", mode, "--prompts", str(args.prompts),
               "--cpu", str(args.cpu), "--pairs", str(args.pairs)]
    if kind == "profile":
        with (args.output / f"{mode}.verbose.txt").open("w") as log:
            subprocess.run(command, env=env, check=True, stdout=log)
    else:
        subprocess.run(command, env=env, check=True)


def collect(out, modes):
    graph = json.loads((out / "graph.json").read_text())
    cpu = next(s.partition(":")[2].strip() for s in Path("/proc/cpuinfo").read_text().splitlines()
               if s.startswith("model name"))
    report = dict(graph=graph, cpu=cpu, backends={})
    if (out / "proof.json").exists():
        report["proof"] = json.loads((out / "proof.json").read_text())
        report["stock"] = json.loads((out / "stock.json").read_text())
    for mode in modes:
        evidence = {k: json.loads((out / f"{mode}.{k}.json").read_text()) for k in
                    ("profile", "timings", "generations")}
        evidence["dispatch"] = dispatch((out / f"{mode}.verbose.txt").read_text(), mode)
        if "stock" in report:
            require(evidence["generations"]["transcript_sha256"] == report["stock"]["transcript_sha256"],
                    f"{mode} diverged from the unmodified checkpoint")
        report["backends"][mode] = evidence
        for phase in ("prefill", "decode"):
            t = evidence["timings"][phase]
            print(f"{mode} {phase} medians {t['medians_ms']} ms, "
                  f"paired p10/50/90 {t['paired_percentiles']}%")
        for key in ("profile", "generations"):
            require(evidence[key] == report["backends"][modes[0]][key], f"different {key} by ISA")
    write_json(out / "deployment.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True, help="pinned asset cache")
    parser.add_argument("--output", type=Path, required=True, help="fresh directory for both graphs and reports")
    parser.add_argument("--onednn-prefix", type=Path, default=DEFAULT_RUNNER.parent / "install")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--lean", action="store_true", help="certify row and column orders in Lean")
    parser.add_argument("--isa", choices=list(CAPS), nargs="+", default=["avx2"])
    parser.add_argument("--cpu", type=int, default=min(os.sched_getaffinity(0)), help="pin timed sessions")
    parser.add_argument("--pairs", type=int, default=12, help="timed pairs per phase, multiple of four")
    parser.add_argument("--prompts", type=int, default=1, help="first 1 to 128 complete generations")
    parser.add_argument("--worker", choices=["profile", "timings", "generations"], help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.cpu not in os.sched_getaffinity(0) or args.pairs < 4 or args.pairs % 4:
        parser.error("choose an available logical CPU and a positive multiple of four pairs")
    if not 1 <= args.prompts <= 128 or len(set(args.isa)) != len(args.isa):
        parser.error("provide 1 to 128 prompts and distinct ISA modes")
    if args.worker:
        mode, = args.isa
        if args.worker == "timings":
            result = timings(args.cache, args.output, args.pairs, args.cpu)
        elif args.worker == "generations":
            result = generations(args.cache, args.output, args.prompts)
        else:
            result = profile(args.cache, args.output, mode)
        write_json(args.output / f"{mode}.{args.worker}.json", result)
        return
    prepare(args)
    if args.lean:
        from fold_proof import prove
        write_json(args.output / "proof.json", prove(args.cache, args.output))
        write_json(args.output / "stock.json", stock(args.cache, args.output, args.prompts))
    for mode in args.isa:
        for kind in ("profile", "timings", "generations"):
            run_worker(args, mode, kind)
    collect(args.output, args.isa)


if __name__ == "__main__":
    main()
