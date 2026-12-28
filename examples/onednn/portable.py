"""Export standard ONNX and test the installed ORT optimizer without a plugin."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
import multiprocessing
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import onnx
import onnxruntime as ort

from deploy import NAMES, bounds, prompts, records, timings, transcript, transformed
from check import require
from fold import restore_standard_ops, verify
from assets import digest, fetch, write_json
from decode import MODEL, TEST, feed, session

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "mlas"))
from qfusion import compare as compare_optimized
from qworker import QWEN25

VARIANTS = ("stock", *NAMES)
LEVELS = ("disabled", "all")


def export(cache, out, offline, export_only=False):
    out.mkdir(parents=True, exist_ok=False)
    fetch(cache, {"qwen05"}, extra=[] if export_only else [TEST], offline=offline)
    a, b = transformed(cache)
    report = verify(a, b)
    report.update(bounds(b))
    report["model_sha256"] = {"stock": digest(cache / MODEL)}
    report["custom_model_sha256"] = {}
    for key, model in zip(NAMES, (a, b), strict=True):
        report["custom_model_sha256"][key] = sha256(model.SerializeToString()).hexdigest()
        restore_standard_ops(model)
        require(all(n.domain == "" for n in model.graph.node)
                and sum(n.op_type == "MatMulInteger" for n in model.graph.node) == 168,
                "expected standard ONNX projections")
        onnx.checker.check_model(model)
        path = out / f"{key}.onnx"
        onnx.save(model, path)
        report["model_sha256"][key] = digest(path)
    verify(a, b)
    write_json(out / "graph.json", report)
    return report


def path_for(cache, out, key):
    return cache / MODEL if key == "stock" else out / f"{key}.onnx"


def generate(task):
    cache, out, count, level, key = task
    runtime = session(path_for(cache, out, key), 4, optimized=(level == "all"))
    return records(runtime, prompts(cache, count), f"{level} {key}")


def compare(rows, reference):
    fields = ("tokens", "logits_sha256", "kv_sha256")
    return {k: sum(x[k] != y[k] for x, y in zip(rows, reference, strict=True)) for k in fields}


def evaluate(cache, out, count, workers):
    tests = [(cache, out, count, opt, key) for opt in LEVELS for key in VARIANTS]
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        results = dict(zip(((t[3], t[4]) for t in tests), pool.map(generate, tests), strict=True))
    report = {}
    for level in LEVELS:
        baseline = results[level, "stock"]
        report[level] = dict(prompts=count, generated_tokens=sum(len(r["tokens"]) for r in baseline),
                             eos=sum(r["eos"] for r in baseline), first_tokens=baseline[0]["tokens"],
                             transcript_sha256=transcript(baseline))
        for key in NAMES:
            rows = results[level, key]
            require(rows == baseline, f"{level} {key} differs from stock: {compare(rows, baseline)}")
            report[level][key] = compare(rows, baseline)
    report["between_levels"] = compare(results["all", "stock"], results["disabled", "stock"])
    write_json(out / "generations.json", report)
    return report


def trace(cache, out, key):
    _, _, ids = prompts(cache, 1)[0]
    return profile_graph(path_for(cache, out, key), out, key, ids, feed, QWEN25)


def profile_graph(path, out, key, ids, inputs, layout):
    with TemporaryDirectory(dir=out) as tmp:
        optimized = Path(tmp) / "optimized.onnx"
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.optimized_model_filepath = str(optimized)
        opts.enable_profiling = True
        opts.profile_file_prefix = str(Path(tmp) / "ort")
        runtime = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
        past, capture = None, {}
        for phase, tokens in (("prefill", ids), ("decode", [785])):
            logits, *past = runtime.run(None, inputs(tokens, past))
            present = sha256()
            for x in past:
                present.update(x)
            capture[phase] = dict(rows=len(tokens), present_length=past[0].shape[2],
                                  token=int(logits[0, -1].argmax()), logits_sha256=sha256(logits).hexdigest(),
                                  present_sha256=present.hexdigest())
        events = json.loads(Path(runtime.end_profiling()).read_text())
        del runtime
        audit = compare_optimized(path, optimized, layout=layout)
        kinds = audit["projection_kernels"]
        down = {f"/model/layers.{i}/mlp/down_proj/MatMul_quant" for i in range(layout.layers)}
        fused = "MatMulIntegerToFloat" if key == "explicit" else "DynamicQuantizeMatMul"
        require(all(kinds[n] == "com.microsoft." + fused for n in down),
                f"unexpected down projection in optimized {key} graph")
        runs = Counter((e["name"].removesuffix("_kernel_time"), e["args"]["op_name"])
                       for e in events if e.get("args", {}).get("provider") == "CPUExecutionProvider")
        by_node = {n: runs[n, op.split(".")[-1]] for n, op in kinds.items()}
        require(all(count == 2 for count in by_node.values()), "missing optimized projection executions")
        ops = ("Gather", "DynamicQuantizeLinear", "com.microsoft.MatMulIntegerToFloat",
               "com.microsoft.DynamicQuantizeMatMul")
        result = dict(graph_nodes=audit["nodes"], down_op=fused, down_execs=sum(by_node[n] for n in down),
                      projection_execs=sum(by_node.values()),
                      projection_inputs_sha256=audit["projection_inputs_sha256"],
                      ops={op.split(".")[-1]: audit["operators"].get(op, 0) for op in ops})
    return result, capture


def inspect(cache, out):
    report, baseline = {}, None
    for key in VARIANTS:
        report[key], capture = trace(cache, out, key)
        if baseline is None:
            baseline = capture
        require(capture == baseline, f"{key} differs from optimized stock")
    write_json(out / "optimizer.json", dict(**report, reference=baseline))
    return baseline


def collect(out):
    report = dict(onnx=onnx.__version__, onnxruntime=ort.__version__, generation_threads=4,
                  cpu=next(s.partition(":")[2].strip() for s in Path("/proc/cpuinfo").read_text().splitlines()
                           if s.startswith("model name")))
    for key in ("graph", "optimizer", "generations", "timings"):
        report[key] = json.loads((out / f"{key}.json").read_text())
    if (out / "proof.json").exists():
        report["proof"] = json.loads((out / "proof.json").read_text())
    write_json(out / "portable.json", report)
    for phase in ("prefill", "decode"):
        t = report["timings"][phase]
        print(f"{phase} medians {t['medians_ms']} ms, paired p10/50/90 {t['paired_percentiles']}%")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True, help="pinned asset cache")
    parser.add_argument("--output", type=Path, required=True, help="fresh directory for the two graphs")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--lean", action="store_true", help="check the exported matrix bytes with Lean")
    parser.add_argument("--export-only", action="store_true", help="write both models without benchmarking")
    parser.add_argument("--prompts", type=int, default=1, help="first 1 to 128 complete generations")
    parser.add_argument("--workers", type=int, default=1, help="parallel correctness workers, each with 4 threads")
    parser.add_argument("--cpu", type=int, help="pin timed sessions to this logical CPU")
    parser.add_argument("--pairs", type=int, default=12, help="timed pairs per phase, multiple of four")
    args = parser.parse_args()
    if not 1 <= args.prompts <= 128 or not 1 <= args.workers <= 6:
        parser.error("choose 1 to 128 prompts and 1 to 6 correctness workers")
    if not args.export_only:
        allowed = os.sched_getaffinity(0)
        if args.cpu is None:
            args.cpu = min(allowed)
        if args.cpu not in allowed or args.pairs < 4 or args.pairs % 4:
            parser.error("choose an available logical CPU and a positive multiple of four pairs")
    graph = export(args.cache, args.output, args.offline, args.export_only)
    print(f"Standard ONNX {args.output / 'folded.onnx'} {graph['model_sha256']['folded']}", flush=True)
    if args.lean:
        from fold_proof import prove
        write_json(args.output / "proof.json", prove(args.cache, args.output))
    if args.export_only:
        return
    reference = inspect(args.cache, args.output)
    evaluate(args.cache, args.output, args.prompts, args.workers)
    result = timings(args.cache, args.output, args.pairs, args.cpu, optimized_stock=reference)
    write_json(args.output / "timings.json", result)
    collect(args.output)


if __name__ == "__main__":
    main()
