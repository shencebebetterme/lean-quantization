#!/usr/bin/env python3
"""Reproduce the MiniLM lowering study. See README.md for trust boundaries and costs."""
import argparse
from contextlib import nullcontext
from collections import Counter
import json
import os
from pathlib import Path
import subprocess
import sys

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ.setdefault("OPENVINO_TELEMETRY_DISABLED", "1")

import numpy as np

from assets import (FLOAT, HERE, MODEL, PUBLISHED, REDUCED, ROOT,
                    build, digest, fetch, write_json)
from guard import load, scan
from lower import projections, rewrite, validate
from workload import (BATCH, LENGTH, bytes_hash, capture, centers, compare,
                      environments, forward, inputs, runner, save_predictions)


def checked_orders(args, model):
    from pairing import optimize

    subprocess.run(["lake", "--wfail", "build", "qassign"], cwd=ROOT, check=True)
    plan = args.output / "general.json"
    subprocess.run([sys.executable, HERE.parent/"assignment/general.py", args.cache/MODEL, plan],
                   cwd=ROOT, check=True)
    general = json.loads(plan.read_text(encoding="utf-8"))
    separate = args.output / "individual.json"
    subprocess.run([sys.executable, HERE.parent/"assignment/general.py", args.cache/MODEL, separate,
                    "--independent"], cwd=ROOT, check=True)
    individual = json.loads(separate.read_text(encoding="utf-8"))
    _, groups = projections(model)
    validate([g["indices"] for g in general["groups"]] == list(groups.values()),
             "grouped nodes disagree with certificate")
    orders = {g["indices"][0]: g["order"] for g in general["groups"]}
    individual_orders = {g["indices"][0]: g["order"] for g in individual["groups"]}
    other, result = optimize(model, args.output/"bipartite")
    validate(general["cost"] <= result["cost"] <= general["identity_cost"], "cost contradiction")
    return {"optimal": orders, "bipartite": other, "individual": individual_orders}, {
        "individual": individual["cost"],
        "identity": general["identity_cost"], "bipartite": result["cost"], "optimal": general["cost"],
        "odd_cuts": sum(g["odd_cuts"] for g in general["groups"])}


def save_model(path, model):
    path.write_bytes(model.SerializeToString(deterministic=True))
    return dict(sha256=digest(path), bytes=path.stat().st_size, nodes=len(model.graph.node))


def prepare(args):
    out = args.output
    model, source = load(args.cache/MODEL)
    result = {"model_sha256": source, "scan": scan(model), "variants": {}}
    plugin = build(args.cache, out, args.onednn_prefix, args.cxx)
    result["plugin_sha256"] = digest(plugin)
    orders = {}
    if args.matching:
        orders, result["pairing"] = checked_orders(args, model)
    if args.comparators:
        extra, sha = load(args.cache/REDUCED)
        result["reduced_control"] = dict(source_sha256=sha, **scan(extra))
    # A name is a fully defined transformation, including how the dot is lowered.
    jobs = [("raw", "none", "raw", None), ("sparse", "none", "sparse", None),
            ("split", "none", "split", None), ("recode", "recode", "ort", None),
            ("halves", "halves", "ort", None), ("residual", "residual", "ort", None),
            ("raw-halves", "halves", "raw", None), ("raw-residual", "residual", "raw", None)]
    for plan in orders:
        jobs.extend([(plan+"-raw", "none", "raw", plan),
                     (plan+"-sparse", "none", "sparse", plan)])
    if args.onednn_prefix:
        jobs += [("dnnl", "none", "dnnl", None), ("dnnl-halves", "halves", "dnnl", None),
                 ("dnnl-residual", "residual", "dnnl", None)]
        if args.matching:
            jobs.append(("dnnl-optimal", "residual", "dnnl", "optimal"))
    for key, transform, engine, plan in jobs:
        variant = rewrite(model, transform, engine, orders.get(plan), independent=plan == "individual")
        result["variants"][key] = dict(transform=transform, engine=engine, order=plan,
                                        **save_model(out/f"{key}.onnx", variant))
    write_json(out/"models.json", result)
    print("Prepared", len(jobs), "graphs in", out, flush=True)


def openvino_runner(path, threads):
    import openvino as ov
    core = ov.Core()
    model = core.read_model(path)
    model.reshape({t.any_name: [BATCH, LENGTH] for t in model.inputs})
    config = {"INFERENCE_NUM_THREADS": threads, "INFERENCE_PRECISION_HINT": "f32",
              "PERFORMANCE_HINT": "LATENCY"}
    compiled = core.compile_model(model, "CPU", config)
    implementation = Counter(str(node.get_rt_info()["primitiveType"].value)
                             for node in compiled.get_runtime_model().get_ops())
    return lambda data: compiled(data)[0], dict(openvino=ov.__version__, device="CPU",
                                               options=config, primitive_counts=dict(implementation))


def checked_artifacts(args):
    out = args.output
    record = json.loads((out/"models.json").read_text(encoding="utf-8"))
    validate(record["model_sha256"] == digest(args.cache/MODEL), "source model changed")
    validate(record["plugin_sha256"] == digest(out/"kernel.so"), "plugin changed, rebuild")
    for name, spec in record["variants"].items():
        validate(name.replace("-", "").isalnum(), "unexpected graph name")
        validate(spec["sha256"] == digest(out/f"{name}.onnx"), f"{name} changed, rebuild")
    return record


def training(args):
    out = args.output
    x, labels, names, truncated = inputs(args.cache, "train")
    # Exact integer encoding supplies the fixed head on both AVX2 and VNNI hosts.
    f = runner(out/"recode.onnx", args.threads)
    vectors, record = forward(f, x)
    validate(vectors.shape == (10003, 384), "unexpected train split")
    centroids = centers(vectors, labels)
    np.save(out/"prototypes.npy", centroids)
    record.update(model="recode", truncated=truncated, centers_sha256=bytes_hash(centroids))
    write_json(out/"training.json", record)
    print("Froze 77 intent centroids on 10003 training rows", flush=True)
    return centroids, names


def variants(args, artifacts):
    yield "recode", args.output/"recode.onnx", None, "ort"
    yield "stock", args.cache/MODEL, None, "ort"
    for name, spec in artifacts["variants"].items():
        if name == "recode":
            continue
        plugin = args.output/"kernel.so" if spec["engine"] != "ort" else None
        yield name, args.output/f"{name}.onnx", plugin, "ort"
    if args.comparators:
        yield "publisher-u8", args.cache/PUBLISHED, None, "ort"
        yield "fp32", args.cache/FLOAT, None, "ort"

    for backend, enabled in (("optimized", args.optimized), ("openvino", args.openvino)):
        if enabled:
            yield f"{backend}-stock", args.cache/MODEL, None, backend
            for name in ("recode", "halves", "residual"):
                yield f"{backend}-{name}", args.output/f"{name}.onnx", None, backend


def check_head(out, key):
    paths = [out/f"{key}.hidden.f32", out/"mask.u8", out/"centers.f64", out/f"{key}.pred.bin"]
    checked = subprocess.run([ROOT/".lake/build/bin/qpool", *paths], text=True,
                             check=True, capture_output=True)
    result = json.loads(checked.stdout)
    validate(result["accepted"] and result["rows"] == 3080, "head replay failed")
    result["files"] = {p.name: digest(p) for p in paths}
    return result


def evaluate(args):
    out = args.output
    artifacts = checked_artifacts(args)
    if "dnnl" in artifacts["variants"]:
        os.environ["ONEDNN_MAX_CPU_ISA"] = "AVX2"
    centroids, classes = training(args)
    x, labels, names, truncated = inputs(args.cache)
    validate(names == classes and len(labels) == 3080, "unexpected test split or label order")
    stats = {"environment": environments(), "reference": "recode", "threads": args.threads,
             "truncated": truncated, "batch": BATCH, "length": LENGTH, "results": {}}
    # Keep the two matched sets of controls separate: same-runtime integer retargets,
    # and downstream compilers whose floating-point pipelines are free to change.
    references = {}
    for key, path, plugin, backend in variants(args, artifacts):
        info = {"backend": backend, "model_sha256": digest(path)}
        if backend == "openvino":
            execute, ov = openvino_runner(path, args.threads)
            info.update(ov)
        else:
            execute = runner(path, args.threads, plugin, backend == "optimized")
        save = args.exact_head and key in ("recode", "raw")
        with ((out/f"{key}.hidden.f32").open("wb") if save else nullcontext()) as stream:
            e, trace = forward(execute, x, save_hidden=stream)
        del execute
        np.save(out/f"{key}.npy", e)
        if backend not in references:
            references[backend] = (key, e, trace)
        origin, reference, base = references[backend]
        verdict, pred = compare(e, reference, centroids, labels, names)
        save_predictions(out, key, pred, labels, permute=(key != origin))
        if key in ("recode", "raw"):
            (e @ centroids.T).astype("<f8").tofile(out/f"{key}.scores.bin")
            pred.astype("u1").tofile(out/f"{key}.pred.bin")
            labels.astype("u1").tofile(out/"labels.bin")
            if save:
                centroids.astype("<f8").tofile(out/"centers.f64")
                x["attention_mask"].astype("u1").tofile(out/"mask.u8")
                info["head"] = check_head(out, key)
        summary = dict(reference=origin, hidden_equal=trace["hidden_sha256"] == base["hidden_sha256"],
                       **verdict, **info, **trace)

        if backend != "ort":
            other, _ = compare(e, references["ort"][1], centroids, labels, names)
            summary["versus_ort_reference"] = {k: v for k, v in other.items() if k != "changes"}
        stats["results"][key] = summary
        write_json(out/"evaluation.json", stats)
        print(f"{key:22s} {summary['correct']}/{len(labels)} | {summary['flips']} changed"
              f" vs {origin} | raw bytes match {summary['hidden_equal']}", flush=True)

    results = stats["results"]
    # Correctness criteria are byte-level inside the controlled ORT experiment only.
    # A stock kernel on a different machine may have different ISA dispatch.
    required = {"sparse", "split", "halves", "residual", "raw-halves", "raw-residual",
                "bipartite-sparse", "optimal-sparse", "individual-sparse",
                "dnnl-halves", "dnnl-residual", "dnnl-optimal"}
    for name in required & results.keys():
        validate(results[name]["hidden_equal"] and not results[name]["flips"],
                 f"unexpected difference for {name}")
    if "dnnl" in results:
        validate(results["raw"]["hidden_sha256"] == results["dnnl"]["hidden_sha256"],
                 "the selected oneDNN backend does not reproduce the controlled AVX2 path")
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("fetch", "capture", "prepare", "evaluate", "all"))
    parser.add_argument("--cache", type=Path, default=ROOT/".work/avx2/cache")
    parser.add_argument("--output", type=Path, default=ROOT/".work/avx2/run")
    parser.add_argument("--offline", action="store_true", help="check cache only, no network")
    parser.add_argument("--matching", action="store_true", help="generate both checked row plans")
    parser.add_argument("--exact-head", action="store_true",
                        help="store 606 MB hidden states and check all 6160 decisions with Lean")
    parser.add_argument("--comparators", action="store_true", help="FP32 and other publisher exports")
    parser.add_argument("--optimized", action="store_true", help="also enable full ORT optimizations")
    parser.add_argument("--openvino", action="store_true", help="also compile the four standard graphs")
    parser.add_argument("--onednn-prefix", type=Path, help="enable AVX2 oneDNN kernels when preparing")
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--cxx", default="g++")
    args = parser.parse_args()
    if args.threads <= 0:
        parser.error("--threads must be positive")
    args.cache = args.cache.resolve()
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    groups = {"workload"}
    if args.action in {"fetch", "prepare", "all"}:
        groups.add("build")
    if args.comparators:
        groups.add("comparators")
    pins = fetch(args.cache, groups, offline=args.offline)
    print(f"Verified {len(pins)} pinned inputs", flush=True)
    if args.action in {"capture", "prepare", "all"}:
        print(capture(args.cache, args.output, args.threads), flush=True)
    if args.action in {"prepare", "all"}:
        prepare(args)
    if args.action in {"evaluate", "all"}:
        if args.exact_head:
            subprocess.run(["lake", "--wfail", "build", "qpool"], cwd=ROOT, check=True)
        evaluate(args)


if __name__ == "__main__":
    main()
