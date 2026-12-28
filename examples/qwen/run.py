#!/usr/bin/env python3
"""Prepare Qwen, check both channel orders and replay controlled CPU deployments."""
import argparse
import json
import os
from pathlib import Path
import subprocess

os.environ["ONEDNN_MAX_CPU_ISA"] = "AVX2"
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"


import decode
import layout
from assets import ROOT, build, digest, fetch, write_json
from guard import load, scan
from lower import rewrite, validate
from workload import environments

BASE = ["recode", "stock", "perm", "raw", "safe", "sparse"]
OPTIONAL = ["dnnl", "dnnl-safe"]
ABLATIONS = ["only167", "fix167", "only490", "fix490"]


def prepare(args):
    out = args.output
    model, source = load(args.cache/decode.MODEL)
    info = scan(model)
    layers = info.pop("layers")
    info["sites_at_risk"] = sum(bool(v["unsafe"]) for v in layers)
    validate((info["checked"], info["unsafe"]) == (168, 715), "unexpected export")
    print("Validating 168 signed projections.", flush=True)
    plan = layout.orders(model, args.regenerate)
    library = build(args.cache, out, args.onednn_prefix, args.cxx)
    paths = {"model_sha256": source, "plugin_sha256": digest(library),
             "scan": info, "variants": {}}
    jobs = [("perm", "none", "ort", plan), ("safe", "none", "raw", plan),
            ("raw", "none", "raw", None), ("recode", "recode", "ort", None),
            ("sparse", "none", "sparse", None)]
    if args.onednn_prefix:
        jobs.extend([("dnnl", "none", "dnnl", None), ("dnnl-safe", "none", "dnnl", plan)])

    for key, transform, engine, order in jobs:
        graph = rewrite(model, transform, engine, order, share_orders=True)
        path = out/f"{key}.onnx"
        path.write_bytes(graph.SerializeToString(deterministic=True))
        paths["variants"][key] = dict(transform=transform, engine=engine, ordered=order is not None,
                                      nodes=len(graph.graph.node), sha256=digest(path),
                                      bytes=path.stat().st_size)
        print(key, paths["variants"][key]["sha256"], flush=True)
        del graph
    result = layout.check(model, out/"perm.onnx", out, plan)
    for t in result["tables"]:
        print(f"K={t['k']} risk {t['initial']} -> {t['remaining']} | "
              f"moved {t['moved']} | bound {t['lower_bound']}", flush=True)
    write_json(out/"models.json", paths)


def prepared(args):
    out = args.output
    recorded = json.loads((out/"models.json").read_text())
    validate(recorded["model_sha256"] == digest(args.cache/decode.MODEL), "source changed")
    validate(recorded["plugin_sha256"] == digest(out/"kernel.so"), "plugin changed")
    variants = recorded["variants"]
    validate(set(variants) | {"stock"} in [set(BASE), set(BASE+OPTIONAL)], "unknown variants")
    for key, spec in variants.items():
        validate(spec["sha256"] == digest(out/f"{key}.onnx"), f"prepared graph changed at {key}")
    return BASE + (OPTIONAL if "dnnl" in variants else [])


def evaluate(args, names, what):
    if args.modes:
        validate(set(args.modes) <= set(names), "requested mode has not been prepared")
        names = args.modes
    for key in names:
        if what == "generate":
            decode.run_generation(args.cache, args.output, key, args.threads, args.prompts,
                                  check_all=args.check_all)
        else:
            decode.run_wiki(args.cache, args.output, key, args.threads, limit=args.wiki_blocks)
    write_json(args.output/f"{what}-system.json", dict(**environments(), threads=args.threads))

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["fetch", "prepare", "generate", "wiki", "wiki-check", "diagnose",
                                            "ablate", "all"])
    parser.add_argument("--cache", type=Path, default=ROOT/".work/avx2/cache")
    parser.add_argument("--output", type=Path, default=ROOT/".work/qwen")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--regenerate", action="store_true", help="re-solve both assignments")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--prompts", type=int, default=1, help="1 to 128, including the fixed prompt")
    parser.add_argument("--modes", nargs="+", choices=BASE+OPTIONAL+ABLATIONS)
    parser.add_argument("--check-all", action="store_true", help="Lean greedy replay for every prompt")
    parser.add_argument("--wiki-blocks", type=int, help="stop after N WikiText blocks (default all)")
    parser.add_argument("--tmp", type=Path, help="temporary directory for the 78 MB logit buffer")
    parser.add_argument("--workers", type=int, default=1, help="concurrent single-event trials")
    parser.add_argument("--onednn-prefix", type=Path, help="also build capped AVX2 oneDNN modes")
    parser.add_argument("--cxx", default="g++")
    args = parser.parse_args()
    if not (1 <= args.prompts <= 128 and args.threads > 0 and args.workers > 0):
        parser.error("set positive threads and workers and 1 to 128 prompts")
    if args.wiki_blocks is not None and args.wiki_blocks <= 0:
        parser.error("use a positive --wiki-blocks or omit for the complete split")
    if args.modes and args.action not in {"generate", "wiki", "wiki-check", "ablate"}:
        parser.error("--modes only applies to generate, wiki, wiki-check and ablate")
    args.cache = args.cache.resolve()
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    action = args.action

    groups = {"qwen05", "build"}
    if action in {"fetch", "wiki", "wiki-check", "all"}:
        groups.add("wiki")
    pins = fetch(args.cache, groups, offline=args.offline, extra=[decode.TEST])
    print("Verified", len(pins), "pinned inputs", flush=True)
    if action == "fetch":
        return
    subprocess.run(["lake", "--wfail", "build", "qorder", "qgreedy"], check=True, cwd=ROOT)
    if action in {"prepare", "all"}:
        prepare(args)
    if action == "prepare":
        return
    names = prepared(args)
    if action in {"generate", "all"}:
        evaluate(args, names, "generate")
    if action in {"diagnose", "all"}:
        import isolate
        isolate.diagnose(args.cache, args.output, args.threads, args.workers)
    if action in {"ablate", "all"}:
        import isolate
        isolate.ablate(args.output)
        evaluate(args, ABLATIONS, "generate")
    if action in {"wiki", "all"}:
        evaluate(args, [k for k in names if k != "sparse"] if not args.modes else names, "wiki")
    if action == "wiki-check":
        for key in args.modes or ["recode", "raw", "safe"]:
            validate(key in names, "requested mode has not been prepared")
            decode.replay_wiki(args.cache, args.output, key, args.threads, tmp=args.tmp)


if __name__ == "__main__":
    main()
