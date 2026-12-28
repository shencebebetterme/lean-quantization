"""Check the same producer-column transformation on Qwen3's ORT extension graph."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import onnx
import onnxruntime as ort
import pyarrow.parquet as pq
from tokenizers import Tokenizer

from check import require
from deploy import NAMES, dispatch, paired_times
from fold import fold, verify
from fold_proof import columns
from q3route import MLAS, PINS, SHAPES, SOURCE, route_dnnl
from guest import check_cpu, launch, verify as check_outputs
from portable import profile_graph
from assets import ROOT, build, digest, fetch, write_json
from decode import CAPITAL, WIKI, session
from qwen3 import encode
from qworker import QWEN3, empty

DEPLOY = ROOT / "examples/deploy"
LAYOUT = (QWEN3.layers, QWEN3.heads, QWEN3.width)


def prepare(args):
    cache, out = args.cache, args.output
    pins = json.loads((DEPLOY / "assets.json").read_text())
    fetch(cache, {"qwen3"}, pins=pins, offline=args.offline)
    source = cache / SOURCE
    require(digest(source) == PINS["graphs"]["stock"], "wrong Qwen3 checkpoint")
    subprocess.run(["lake", "--wfail", "build", "qorder", "qgreedy"], cwd=ROOT, check=True)
    # Use the deployment gate in a separate process to check the source and all four tables.
    candidate = out / "perm"
    plan = DEPLOY / "plans/qwen3.json"
    run = subprocess.run([sys.executable, DEPLOY / "check.py", "repair", source, "--require-all",
                          "--ort-extensions", "--candidate", candidate, "--method", "order",
                          "--plan", plan], check=True, stdout=subprocess.PIPE, text=True)
    audit = json.loads(run.stdout)
    (candidate / "report.json").rename(out / "layout.json")
    explicit = out / "explicit.onnx"
    (candidate / "model.onnx").rename(explicit)
    candidate.rmdir()
    require(audit["checked"] == 196 and audit["activation_groups"] == 112
            and audit["candidate"]["model.onnx"]["sha256"] == digest(explicit) == PINS["graphs"]["perm"],
            "unexpected signed layout")
    target = out / "folded.onnx"

    def ort_profile(model):
        # The source already uses ORT's opset-14 SimplifiedLayerNormalization and GQA kernels.
        onnx.save(model, target)
        runtime = session(target, 1)
        require(len(runtime.get_outputs()) == 57, "expected logits and all cache buffers")

    base = onnx.load(explicit)
    folded = fold(base, check_model=ort_profile)
    graph = verify(base, folded)
    del base, folded
    require(graph["layout_gathers"] == [112, 84] and graph["blocks"] == 28, "wrong set of gathers")
    graph.update(checkpoint_sha256=digest(source), explicit_sha256=digest(explicit),
                 folded_sha256=digest(target), plan_sha256=digest(plan))
    proof = columns(out, layers=28, hidden=1024, width=3072)
    tables = audit["proof"]["tables"]
    down, = (t for t in tables if t["k"] == 3072)
    require(down["table"] == graph["order_sha256"] == proof["columns"]["table_sha256"]
            and len(down["sites"]) == 28, "producer columns and down-projection rows differ")
    require(len(tables) == 4 and all(t["accepted"] and t["remaining"] == 0 for t in tables)
            and sum(t["n"]*t["k"] for t in tables) == 440401920, "bad row coverage")
    proof["rows"] = [dict(t, sites=len(t["sites"])) for t in tables]
    return dict(onnx=onnx.__version__, onnxruntime=ort.__version__, graph=graph, proof=proof)


def inputs(cache, offline):
    fetch(cache, set(), extra=[WIKI], offline=offline)
    for name, expected in PINS["assets"].items():
        require(digest(cache / name) == expected, f"unexpected input {name}")
    tok = Tokenizer.from_file(str((cache / SOURCE).parents[1] / "tokenizer.json"))
    question = encode(tok, CAPITAL)
    text = "\n\n".join(pq.read_table(cache / WIKI, columns=["text"])["text"].to_pylist())
    ids = tok.encode(text, add_special_tokens=False).ids[:129]
    require(question == PINS["prompt"] and sha256(np.asarray(ids, "<i8")).hexdigest()
            == PINS["wiki_ids_sha256"], "tokenized input changed")
    return dict(prompt=question, wiki=ids)


def feed(ids, past=None):
    past = empty(QWEN3) if past is None else past
    n = past[0].shape[2]
    x = dict(input_ids=np.array([ids], np.int64), attention_mask=np.ones((1, n + len(ids)), np.int64),
             position_ids=np.arange(n, n + len(ids), dtype=np.int64)[None, :])
    x.update({"past_key_values." + name: v for name, v in zip(QWEN3.names, past, strict=True)})
    return x


def optimized(cache, out, ids):
    report = {}
    for key in ("stock", *NAMES):
        path = cache / SOURCE if key == "stock" else out / (key + ".onnx")
        report[key], observed = profile_graph(path, out, key, ids, feed, QWEN3)
        if key == "stock":
            report["reference"] = observed
        require(observed == report["reference"], f"different {key} optimized outputs")
    return report


def plugin(args):
    out = args.output
    fetch(args.cache, {"build"}, offline=args.offline)
    build(args.cache, out, args.onednn_prefix)
    route = route_dnnl(out / "folded.onnx", out / "dnnl.onnx")
    return dict(route, build=json.loads((out / "build.json").read_text()))


def run_backend(out, prefix, key, *, optimized=False, cap=None):
    graph = out / ("dnnl.onnx" if cap else "folded.onnx")
    with TemporaryDirectory(dir=out) as tmp:
        folder = Path(tmp) / key
        cmd = [MLAS / "qworker.py", graph, out / "inputs.json", folder, "--family", "qwen3"]
        if optimized:
            cmd.append("--enable-all")
        if cap:
            env = {k: v for k, v in os.environ.items() if not k.startswith(("DNNL_", "ONEDNN_"))}
            env.update(ONEDNN_VERBOSE="1", OPENBLAS_NUM_THREADS="1")
            if cap == "avx2":
                env["ONEDNN_MAX_CPU_ISA"] = "AVX2"
            with (out / f"{key}.log").open("w") as f:
                subprocess.run([sys.executable, *cmd, "--library", out / "kernel.so"],
                               env=env, check=True, stdout=f)
        else:
            launch(prefix, cmd)
        result = check_outputs(folder, "perm" if prefix else "native-stock", controls=PINS)
        if cap:
            counts = Counter([len(PINS["prompt"]), 128] + [1]*(len(result["tokens"])-1))
            result["dispatch"] = dispatch((out / f"{key}.log").read_text(), cap,
                                          matrices=SHAPES, calls_by_rows=counts)
        return result


def run(args):
    out = args.output
    report = prepare(args)
    write_json(out / "fold.json", report)
    if args.export_only:
        return
    data = inputs(args.cache, args.offline)
    write_json(out / "inputs.json", data)
    ids = data["prompt"]
    report["optimizer"] = optimized(args.cache, out, ids)
    results = {}
    if args.onednn_prefix:
        report["plugin"] = plugin(args)
        for cap in ("avx2", "native"):
            name = "dnnl-" + cap
            results[name] = run_backend(out, [], name, cap=cap)
    for opt, name in ((False, "native"), (True, "native-optimized")):
        results[name] = run_backend(out, [], name, optimized=opt)
    if args.qemu:
        prefix = [args.qemu, "-cpu", "Haswell-v2"]
        check_cpu(out, prefix, False)
        report["guest"] = dict(flags=subprocess.check_output([*prefix, out / "cpu"], text=True).strip(),
                               qemu_sha256=digest(args.qemu))
        with ThreadPoolExecutor(2) as pool:
            tasks = {name: pool.submit(run_backend, out, prefix, name, optimized=opt) for opt, name
                     in ((False, "guest"), (True, "guest-optimized"))}
            results.update({name: task.result() for name, task in tasks.items()})
    report["backends"] = results
    report["cpu"] = next(s.partition(":")[2].strip() for s in Path("/proc/cpuinfo").read_text().splitlines()
                         if s.startswith("model name"))
    report["timings"] = paired_times(out, args.pairs, args.cpu, feed(ids), lambda past: feed([785], past),
                                     reference=report["optimizer"]["reference"], layout=LAYOUT)
    write_json(out / "q3fold.json", report)
    for phase in ("prefill", "decode"):
        print(phase, "paired changes in percent", report["timings"][phase]["paired_percentiles"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--offline", action="store_true")
    p.add_argument("--export-only", action="store_true", help="skip generation, profiling and timing")
    p.add_argument("--qemu", type=Path, help="also test a Haswell-v2 guest")
    p.add_argument("--onednn-prefix", type=Path, help="also test oneDNN with AVX2 and native VNNI")
    p.add_argument("--cpu", type=int, default=min(os.sched_getaffinity(0)))
    p.add_argument("--pairs", type=int, default=12)
    args = p.parse_args()
    if args.pairs < 4 or args.pairs % 4 or args.cpu not in os.sched_getaffinity(0):
        p.error("choose an available CPU and a positive multiple of four pairs")
    args.output.mkdir(parents=True, exist_ok=False)
    run(args)


if __name__ == "__main__":
    main()
