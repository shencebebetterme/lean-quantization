"""Measured classifier outputs in canonical validation ID order."""
from collections import Counter
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import onnxruntime as ort

from sst2 import BATCH, LENGTH, MODEL, N, inputs, schedules, validate
from results import names


def session(model, threads, plugin=None, optimized=False):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
    opts.graph_optimization_level = (ort.GraphOptimizationLevel.ORT_ENABLE_ALL if optimized else
                                     ort.GraphOptimizationLevel.ORT_DISABLE_ALL)
    if plugin is not None:
        opts.register_custom_ops_library(str(plugin.resolve()))
    return ort.InferenceSession(model if isinstance(model, bytes) else str(model),
                                sess_options=opts, providers=["CPUExecutionProvider"])


def forward(run, x, groups):
    validate(groups.ndim == 2 and np.array_equal(np.sort(groups.ravel()), np.arange(N)),
             "batch plan must cover each ID exactly once")
    scores = np.empty((N, 2), dtype="<f4")
    for ids in groups:
        result, = run.run(None, {k: v[ids] for k, v in x.items()})
        validate(result.shape == (len(ids), 2) and result.dtype == np.float32 and
                 np.isfinite(result).all(), "unexpected binary logits")
        scores[ids] = result
    return scores


def classify(name, cache, out, x, groups, threads):
    key = name.removeprefix("optimized-")
    key = "full-raw" if key == "raw" else key
    graph = cache / MODEL if key == "fp32" else out / f"{key}.onnx"
    plugin = out / "kernel.so" if key.endswith("-raw") or key in ("split", "dnnl") else None
    runtime = session(graph, threads, plugin, optimized=name.startswith("optimized-"))
    return forward(runtime, x, groups)


def check_trace(text, isa):
    """Demand the selected oneDNN implementation for *every* expected shape and call."""
    records = [line.split(",") for line in text.splitlines()]
    header = [r for r in records if len(r) >= 5 and r[:4] == ["onednn_verbose", "v1", "info", "cpu"]
              and r[4].startswith("isa:")]
    avx = isa == "AVX2"
    expected = "gemm:jit" if avx else "brg_matmul:avx512_core_vnni"
    validate(len(header) == 1 and (("AVX2" if avx else "DL Boost") in header[0][4]),
             "oneDNN did not honor the requested ISA")
    calls = Counter()
    for fields in records:
        if fields[:6] != ["onednn_verbose", "v1", "primitive", "exec", "cpu", "matmul"]:
            continue
        validate(len(fields) == 13 and fields[6] == expected
                 and fields[8] == "src:u8::blocked:ab::f0 wei:s8::blocked:ab::f0 dst:s32::blocked:ab::f0"
                 and "attr-zero-points:src0:0:s32" in fields[9], "unexpected oneDNN invocation")
        calls[fields[11]] += 1
    batches = N // BATCH
    rows = BATCH * LENGTH
    validate(calls == {f"{rows}x768:768x768": 24*batches, f"{rows}x768:768x3072": 6*batches,
                       f"{rows}x3072:3072x768": 6*batches, f"{BATCH}x768:768x768": batches,
                       f"{BATCH}x768:768x16": batches}, "missing or extra oneDNN matmuls")
    version = [r[3].split(" (")[0] for r in records if len(r) >= 4 and
               r[:3] == ["onednn_verbose", "v1", "info"] and r[3].startswith("oneDNN v")]
    validate(version == ["oneDNN v3.15.0"], "unexpected oneDNN version")
    return dict(cap=isa, version=version[0], cpu=header[0][4], implementation=expected, shapes=dict(calls),
                executions=sum(calls.values()))


def isolated(cache, out, threads, isa):
    """oneDNN caches dispatch. Run each cap in its own process."""
    plugin = out / "kernel.so"
    validate(plugin.is_file(), "missing custom op")
    path = out / f"dispatch-{isa}.f32"
    env = dict(os.environ, ONEDNN_VERBOSE="1", ONEDNN_MAX_CPU_ISA=isa)
    result = subprocess.run([sys.executable, Path(__file__).resolve(), cache, out,
                             str(threads), path], env=env, check=True,
                            stdout=subprocess.PIPE, text=True)
    (out / f"dispatch-{isa}.log").write_text(result.stdout, encoding="utf-8")
    return np.fromfile(path, "<f4").reshape(N, 2), check_trace(result.stdout, isa)


def measure(cache, out, info, threads):
    x, y = inputs(cache)
    scores, traces = {}, {}
    for schedule, groups in schedules().items():
        for name in names(schedule, info["build"]["with_onednn"]):
            if name.startswith("dnnl-"):
                cap = "AVX2" if name == "dnnl-avx2" else "AVX512_CORE_VNNI"
                logits, traces[name] = isolated(cache, out, threads, cap)
            else:
                logits = classify(name, cache, out, x, groups, threads)
            key = f"{schedule}/{name}"
            scores[key] = logits
            logits.tofile(out / f"{schedule}-{name}.f32")
            print(f"{key:30s} {(logits.argmax(1) == y).sum()}/{N}", flush=True)
    return x, y, scores, traces


if __name__ == "__main__":
    cache, out, threads, dest = sys.argv[1:]
    features, _ = inputs(Path(cache))
    classify("dnnl", Path(cache), Path(out), features, schedules()["ordered"],
             int(threads)).tofile(dest)
