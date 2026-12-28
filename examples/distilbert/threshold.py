#!/usr/bin/env python3
"""Reproduce a cross-CPU change by exchanging one binary32 word between two traces."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

from deploy import FEATURES, check_cpu, launch
from graphs import checked
from proof import check_module
from run import WORK
from sst2 import HERE, ROOT, acquire, digest, inputs, validate, write_json

import numpy as np
import onnx
from onnx import TensorProto as T, helper as h

CPUS = ("native", "guest")
POINT = (7, 23, 138)
BATCH = slice(248, 256)
LEAN = HERE / "Threshold.lean"


def fingerprint(a):
    return sha256(a.tobytes()).hexdigest()


def same(x, y):
    return x.shape == y.shape and x.dtype == y.dtype and x.tobytes() == y.tobytes()


def word(x):
    return f"0x{int(x.view('<u4')):08x}"


def instrument(snapshot, dest, *, replace):
    """These ORT-internal snapshots include runtime-specific schemas. Load only in this wheel."""
    m = onnx.load(snapshot)
    g = m.graph
    info = {v.name: v for v in onnx.shape_inference.infer_shapes(m).graph.value_info}
    counts = Counter(n.op_type for n in g.node)
    validate((counts["DynamicQuantizeMatMul"], counts["MatMulIntegerToFloat"]) == (20, 18)
             and g.node[28].op_type == "Softmax" and g.node[72].op_type == "Gelu",
             "unexpected optimization plan")
    keys = ["logits"]
    if replace:
        g.input.append(h.make_tensor_value_info("projected_input", T.FLOAT, [8, 64, 768]))
        g.node[36].input[0] = "projected_input"
        retained = [36, 72, 73]
    else:
        retained = [*range(37), 72, 73]
    for i in retained:
        for j, name in enumerate(g.node[i].output):
            validate(name in info, "missing inferred output type")
            g.output.append(info[name])
            keys.append(f"{i}.{j}")

    # Observe a standard DynamicQuantizeLinear next to each fused product.
    # Check every output of its unfused alternative on both CPUs.
    for i, k in ((36, 768), (73, 3072)):
        fused = g.node[i]
        a, w, bs, bz, bias = fused.input
        validate(fused.op_type == "DynamicQuantizeMatMul" and
                 (replace and i == 36 or a == g.node[i-1].output[0]), "unexpected dynamic inputs")
        q, s, z, y = names = [f"trace{i}_{x}" for x in ("q", "s", "z", "y")]
        g.node.append(h.make_node("DynamicQuantizeLinear", [a], [q, s, z]))
        g.node.append(h.make_node("MatMulIntegerToFloat", [q, w, s, bs, z, bz, bias],
                                  [y], domain="com.microsoft"))
        for name, kind, shape in zip(names, [T.UINT8, T.FLOAT, T.UINT8, T.FLOAT],
                                     [[8, 64, k], [], [], [8, 64, 768]], strict=True):
            g.output.append(h.make_tensor_value_info(name, kind, shape))
            keys.append(name)
    dest.write_bytes(m.SerializeToString(deterministic=True))
    return keys


def collect(path, keys):
    with np.load(path, allow_pickle=False) as data:
        validate(len(data) == len(keys), "missing probe values")
        arrays = {k: data[f"arr_{i}"] for i, k in enumerate(keys)}
    for i in (36, 73):
        validate(same(arrays[f"{i}.0"], arrays[f"trace{i}_y"]), "unfused control drifted")
    return arrays


def by_row(a, b):
    validate(a.shape == b.shape and a.dtype == b.dtype and a.shape[0] == 8,
             "unexpected tensor profile")
    return np.count_nonzero((a != b).reshape(8, -1), axis=1).tolist()


def observations(cpu, measured, other, swapped):
    other_cpu = "native" if cpu == "guest" else "guest"
    scores, target = measured["logits"], swapped["logits"]
    prefix = "trace36_"
    for k in ("q", "s", "z", "y"):
        validate(same(swapped[prefix+k], other[prefix+k]), "projection did not exchange")
    ids = np.flatnonzero(scores.argmax(1) != target.argmax(1)) + BATCH.start
    validate(ids.tolist() == [249], "expected exactly one changed decision")
    return dict(
        x=word(measured["35.0"][POINT]), scale=word(measured["trace36_s"]),
        zero=int(measured["trace36_z"]), code=int(measured["trace36_q"][POINT]),
        projection=fingerprint(measured["36.0"]), activation=fingerprint(measured["35.0"]),
        codes=fingerprint(measured["trace36_q"]), scale73=word(measured["trace73_s"]),
        scores=scores.view("<u4").tolist(), swapped=target.view("<u4").tolist(),
        swapped_projection=fingerprint(swapped["36.0"]), max73=word(measured["72.0"].max()),
        max73_id=BATCH.start + int(measured["72.0"].reshape(8, -1).max(1).argmax()),
        target_words_changed=int((scores.view("<u4") != target.view("<u4")).sum()),
        matches=other_cpu if same(other["logits"], target) else None)


def experiment(cache, out, qemu, work):
    checked(cache, out)
    x, _ = inputs(cache)
    validate(x["attention_mask"][BATCH][POINT[:2]] == 1, "unexpected source padding")
    tokenized = work / "batch.npz"
    np.savez(tokenized, **{k: v[BATCH] for k, v in x.items()})
    cpuid = check_cpu(qemu, work)
    validate(cpuid["native"]["avx512vnni"] == "1", "expected a native VNNI host")
    model = out / "recode.onnx"
    if not model.is_file():
        raise ValueError("run run.py prepare first")

    def run(stage, graph):
        for cpu in CPUS:
            (work / cpu).mkdir(exist_ok=True)
            guest = [qemu, "-cpu", "Haswell-v2"] if cpu == "guest" else []
            launch(guest, [HERE / "threshold_worker.py", stage, graph, tokenized, work / cpu])

    run("optimize", model)
    snapshot = work / "native/optimized.onnx"
    validate(snapshot.read_bytes() == (work / "guest/optimized.onnx").read_bytes(),
             "optimized graphs differ")
    probe = work / "observe.onnx"
    keys = instrument(snapshot, probe, replace=False)
    run("observe", probe)
    traces = {cpu: collect(work / cpu / "prefix.npz", keys) for cpu in CPUS}
    a, b = (traces[c] for c in CPUS)
    first = next(key for key in keys[1:] if not same(a[key], b[key]))
    validate(first == "28.0", "unexpected first divergent output")
    validate(np.argwhere(a["trace36_q"] != b["trace36_q"]).tolist() == [list(POINT)],
             "expected one different U8 code")
    for cpu in CPUS:
        local = work / cpu
        validate(same(np.load(local / "logits.npy"), traces[cpu]["logits"]),
                 "exposing intermediate outputs changed logits")
        act = traces[cpu]["35.0"]
        np.save(local / "original.npy", act)
        changed = act.copy()
        changed[POINT] = (a if cpu == "guest" else b)["35.0"][POINT]
        validate(np.count_nonzero(changed != act) == 1, "expected a single-word intervention")
        np.save(local / "swapped.npy", changed)

    surgery = work / "replace.onnx"
    tapped = instrument(snapshot, surgery, replace=True)
    run("replace", surgery)
    results = {}
    for cpu in CPUS:
        original = collect(work / cpu / "original.npz", tapped)
        validate(all(same(v, traces[cpu][k]) for k, v in original.items()), "identity control failed")
        changed = collect(work / cpu / "swapped.npz", tapped)
        results[cpu] = observations(cpu, traces[cpu], a if cpu == "guest" else b, changed)
    softmax = np.abs(a[first].astype("f8") - b[first])
    return dict(
        cpu=cpuid, qemu_sha256=digest(qemu), model_sha256=digest(model),
        optimized_sha256=digest(snapshot), probes_sha256=[digest(probe), digest(surgery)],
        first=first, identical_prefix=keys.index(first)-1,
        softmax_differences=int(np.count_nonzero(softmax)), softmax_max=float(softmax.max()),
        site=list(POINT), results=results,
        differing_values={k: by_row(a[k], b[k]) for k in
                          ("35.0", "trace36_q", "36.0", "72.0", "trace73_q", "73.0")})


def check(report):
    validate(report["cpu"]["guest"] == FEATURES and report["cpu"]["native"]["avx512vnni"] == "1",
             "unexpected CPU features")
    validate(report["first"] == "28.0" and report["identical_prefix"] == 30 and
             report["site"] == list(POINT) and report["softmax_differences"] == 16992 and
             report["softmax_max"] == 2**-22, "unexpected Softmax trace")
    a, b = [report["results"][k] for k in CPUS]
    validate((a["x"], b["x"], a["scale"], b["scale"], a["zero"], b["zero"], a["code"], b["code"])
             == ("0x3f4cd8a4", "0x3f4cd8a5", "0x3d187199", "0x3d187199", 96, 96, 117, 118),
             "wrong threshold inputs")
    validate(a["scores"][1] == [0xbe0a9174, 0x3e7f5bbe] and
             b["scores"][1] == [0x3eb06613, 0xbe887f75] and a["swapped"] == b["scores"],
             "wrong intervention logits")
    validate(a["matches"] == "guest" and b["matches"] is None and b["swapped"] != a["scores"],
             "wrong swapped batch")
    for source, other in ((a, b), (b, a)):
        validate(source["swapped_projection"] == other["projection"] and
                 source["projection"] != other["projection"], "wrong projection")
        before, after = [np.array(source[k], "<u4").view("<f4") for k in ("scores", "swapped")]
        validate(before.shape == after.shape == (8, 2) and np.isfinite([before, after]).all() and
                 source["target_words_changed"] == int((before.view("<u4") != after.view("<u4")).sum()) and
                 np.flatnonzero(before.argmax(1) != after.argmax(1)).tolist() == [1],
                 "wrong changed row")
    diffs = report["differing_values"]
    validate(diffs["trace36_q"] == [0]*7 + [1] and diffs["36.0"] == [0]*7 + [762] and
             diffs["72.0"][:7] == [0]*7 and a["max73_id"] == b["max73_id"] == 255 and
             (a["scale73"], b["scale73"]) == ("0x3e12ee8a", "0x3e123f04") and
             diffs["trace73_q"][1] == 360 and all(diffs["73.0"]), "wrong spread")


def proof_source(report):
    """Bind the measured threshold and all four batches directly to the proposition."""
    a, b = [report["results"][k] for k in CPUS]

    def rows(data):
        words = np.array(data, "<u4")
        return "[" + ", ".join(f"(0x{x:08x},0x{y:08x})" for x, y in words) + "]"

    params = " ".join([a["x"], b["x"], a["scale"], str(int(a["zero"])),
                       str(int(a["code"])), str(int(b["code"]))])
    batches = " ".join(rows(r[key]) for key in ("scores", "swapped") for r in (a, b))
    tail = f"""
namespace SST2.Threshold
theorem checked : Threshold {params} ∧
    Results {batches} :=
  ⟨arithmetic, by decide +kernel⟩
#print axioms checked
end SST2.Threshold
"""
    return LEAN.read_bytes() + tail.encode()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("measure", "replay"))
    parser.add_argument("--cache", type=Path, default=WORK / "cache")
    parser.add_argument("--out", type=Path, default=WORK / "run")
    parser.add_argument("--evidence", type=Path, default=HERE / "evidence/deploy/threshold.json")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--qemu", default="qemu-x86_64")
    parser.add_argument("--nanoda", action="store_true")
    args = parser.parse_args()
    dest = args.out.resolve() / "threshold"
    dest.mkdir(parents=True, exist_ok=True)
    subprocess.run(["lake", "--wfail", "build", "Quantization.Greedy", "Quantization.Rounding"],
                   cwd=ROOT, check=True)
    if args.action == "measure":
        cache = args.cache.resolve()
        acquire(cache, offline=args.offline)
        qemu = Path(shutil.which(args.qemu) or args.qemu).resolve(strict=True)
        with tempfile.TemporaryDirectory(dir=dest) as d:
            report = experiment(cache, args.out.resolve(), qemu, Path(d))
    else:
        report = json.loads(args.evidence.read_text(encoding="utf-8"))
    check(report)
    proof = check_module(dest, "Threshold", "SST2.Threshold.checked",
                         proof_source(report), nanoda=args.nanoda)
    if args.action == "measure":
        write_json(dest / "capture.json", dict(**report, proof=proof))
    else:
        validate(report["proof"]["proof_sha256"] == proof["proof_sha256"], "proof changed")
    print("Checked ID 255, position 23, channel 138 and the change in ID 249", flush=True)


if __name__ == "__main__":
    main()
