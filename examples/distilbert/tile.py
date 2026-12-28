#!/usr/bin/env python3
"""Show why a signed residual that was safe before compaction can saturate after Gather."""
import argparse
from hashlib import sha256
from pathlib import Path
import shutil
import subprocess

from run import WORK, build_lean
from sst2 import BATCH, HERE, LENGTH, ROOT, acquire, digest, inputs, validate, write_json
from proof import check_module
import numpy as np
import onnx
import onnxruntime as ort
import onnxruntime.capi.onnxruntime_pybind11_state as runtime
from onnx import helper as h, numpy_helper as nh, TensorProto as T

from compact import PREFIX, export, hazard, unpack
from deploy import check_cpu, check_trace, launch
from graphs import checked
from inference import session
from pair import CHANNEL, EVENTS, SITE, intervention

WIDTH = 16
GROUP, COL = divmod(CHANNEL, WIDTH)
ZERO = 240


def rows(cache, out):
    x, _ = inputs(cache)
    body, _ = intervention(out)
    runner = session(body, 4)
    result = []
    for source, _, token in EVENTS.values():
        start = source - source % BATCH
        data = {k: v[start:start+BATCH] for k, v in x.items()}
        data["control"] = np.zeros((BATCH, LENGTH, 1), "i4")
        _, a, z, _, _, _ = runner.run(None, data)
        validate(int(z) == ZERO, "unexpected activation zero point")
        result.append(a[source % BATCH, token])
    return np.tile(np.stack(result), (8, 1))


def matrices(out):
    path = out / "repair/compact.onnx"
    body, _ = export(out / "full.onnx", "compact")
    validate(body == path.read_bytes(), "compact export changed")
    original = onnx.load(out / "full.onnx")
    signed = onnx.load_model_from_string(body)
    name = original.graph.node[SITE].input[1]
    t = {n.name: nh.to_array(n) for n in signed.graph.initializer}
    cols = slice(GROUP*WIDTH, (GROUP+1)*WIDTH)
    w = nh.to_array(next(n for n in original.graph.initializer if n.name == name))[:, cols]
    base = t[name][:, cols]
    idx = t[f"{PREFIX}{SITE}_idx"][GROUP]
    side = t[f"{PREFIX}{SITE}_d"][GROUP]
    delta = unpack(768, WIDTH, idx[None, :], side[None, :, :])
    validate(np.array_equal(base.astype("i4") + delta, w), "wrong Gather or base coefficients")
    naive = np.flatnonzero(delta.any(1)).astype("<i4")
    naive = np.pad(naive, (0, -len(naive) % 4))
    unsafe = delta[naive]
    hits = np.argwhere(hazard(unsafe))
    validate(hits.shape == (1, 2) and int(hits[0, 1]) == COL, "unexpected adjacency count")
    j = 2*int(hits[0, 0])
    validate(naive[j:j+2].tolist() == [699, 703], "unexpected first unsafe indices")
    return w, base, (naive, unsafe), (idx, side)


def graph(base, naive, guarded):
    """Cut a real 16-column tile. A single shared base dot and two ways to gather its residuals."""
    def t(name, data):
        return nh.from_array(np.asarray(data), name)

    tensors = [t("base", base), t("z", np.uint8(ZERO)), t("bzero", np.int8(0))]
    nodes = [h.make_node("MatMulInteger", ["activation", "base", "z", "bzero"], ["common"])]
    outputs = []
    for key, (idx, side) in (("naive", naive), ("guarded", guarded)):
        tensors.extend([t(key+"Rows", idx), t(key+"B", side)])
        nodes.extend([
            h.make_node("Gather", ["activation", key+"Rows"], [key+"A"], axis=1),
            h.make_node("MatMulInteger", [key+"A", key+"B", "z", "bzero"], [key+"D"]),
            h.make_node("Add", ["common", key+"D"], [key]),
        ])
        outputs.append(h.make_tensor_value_info(key, T.INT32, [16, WIDTH]))
    value = h.make_tensor_value_info("activation", T.UINT8, [16, 768])
    g = h.make_graph(nodes, "compact-signed-column", [value], outputs, tensors)
    m = h.make_model(g, opset_imports=[h.make_opsetid("", 11)], ir_version=9)
    onnx.checker.check_model(m, full_check=True)
    return m.SerializeToString(deterministic=True)


def direct(a, b):
    raw = a.astype("i4")[:, :, None] * b
    pairs = raw[:, ::2] + raw[:, 1::2]
    return pairs.clip(-32768, 32767).sum(1, dtype="i4") - ZERO*b.sum(0, dtype="i4")


def measure(cache, out, dest, qemu=None, dynamic=False):
    dest.mkdir(parents=True, exist_ok=True)
    checked(cache, out)
    a = rows(cache, out)
    w, base, naive, guarded = matrices(out)
    body = graph(base, naive, guarded)
    expected = (a.astype("i4") - ZERO) @ w.astype("i4")
    common = direct(a, base)
    avx = np.stack([common + direct(a[:, indices], weights)
                    for indices, weights in (naive, guarded)])
    validate(avx[1].tobytes() == expected.tobytes(), "guarded tile drift")
    validate((avx[0, :2, COL] - expected[:2, COL]).tolist() == [-3141, -2873],
             "unexpected second saturation")
    native = np.stack(session(body, 4).run(None, {"activation": a}))
    validate(native.tobytes() == np.stack([expected, expected]).tobytes(),
             "use a native widening host to contrast both paths")
    report = dict(projection=SITE, column=CHANNEL, base_zero=ZERO,
                  ort_version=ort.__version__, ort_extension_sha256=digest(Path(runtime.__file__)),
                  activation_sha256=[sha256(x.tobytes()).hexdigest() for x in a[:2]],
                  compact_sha256=digest(out / "repair/compact.onnx"),
                  tile_sha256=sha256(body).hexdigest(), native_sha256=sha256(native.tobytes()).hexdigest(),
                  exact=expected[:2, COL].tolist(), naive_avx2=avx[0, :2, COL].tolist(),
                  guarded_avx2=avx[1, :2, COL].tolist())
    if qemu:
        exe = Path(shutil.which(qemu) or qemu).resolve(strict=True)
        model, data, output = dest / "tile.onnx", dest / "inputs.npz", dest / "tile.i32"
        trace = dest / "tile.asm"
        model.write_bytes(body)
        np.savez(data, activation=a)
        cpu = check_cpu(exe, dest)
        launch([exe, "-cpu", "Haswell-v2"], [HERE / "worker.py", model, data, output, "--tile"],
               trace=trace, dynamic=dynamic)
        check_trace(trace, {"U8S8"}, dynamic=dynamic)
        validate(output.read_bytes() == avx.tobytes(), "guest differs from pair oracle")
        report["guest"] = dict(cpu=cpu, qemu_sha256=digest(exe), output_sha256=digest(output),
                               translated=["U8S8"], entry_checked=dynamic,
                               version=subprocess.check_output([exe, "--version"],
                                                               text=True).splitlines()[0])
    return report, (a, w, base, naive, guarded)


def certificate(dest, arrays, nanoda):
    a, w, base, (bad_index, bad), (good_index, good) = arrays

    def literal(x):
        return f"0x{int.from_bytes(x.tobytes(), 'little'):x}"

    source = (HERE / "Compact.lean").read_text(encoding="utf-8") + f"""
namespace SST2.Compact.Capture
open Quantization.Linear.Radix
set_option maxRecDepth 16384
set_option maxHeartbeats 20000000
def src := column 384 id {literal(w[:, COL])}
def physicalBase := column 384 id {literal(base[:, COL])}
def naive := column {len(bad_index)//2} (digit {literal(bad_index)}) {literal(bad[:, COL])}
def guarded := column {len(good_index)//2} (digit {literal(good_index)}) {literal(good[:, COL])}
def first := {literal(a[0])}
def second := {literal(a[1])}

theorem checked :
    src.map Item.base = physicalBase ∧
    Addressable 768 naive ∧ Addressable 768 guarded ∧
    Certified src guarded ∧ BadPacking src naive ∧
    Example src naive first 35908 2603 (-538) ∧
    Example src naive second 35640 (-4092) (-6965) :=
  ⟨by decide +kernel, by decide +kernel, by decide +kernel,
   certify (by decide +kernel) (by decide +kernel), by decide +kernel,
   by decide +kernel, by decide +kernel⟩

#print axioms checked
end SST2.Compact.Capture
"""
    return check_module(dest, "TileCapture", "SST2.Compact.Capture.checked",
                        source.encode(), nanoda=nanoda)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=WORK / "cache")
    parser.add_argument("--out", type=Path, default=WORK / "run")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--nanoda", action="store_true")
    parser.add_argument("--qemu", type=Path, help="also run the real AVX2 ORT kernel under Haswell-v2")
    parser.add_argument("--exec-trace", action="store_true", help="also require the GEMM block entry")
    args = parser.parse_args()
    if args.exec_trace and not args.qemu:
        parser.error("--exec-trace requires --qemu")
    cache, out = args.cache.resolve(), args.out.resolve()
    acquire(cache, offline=args.offline)
    build_lean()
    subprocess.run(["lake", "--wfail", "build", "Quantization.Pair.Repair"], cwd=ROOT, check=True)
    dest = out / "tile"
    report, arrays = measure(cache, out, dest, args.qemu, args.exec_trace)
    report["proof"] = certificate(dest, arrays, args.nanoda)
    write_json(dest / "capture.json", report)
    print("Exact", report["exact"], "naive AVX2", report["naive_avx2"],
          "guarded AVX2", report["guarded_avx2"])


if __name__ == "__main__":
    main()
