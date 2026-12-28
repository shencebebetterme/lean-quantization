"""Locate a one-ULP Softmax difference that changes a downstream U8×U8 dot."""

import argparse
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import onnx

from audit import check, expose
from verify import GRAPHS, HERE, check_cpu, run, sha256, validate_inputs


def capture(model, inputs, work, guest):
    layers = []
    for node in model.graph.node:
        if node.op_type != "Softmax":
            continue
        quant, = [q for q in model.graph.node
                  if q.op_type == "DynamicQuantizeLinear" and q.input[0] == node.output[0]]
        layers.append([node.input[0], node.output[0], *quant.output])
    check(len(layers) == 6, "expected six attention layers")
    target, = [n for n in model.graph.node if n.op_type == "MatMulInteger"
               and n.input[0] == layers[4][2]]
    names = sorted({v for layer in layers[:5] for v in layer} | set(target.input) | set(target.output))
    path = work / "drift.onnx"
    expose(model, names, path)
    cases = []
    for prefix, expected in [
        (guest, "f9302c609cd2d6f2b3b9aaa101099a6cd24320893b452f02f2c77720d2bba9dd"),
        ([], "a57ffb6a781aa913d5120beab92581b49251dff6ae274f5d3ebe58796369b4b0"),
    ]:
        taps, hidden = work / "drift.npz", work / "hidden.bin"
        run(prefix, path, inputs, hidden, taps=taps)
        check(sha256(hidden) == expected, "diagnostic graph changed batch 34 hidden states")
        with np.load(taps, allow_pickle=False) as archive:
            cases.append({k: archive[f"arr_{i}"] for i, k in enumerate(names)})
    return cases, layers, target


def compare(cases, layers, target):
    avx2, vnni = cases
    for layer, (logits, prob, quant, scale, zero) in enumerate(layers[:5]):
        for name in [logits, scale, zero]:
            check(avx2[name].tobytes() == vnni[name].tobytes(), f"input or scale changed at {name}")
        differences = np.argwhere(avx2[quant] != vnni[quant]).tolist()
        print("layer", layer, "Softmax differences", np.count_nonzero(avx2[prob] != vnni[prob]),
              "code differences", differences)
        check(differences == ([] if layer < 4 else [[1, 10, 14, 12]]), "unexpected U8 divergence")

    samples = json.loads(subprocess.check_output(
        ["lake", "env", "lean", "-DwarningAsError=true", "--run", HERE / "Softmax.lean"],
        cwd=HERE.parents[1], text=True))
    check(len(samples) == 2, "missing Lean samples")
    for name in target.input[1:]:
        np.testing.assert_array_equal(avx2[name], vnni[name], strict=True)
    check(np.count_nonzero(avx2[target.output[0]] != vnni[target.output[0]]) == 32,
          "unexpected number of changed attention cells")
    guest_y, host_y = (case[target.output[0]][1, 10, 14].astype(np.int64) for case in cases)
    delta = avx2[target.input[1]][1, 10, 12].astype(np.int64) - 132
    np.testing.assert_array_equal(host_y - guest_y, delta, strict=True)
    for values, sample in zip(cases, samples, strict=True):
        a, b, za, zb = [values[k] for k in target.input]
        y = values[target.output[0]]
        bits = int(values[layers[4][1]][1, 10, 14, 12].view(np.uint32))
        scale = int(values[layers[4][3]].view(np.uint32))
        observed = ([bits, scale, int(za), int(zb), int(y[1, 10, 14, 0])]
                    + a[1, 10, 14].tolist() + b[1, 10, :, 0].tolist()
                    + b[1, 10, 12].tolist())
        check(observed == sample, "runtime values differ from the Lean fixture")
        print(f"  {bits:#010x} / {scale:#010x}  code {a[1, 10, 14, 12]}  dot {y[1, 10, 14, 0]}")
    print("PASS  both 64-lane witnesses and all 32 output deltas match Lean")


def verify(args, work):
    guest = [args.qemu, "-cpu", "Haswell-v2"]
    check_cpu(work, guest, False)
    path = args.output / "recode.onnx"
    check(sha256(path) == GRAPHS["recode"], "unexpected U8×U8 graph")
    test = args.output / "test.npz"
    validate_inputs(test, 3080)
    inputs = work / "batch34.npz"
    with np.load(test, allow_pickle=False) as data:
        mask = data["attention_mask"]
        check(mask[545].tolist() == [1] * 22 + [0] * 42, "unexpected attention mask")
        np.savez(inputs, **{k: data[k][544:560] for k in data})
    compare(*capture(onnx.load(path), inputs, work, guest))
    if args.all:
        from cross import verify_all
        verify_all(args.output, guest, work)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="avx2 prepare directory")
    parser.add_argument("--qemu", default="qemu-x86_64")
    parser.add_argument("--all", action="store_true", help="replay every mismatch in full.py --custom")
    with tempfile.TemporaryDirectory(prefix="mlas-drift-") as tmp:
        verify(parser.parse_args(), Path(tmp))
