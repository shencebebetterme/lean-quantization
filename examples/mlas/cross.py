"""Recheck the first quantizer difference in every divergent MiniLM batch."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np

# SHA-256 over the 193 ordered binary SHA-256 digests of complete hidden tensors.
SEQUENCES = {
    "recode": "9c34849939a6672d694a8668ec88f0a35a6d559784d817235e78e782cdc2f982",
    "native-recode": "34531ad54710edb01098b098b6aba79544e6521351f480a88daabde09507e28b",
    "raw": "31943e47d9771cecaffe99a4ff40725a103bbbf0ce5b9a079e9bb3ed3d8cc83f",
    "native-raw": "94736ff260d409dd5501d30d2b6d5eb0d2890d59c84ba65b40d08361fea87b23",
}


def batches(out, key):
    report = json.loads((out / "mlas/evaluation.json").read_text(encoding="utf-8"))
    hashes = []
    for tag in (key, "native-" + key):
        if tag not in report["results"]:
            raise ValueError("run full.py --custom with the native comparison first")
        values = report["results"][tag]["batch_sha256"]
        digest = sha256(b"".join(bytes.fromhex(x) for x in values)).hexdigest()
        if len(values) != 193 or digest != SEQUENCES[tag]:
            raise ValueError(f"unexpected batch hashes for {tag}")
        hashes.append(values)
    return [i for i, (x, y) in enumerate(zip(*hashes, strict=True)) if x != y], hashes


def outputs(model, test, indices, library):
    from replay import session

    s = session(model, library)
    with np.load(test, allow_pickle=False) as data:
        arrays = dict(data)
    for i in indices:
        ix = np.minimum(np.arange(i * 16, i * 16 + 16), 3079)
        feed = {k: v[ix] for k, v in arrays.items()}
        yield i, feed["attention_mask"], s.run(None, feed)


def worker(model, test, out, indices, library=None):
    for i, _, values in outputs(model, test, indices, library):
        np.savez(out / f"{i}.npz", *values)
        print("diagnostic batch", i, flush=True)


def bits(x):
    return int(x.view("<u4"))


def first_difference(i, guest, native, mask):
    from audit import check

    def same(k):
        return guest[k].tobytes() == native[k].tobytes()

    # Three outputs per DynamicQuantizeLinear, eight quantizers per layer.
    first = next((k for k in range(144) if not same(k)), None)
    check(first is not None, "all dynamic quantizers agree in a selected batch")
    layer = first // 24
    q = 24 * layer + 12
    logits = 144 + 2 * layer
    check(first in (q, q + 1) and all(same(k) for k in range(144, logits + 1, 2)),
          "first difference did not follow Softmax on identical scores")
    check(same(q + 2) and not same(logits + 1), "zero point or Softmax comparison failed")
    changed = np.argwhere(guest[q] != native[q]).tolist()
    mode = ("both" if changed else "scale") if not same(q + 1) else "code"
    witnesses = []
    for case in (guest, native):
        code, scale, zero = case[q:q+3]
        probability = case[logits + 1]
        check(probability.shape == code.shape == (16, 12, 64, 64) and
              probability.dtype == scale.dtype == np.float32 and zero.dtype == code.dtype == np.uint8 and
              int(zero) == 0 and np.isfinite(probability).all() and probability.min() >= 0,
              "unexpected attention layout")
        check(np.float32(probability.max() / np.float32(255)) == scale, "unexpected U8 scale")
        np.testing.assert_array_equal(code, np.rint(probability / scale).clip(0, 255).astype(np.uint8))
        words = [bits(probability.max()), bits(scale)]
        for ix in changed:
            x = probability[tuple(ix)]
            words.extend([bits(x), bits(x / scale), int(code[tuple(ix)])])
        witnesses.append(words)
    valid = [bool(mask[r, t] and mask[r, k]) for r, _, t, k in changed]
    return dict(batch=i, layer=layer, mode=mode, changed=changed, unmasked=valid,
                scores_sha256=sha256(guest[logits]).hexdigest(), witnesses=witnesses)


def diagnose(out, work, key, guest):
    import onnx
    from audit import check, expose
    from verify import CONTROLS, GRAPHS, HERE, launch, sha256 as digest

    src, target = out / f"{key}.onnx", work / "diagnostic.onnx"
    check(digest(src) == (CONTROLS | GRAPHS)[key], f"unexpected {key} graph")
    model = onnx.load(src)
    dqs = [n for n in model.graph.node if n.op_type == "DynamicQuantizeLinear"]
    soft = [n for n in model.graph.node if n.op_type == "Softmax"]
    check(len(dqs) == 48 and len(soft) == 6 and
          all(dqs[8*j+4].input[0] == n.output[0] for j, n in enumerate(soft)),
          "unexpected quantizer order")
    names = [name for n in dqs for name in n.output] + [v for n in soft for v in (n.input[0], n.output[0])]
    check(len(names) == len(set(names)) == 156, "unexpected number of diagnostic outputs")
    expose(model, names, target)
    indices, (guest_hash, native_hash) = batches(out, key)
    test = out / "test.npz"
    cmd = [HERE / "cross.py", target, test, work, *indices]
    lib = None
    if key == "raw":
        lib = out / "kernel.so"
        build = json.loads((out / "build.json").read_text(encoding="utf-8"))
        check(digest(lib) == build["plugin_sha256"] and
              digest(HERE.parent / "avx2/kernel.cc") == build["source_sha256"],
              "control library differs from build manifest")
        cmd.extend(["--library", lib])
    launch(guest, list(map(str, cmd)))
    rows = []
    for i, mask, (hidden, *native) in outputs(target, test, indices, lib):
        with np.load(work / f"{i}.npz", allow_pickle=False) as archive:
            baseline, *values = (archive[f"arr_{j}"] for j in range(157))
        check(sha256(baseline).hexdigest() == guest_hash[i] and sha256(hidden).hexdigest() == native_hash[i],
              f"{key} diagnostic outputs changed hidden states in batch {i}")
        rows.append(first_difference(i, values, native, mask))
    print(key, dict(Counter(row["mode"] for row in rows)), flush=True)
    return rows


def verify_all(out, guest, work):
    from audit import check
    from verify import HERE

    report = {}
    for key in ("recode", "raw"):
        with tempfile.TemporaryDirectory(prefix=key, dir=work) as tmp:
            report[key] = diagnose(out, Path(tmp), key, guest)
    cases = [v for rows in report.values() for row in rows for v in row["witnesses"]]
    expected = json.loads(subprocess.check_output(
        ["lake", "env", "lean", "-DwarningAsError=true", "--run", HERE / "Boundaries.lean"],
        cwd=HERE.parents[1], text=True))
    check(cases == expected, "observed divisions or codes differ from Lean")
    (out / "mlas/drift.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("PASS  33 batch comparisons, 66 scales and 56 changed-code observations")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Guest worker for drift.py --all")
    parser.add_argument("model", type=Path)
    parser.add_argument("test", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("indices", type=int, nargs="+")
    parser.add_argument("--library", type=Path)
    worker(**vars(parser.parse_args()))
