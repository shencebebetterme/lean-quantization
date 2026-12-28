"""Check the shared row layout and the additional producer-column permutations."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from shutil import copyfile
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import onnx

from certificate import ROOT, kernel_check
from fold import plan, restore_standard_ops, validate, verify

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "qwen"))
from assets import PINS, digest, fetch
from layout import check, orders, rewrite

# Verifying an existing artifact requires neither a runtime session nor a tokenizer.
MODEL, = (p for p, spec in PINS.items() if spec["group"] == "qwen05" and p.endswith(".onnx"))

SOURCE = Path(__file__).with_name("Fold.lean")


def producers(model, names, dest, shape):
    by_output = {x: n for n in model.graph.node for x in n.output}
    values = {t.name: t for t in model.graph.initializer}
    with dest.open("wb") as file:
        for name in names:
            w = onnx.numpy_helper.to_array(values[by_output[name].input[1]])
            validate(w.shape == shape and w.dtype == np.int8, "unexpected producer")
            w.tofile(file)


def columns(out, *, layers, hidden, width):
    subprocess.run(["lake", "--wfail", "build", "qorder"], cwd=ROOT, check=True)
    lib = subprocess.check_output(["lake", "--wfail", "query", "Quantization:static"],
                                  cwd=ROOT, text=True).strip()
    roots = [f"OneDNN.Fold.{x}" for x in
             ("columns_spec", "safe", "projected", "pointwise", "flattened", "quantized", "direct", "fused")]
    report = kernel_check(SOURCE.read_text(), roots, None, "SwiGLU producer layouts")
    with TemporaryDirectory(dir=out) as tmp:
        work = Path(tmp).resolve()
        c_file, binary = work / "Fold.c", work / "qfold"
        for cmd in (["lean", "-DwarningAsError=true", "-c", c_file, SOURCE],
                    ["leanc", "-O3", c_file, lib, "-o", binary]):
            subprocess.run(["lake", "env", *cmd], cwd=ROOT, check=True)
        base, target = (onnx.load(out / f"{name}.onnx") for name in ("explicit", "folded"))
        verify(base, target)
        blocks = plan(base.graph)
        names = [name for block in blocks for name in (block.gate, block.up)]
        validate(len(set(names)) == len(names) == 2*layers, "wrong set of producers")
        order, = (onnx.numpy_helper.to_array(t) for t in base.graph.initializer if t.name == blocks[0].table)
        a, b, table = (work / f for f in ("before.s8", "after.s8", "order.txt"))
        producers(base, names, a, (hidden, width))
        producers(target, names, b, (hidden, width))
        del base, target
        rows = 2*layers*hidden
        table.write_text(f"{rows} {width}\n" + " ".join(map(str, order)) + "\n", encoding="ascii")
        result = json.loads(subprocess.check_output([binary, a, b, table], text=True))
        validate(result == dict(accepted=True, rows=rows, width=width, bytes=rows*width),
                 "producer byte verifier failed")
        report["columns"] = dict(**result, original_sha256=digest(a), folded_sha256=digest(b),
                                 table_sha256=sha256(order.astype("<i8").tobytes()).hexdigest())

        # Prefer an unmoved channel. A channel left in place still needs verification.
        unchanged = np.flatnonzero(order == np.arange(width))
        reject = (rows - 1) * width + (int(unchanged[0]) if len(unchanged) else 0)
        with b.open("r+b") as file:
            file.seek(reject)
            value = file.read(1)
            file.seek(reject)
            file.write(bytes([value[0] ^ 1]))
        test = subprocess.run([binary, a, b, table], capture_output=True, text=True)
        validate(test.returncode == 1 and json.loads(test.stdout) == {"accepted": False},
                 "checker missed a changed byte")
        report["columns"]["rejected_flip_offset"] = reject

    return report


def prove(cache, out):
    report = columns(out, layers=24, hidden=896, width=4864)
    with TemporaryDirectory(dir=out) as tmp:
        work = Path(tmp).resolve()
        path = out / "explicit.onnx"
        base = onnx.load(path)
        if len(base.opset_import) > 1:
            restore_standard_ops(base)
            path = work / "layout.onnx"
            onnx.save(base, path)
        del base
        source = onnx.load(cache / MODEL)
        layout = check(source, path, work, orders(source))
        for row in layout["tables"]:
            del row["indices"]
        report["rows"] = layout
        validate(next(t for t in layout["tables"] if t["k"] == 4864)["table_sha256"]
                 == report["columns"]["table_sha256"], "row and column orders differ")
    return report


def snapshot(candidate, path):
    """Keep the exact file being checked and avoid resolving any external tensor locations."""
    copyfile(candidate, path)
    target = onnx.load(path, load_external_data=False)
    validate(all(t.data_location != onnx.TensorProto.EXTERNAL and not t.external_data
                 for t in target.graph.initializer), "expected a self-contained folded export")
    return target


def audit(cache, candidate, engine, offline):
    inputs = fetch(cache, set(), extra=[MODEL], offline=offline)
    with TemporaryDirectory(prefix="lf-fold-") as tmp:
        out = Path(tmp)
        path = out / "folded.onnx"
        target = snapshot(candidate, path)
        source = onnx.load(cache / MODEL)
        base = rewrite(source, engine=engine, orders=orders(source), share_orders=True)
        del source
        graph = verify(base, target)
        del target
        onnx.save(base, out / "explicit.onnx")
        del base
        proof = prove(cache, out)
        return dict(accepted=True, engine=engine, source_sha256=inputs[MODEL],
                    candidate_sha256=digest(path), graph=graph, proof=proof)


def main():
    parser = argparse.ArgumentParser(description="Check a deployed Qwen folded graph against the pinned checkpoint")
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--engine", choices=("ort", "dnnl"), default="ort")
    parser.add_argument("--report", type=Path, help="write the verification record to a new file")
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    record = audit(args.cache, args.candidate, args.engine, args.offline)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        with args.report.open("x", encoding="utf-8") as file:
            json.dump(record, file, indent=2, sort_keys=True)
            file.write("\n")
    print("Verified", args.engine, record["candidate_sha256"])


if __name__ == "__main__":
    main()
