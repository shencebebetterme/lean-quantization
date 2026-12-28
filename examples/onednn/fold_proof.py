"""Check the shared row layout and the additional producer-column permutations."""

from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import onnx

from certificate import ROOT, kernel_check
from fold import plan, restore_standard_ops, validate, verify

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "qwen"))
from assets import digest
from decode import MODEL
from layout import check, orders

SOURCE = Path(__file__).with_name("Fold.lean")


def producers(model, names, dest):
    by_output = {x: n for n in model.graph.node for x in n.output}
    values = {t.name: t for t in model.graph.initializer}
    with dest.open("wb") as file:
        for name in names:
            w = onnx.numpy_helper.to_array(values[by_output[name].input[1]])
            validate(w.shape == (896, 4864) and w.dtype == np.int8, "unexpected producer")
            w.tofile(file)


def prove(cache, out):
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
        validate(len(set(names)) == len(names) == 48, "wrong set of producers")
        order, = (onnx.numpy_helper.to_array(t) for t in base.graph.initializer if t.name == blocks[0].table)
        a, b, table = (work / f for f in ("before.s8", "after.s8", "order.txt"))
        producers(base, names, a)
        producers(target, names, b)
        del target
        table.write_text(f"{48*896} 4864\n" + " ".join(map(str, order)) + "\n", encoding="ascii")
        result = json.loads(subprocess.check_output([binary, a, b, table], text=True))
        validate(result == dict(accepted=True, rows=48*896, width=4864, bytes=48*896*4864),
                 "producer byte verifier failed")
        report["columns"] = dict(**result, original_sha256=digest(a), folded_sha256=digest(b),
                                 table_sha256=sha256(order.astype("<i8").tobytes()).hexdigest())

        # The first channel of the last row was never moved. Its original
        # value must still be checked, even though it needs no permutation.
        reject = (result["rows"] - 1) * result["width"]
        with b.open("r+b") as file:
            file.seek(reject)
            value = file.read(1)
            file.seek(reject)
            file.write(bytes([value[0] ^ 1]))
        test = subprocess.run([binary, a, b, table], capture_output=True, text=True)
        validate(test.returncode == 1 and json.loads(test.stdout) == {"accepted": False},
                 "checker missed a changed byte")
        report["columns"]["rejected_flip_offset"] = reject

        path = out / "explicit.onnx"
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
