"""Isolate one Qwen projection and audit every captured signed integer dot."""

import filecmp
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import onnx
from onnx import helper, numpy_helper

from audit import check, dynamic_names, matmuls, saturation
from projection import capture, certify
from qworker import LAYOUTS, QWEN25, QWEN3
from verify import HERE, launch, sha256

ROOT = HERE.parents[1]
TARGET = "/model/layers.3/mlp/down_proj/MatMul_quant"
COUNTS = {
    QWEN25: {"stock": [12469248, 536, 176], "perm": [10036224, 0, 0]},
    QWEN3: {"stock": [8945664, 472, 403], "perm": [8945664, 0, 0]},
}


def projection(model):
    (index, node), = [(i, n) for i, n in enumerate(model.graph.node) if n.name == TARGET]
    w, = [t for t in model.graph.initializer if t.name == node.input[1]]
    check(node.op_type == "MatMulInteger" and list(w.dims) == [4864, 896], "unexpected down projection")
    check(sum(k == w.name for n in model.graph.node for k in n.input) == 1, "weight is shared")
    return index, node, w


def local_graphs(stock, perm, work):
    """Apply the adjacent swap alone, and restore just that projection to its original order."""
    model = onnx.load(stock)
    index, node, w = projection(model)
    activation = node.input[0]
    original = numpy_helper.to_array(w).copy()
    order = np.arange(4864, dtype="<i8")
    order[2247], order[2248] = 2248, 2247
    w.CopyFrom(numpy_helper.from_array(original[order], name=w.name))
    model.graph.initializer.append(numpy_helper.from_array(order, name="local.order"))
    gather = helper.make_node("Gather", [activation, "local.order"], ["local.input"],
                              axis=-1, name="local.gather")
    node.input[0] = "local.input"
    model.graph.node.insert(index, gather)
    adjacent = work / "adjacent.onnx"
    onnx.save(model, adjacent)
    del model, node, w
    onnx.checker.check_model(str(adjacent))

    # Read both the emitted matrix and the actual Gather indices back from ONNX.
    model = onnx.load(adjacent)
    _, node, w = projection(model)
    gather, = [n for n in model.graph.node if node.input[0] in n.output]
    check(gather.op_type == "Gather" and gather.input[0] == activation and
          {t.name: helper.get_attribute_value(t) for t in gather.attribute} == {"axis": -1},
          "wrong activation gather")
    table, = [t for t in model.graph.initializer if t.name == gather.input[1]]
    ids = numpy_helper.to_array(table)
    np.testing.assert_array_equal(ids, order, strict=True)
    a, b, plan = [work / k for k in ("original.s8", "adjacent.s8", "order.txt")]
    original.tofile(a)
    numpy_helper.to_array(w).tofile(b)
    plan.write_text("4864 896\n" + " ".join(map(str, ids)) + "\n", encoding="ascii")
    proof = json.loads(subprocess.check_output([ROOT / ".lake/build/bin/qorder", a, b, plan], text=True))
    check(proof == dict(accepted=True, k=4864, n=896, initial=1, remaining=0, moved=2, lower_bound=2),
          "unexpected order verdict")
    proof.update(source_sha256=sha256(a), candidate_sha256=sha256(b), table_sha256=sha256(plan))
    del model, node, w, gather, table

    model = onnx.load(perm)
    _, node, w = projection(model)
    (i, gather), = [(i, n) for i, n in enumerate(model.graph.node) if node.input[0] in n.output]
    check(gather.op_type == "Gather" and gather.input[0] == activation and
          sum(k == node.input[0] for n in model.graph.node for k in n.input) == 1,
          "unexpected permuted inputs")
    w.CopyFrom(numpy_helper.from_array(original, name=w.name))
    node.input[0] = activation
    del model.graph.node[i]
    other = work / "except.onnx"
    onnx.save(model, other)
    onnx.checker.check_model(str(other))
    return {"adjacent": adjacent, "except": other}, proof


def expose(path, dest, layout):
    model = onnx.load(path)
    specs = {}
    weights = {t.name: t for t in model.graph.initializer}
    for n in matmuls(model):
        k, width = weights[n.input[1]].dims
        specs[n.input[0]] = onnx.TensorProto.UINT8, [1, "sequence_length", k]
        specs[n.input[2]] = onnx.TensorProto.UINT8, []
        specs[n.output[0]] = onnx.TensorProto.INT32, [1, "sequence_length", width]
    check(len(specs) == layout.taps and specs.keys() == dynamic_names(model), "unexpected projection inputs")
    initial = len(model.graph.output)
    model.graph.output.extend(helper.make_tensor_value_info(name, dtype, shape)
                              for name, (dtype, shape) in sorted(specs.items()))
    onnx.save(model, dest)
    if layout == QWEN25:
        onnx.checker.check_model(str(dest))
    else:
        # The published Qwen3 graph already uses ORT's SimplifiedLayerNormalization
        # extension in domain "" at opset 14. ONNX 1.20.1 has no schema for it.
        # Remove only the appended descriptors and compare the complete messages.
        del model
        restored = onnx.load(dest)
        del restored.graph.output[initial:]
        check(restored == onnx.load(path), "diagnostic changed more than the declared outputs")


def local_witness(a, b, z, exact, actual):
    sample = json.loads(subprocess.check_output(
        ["lake", "env", "lean", "-DwarningAsError=true", "--run", HERE / "Adjacent.lean"],
        cwd=ROOT, text=True))
    rows = []
    for r in (16, 25):
        x = a[0, r, 2246:2250].astype(np.int32)
        w = b[2246:2250, 62].astype(np.int32)
        zero = int(z[0, r, 0])

        def clipped(ids):
            pairs = (x[ids] * w[ids]).reshape(2, 2).sum(1)
            return int(np.clip(pairs, -32768, 32767).sum() - zero * w.sum())

        ideal = int((x - zero) @ w)
        before, after = clipped([0, 1, 2, 3]), clipped([0, 2, 1, 3])
        check([zero, ideal, before, after, *x.tolist(), *w.tolist()] == sample, "Lean fixture differs")
        observed, widened = int(actual[0, r, 62]), int(exact[0, r, 62])
        check(observed - widened == before - after == 1134, "wrong observed defect")
        rows.append(dict(position=r, column=62, observed=observed, exact=widened, delta=before-after))
    return rows


def audit(path, taps, steps, key, layout, prompt_length):
    model = onnx.load(path)
    names = sorted(dynamic_names(model))
    values = {k: [] for k in names}
    for i in range(steps):
        with np.load(taps / f"{i}.npz", allow_pickle=False) as tensors:
            check(len(tensors) == len(names), "wrong number of exposed tensors")
            for j, name in enumerate(names):
                values[name].append(tensors[f"arr_{j}"])
    weights = {t.name: t for t in model.graph.initializer}
    counts = np.zeros((prompt_length + steps - 1, 3), dtype=np.int64)
    locations, witness = {}, []
    nodes = matmuls(model)
    check(len(nodes) == layout.projections, "wrong number of signed projections")
    widths = {QWEN25: (896, 4864), QWEN3: (1024, 2048, 3072)}[layout]
    local = key == "stock" and layout == QWEN25
    for node in nodes:
        x, weight, zero, bz = node.input
        b = numpy_helper.to_array(weights[weight])
        check(b.dtype == np.int8 and b.shape[0] in widths and
              np.all(numpy_helper.to_array(weights[bz]) == 0), "bad signed weight or zero point")
        a = np.concatenate(values[x], axis=1)
        z = np.concatenate([np.full((1, activation.shape[1], 1), zp, dtype=np.int32)
                            for activation, zp in zip(values[x], values[zero], strict=True)], axis=1)
        observed = np.concatenate(values[node.output[0]], axis=1)
        # Even the sum of absolute products is at most 4864 * 255 * 128 < 2^31.
        exact = np.einsum("...mk,kn->...mn", a.astype(np.int32) - z, b.astype(np.int32))
        correction, rows = saturation(a, b)
        np.testing.assert_array_equal(observed, exact + correction, strict=True, err_msg=node.name)
        counts[:, 0] += b.shape[1]
        np.add.at(counts[:, 1], rows, 1)
        counts[:, 2] += np.count_nonzero(correction[0], axis=1)
        if len(rows):
            locations[node.name] = dict(pairs=len(rows), cells=int(np.count_nonzero(correction)),
                                        columns=np.flatnonzero(np.any(correction[0], axis=0)).tolist())
        if local and node.name == TARGET:
            witness = local_witness(a, b, z, exact, observed)
    total = counts.sum(0).tolist()
    check(total == COUNTS[layout][key] and bool(witness) == local, f"{key} projection counts changed")
    print(key, "integer cells, clipped pairs, corrected cells", total, flush=True)
    prefill, decode = counts[:prompt_length].sum(0).tolist(), counts[prompt_length:]
    details = dict(total=total, prefill=prefill, decode=decode.sum(0).tolist(),
                   per_step=[prefill, *decode.tolist()], affected=locations, local_witness=witness)
    return details, capture(model, weights, values) if layout == QWEN3 else None


def diagnose(guest, graphs, work, family, prompt_length):
    layout = LAYOUTS[family]
    results, queries = {}, {}
    for key in ("stock", "perm"):
        with tempfile.TemporaryDirectory(prefix="diagnostic-", dir=work) as root:
            path, taps = Path(root) / "diagnostic.onnx", Path(root) / "outputs"
            expose(graphs[key], path, layout)
            launch(guest, [HERE / "qworker.py", path, work / "prompt.json", taps, "--family", family, "--taps"])
            for f in (work / key).iterdir():
                if f.stem != "wiki":
                    check(filecmp.cmp(f, taps / f.name, shallow=False), f"diagnostic changed {f}")
            tokens = json.loads((taps / "tokens.json").read_text(encoding="utf-8"))
            results[key], queries[key] = audit(graphs[key], taps, len(tokens), key, layout, prompt_length)
    if layout == QWEN3:
        results["query_column"] = certify(queries["stock"], queries["perm"], work)
    return results
