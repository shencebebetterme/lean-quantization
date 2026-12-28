#!/usr/bin/env python3
"""Audit a graph-wide MatMulInteger signed-to-unsigned weight rewrite."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from onnx import TensorProto as T

from linear import check_proof, conjunction, evidence, literals, save_tensor
from linear_input import Graph, I32, require


def graph_inputs(data):
    ctx = Graph(data)
    model = ctx.model
    graph = model.graph
    require(all(not node.domain for node in graph.node) and not model.functions and not model.training_info
            and not graph.sparse_initializer and not graph.quantization_annotation, "expected a flat standard-domain inference graph")
    require(not any(a.type in (a.GRAPH, a.GRAPHS) for n in graph.node for a in n.attribute),
            "nested graphs may capture initializers")
    init = {t.name: t for t in graph.initializer}
    require(not (set(init) & {v.name for v in graph.input}), "overridable initializer")
    return ctx, init


def skeleton(m, selected):
    """Erase only selected B/Bz input links and their otherwise private initializers."""
    graph = m.graph
    changing = set()
    for i in selected:
        node = graph.node[i]
        changing.update((node.input[1], node.input[3]))
        node.input[1] = node.input[3] = ""
    used = {v.name for v in graph.output} | {arg for node in graph.node for arg in node.input}
    for i in reversed(range(len(graph.initializer))):
        if graph.initializer[i].name in changing - used:
            del graph.initializer[i]
    return m


def pairs(source, target):
    a, old = graph_inputs(source)
    b, new = graph_inputs(target)
    require(len(a.nodes) == len(b.nodes), "node counts differ")
    selected = [i for i, node in enumerate(a.nodes) if node.op_type == "MatMulInteger"
                and node.input[1] in old and old[node.input[1]].data_type == T.INT8]
    require(selected, "no MatMulInteger nodes with signed B initializers")
    for i in selected:
        for ctx, initializers in [(a, old), (b, new)]:
            node = ctx.nodes[i]
            require(node.op_type == "MatMulInteger" and not node.domain and len(node.input) == 4
                    and node.input[1] in initializers and node.input[3] in initializers,
                    f"expected matching B and B zero point initializers at node {i}")
    require(skeleton(a.model, selected) == skeleton(b.model, selected),
            "model changed outside the selected weight and zero-point inputs")
    for i in selected:
        x, y = a.layer(i, None), b.layer(i, None)
        require((y.activation, y.weight, y.k, y.n) == (x.activation, "u8", x.k, x.n),
                f"expected only signed-to-unsigned weight recoding at node {i}")
        require(a.tensor(x.details["bz"])[1] == b.tensor(y.details["bz"])[1],
                f"B zero point shape changed at node {i}")
        require(65025 * x.k <= I32[1], f"K too large for the universal i32 bound at node {i}")
        yield x, y


def differences(x, y):
    for field, signed, unsigned in arrays(x, y):
        diff = np.flatnonzero(signed.astype(np.int16) + 128 != unsigned)
        if diff.size:
            offset = int(diff[0])
            return {"buffer": field, "offset": offset, "source": int(signed.flat[offset]),
                    "target": int(unsigned.flat[offset]), "expected": int(signed.flat[offset]) + 128}
    return None


def arrays(x, y):
    return [("B", x.weights, y.weights), ("Z", x.bz.astype(np.int8), y.bz.astype(np.uint8))]


def save_pair(directory, x, y, mismatch=None):
    record = {"index": x.index, "node": x.node, "output": x.output, "k": x.k, "n": x.n,
              "activation": x.activation, "zeros": x.bz.size, "files": {},
              "source": x.details, "target": y.details, "theorem": f"LinearRecode.layer_{x.index}"}
    if mismatch is not None:
        record.update(mismatch=mismatch, theorem="LinearRecode.checked")
    for field, signed, unsigned in arrays(x, y):
        if mismatch is None or mismatch["buffer"] == field:
            for label, data in [("signed", signed), ("unsigned", unsigned)]:
                key = label + field
                record["files"][key] = save_tensor(directory, f"pairs/{x.index}.{key}.bin", data)
    return record


def literal(r, key):
    blob = r["files"][key]
    return f'packedBytes% "{blob["path"]}" {blob["size"]}'


def certificate(records):
    lines = [literals("Quantization.Linear.Recode", "LinearRecode")]
    lines.append("set_option maxRecDepth 16384")
    bad = next((r for r in records if "mismatch" in r), None)
    if bad:
        w = bad["mismatch"]
        key, i = w["buffer"], w["offset"]
        count = bad["files"]["signed" + key]["size"]
        lines.extend([
            f"noncomputable def oldBytes : Nat := {literal(bad, 'signed' + key)}",
            f"noncomputable def newBytes : Nat := {literal(bad, 'unsigned' + key)}",
            f"theorem checked : SignFlip.value .s8 oldBytes {i} = {w['source']} ∧",
            f"    SignFlip.value .u8 newBytes {i} = {w['target']} ∧",
            f"    ¬SignFlip.Exact {count} oldBytes newBytes :=",
            f"  ⟨by decide +kernel, by decide +kernel, SignFlip.reject (i := {i})",
            "    (by decide +kernel) (by decide +kernel)⟩",
        ])
    else:
        proofs = []
        for r in records:
            i = r["index"]
            lines.append(f"noncomputable def p{i} : Recode := ⟨{i}, .{r['activation']}, {r['k']}, {r['n']}, {r['zeros']},")
            for key in ("signedB", "signedZ", "unsignedB", "unsignedZ"):
                lines.append(f"  {literal(r, key)}" + ("⟩" if key == "unsignedZ" else ","))
            lines.append(f"theorem layer_{i} : p{i}.Correct := Recode.sound (by decide +kernel)\n")
            proofs.append((f"p{i}.Correct", f"layer_{i}"))
        lines.append(conjunction(proofs))
    return "\n".join([*lines, "#print axioms checked", "end LinearRecode", ""])


def generate(source, target, directory, independent=None):
    a, b = source.read_bytes(), target.read_bytes()
    (directory / "pairs").mkdir()
    targets = list(pairs(a, b))
    for x, y in targets:
        mismatch = differences(x, y)
        if mismatch is not None:
            records = [save_pair(directory, x, y, mismatch)]
            success = False
            break
    else:
        records = [save_pair(directory, x, y) for x, y in targets]
        success = True
    result = {
        "schema": "lean-quantization.recode/v1",
        "scope": "paired INT8 to UINT8 B and B zero-point bytes in initializer-backed MatMulInteger",
        "source_sha256": sha256(a).hexdigest(), "target_sha256": sha256(b).hexdigest(),
        "status": "proved" if success else "counterexample",
        "weights": sum(r["k"] * r["n"] for r in records) if success else 0,
        "zero_points": sum(r["zeros"] for r in records) if success else 0,
        "layers": records,
        "proof_sha256": check_proof(directory, certificate(records), "Recode", independent),
    }
    (directory / "report.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--verify", action="store_true", help="replay a previously saved comparison")
    parser.add_argument("--nanoda", action="store_true", help="also run leanchecker and Nanoda")
    args = parser.parse_args()
    independent = [] if args.nanoda else None
    try:
        result = evidence(args.directory.absolute(), args.verify,
                          lambda path: generate(args.source, args.target, path, independent))
    except Exception as error:
        print(json.dumps({"status": "error", "error": str(error)}), file=sys.stderr)
        return 2
    summary = {k: result[k] for k in ("status", "weights", "zero_points")}
    if result["status"] == "proved":
        summary["layers"] = len(result["layers"])
    else:
        r = result["layers"][0]
        summary["mismatch"] = {"index": r["index"], **r["mismatch"]}
    if independent is not None:
        summary["nanoda"] = independent
    print(json.dumps(summary))
    return 0 if result["status"] == "proved" else 1


if __name__ == "__main__":
    sys.exit(main())
