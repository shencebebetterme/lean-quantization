#!/usr/bin/env python3
"""Check i32 accumulator safety and zero-point compensation for byte matrix products."""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

from linear_input import CODES, Graph, I32, bounds, raw_layer, require, unique_keys

ROOT = Path(__file__).resolve().parents[1]


def span(code, zero):
    lo, hi = CODES[code]
    return max(abs(lo), abs(hi), abs(lo - zero[1]), abs(hi - zero[0]))


def column_table(layer, directory):
    """Independent of the shape proof. Never treat a computed CSV as a premise."""
    weights = layer.weights
    result = {"weight_sha256": sha256(weights.tobytes(order="C")).hexdigest()}
    if layer.bz is None:
        return result  # no fixed column correction
    columns = directory / "columns"
    columns.mkdir(exist_ok=True)
    output = columns / f"{layer.index}.csv"
    n = layer.n
    bias = np.broadcast_to(layer.bias, (n,))
    bz = np.broadcast_to(layer.bz, (n,))
    sums = weights.sum(axis=0, dtype=np.int64)
    centered = weights.astype(np.int16) - bz.astype(np.int16)
    pos = np.maximum(centered, 0).sum(axis=0, dtype=np.int64)
    neg = np.minimum(centered, 0).sum(axis=0, dtype=np.int64)
    packed = pos + neg
    require(np.array_equal(packed, sums - layer.k * bz), "column compensation disagrees")
    lo, hi = CODES[layer.activation]
    az0, az1 = layer.az_range
    correction = [bias - az * packed for az in (az0, az1)]
    cmin, cmax = np.minimum(*correction), np.maximum(*correction)
    lower = lo * pos + hi * neg + cmin
    upper = hi * pos + lo * neg + cmax
    with output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["column", "bias", "bz", "sum", "centered_sum", "positive", "negative",
                         "folded_bias_min", "folded_bias_max", "output_min", "output_max"])
        writer.writerows(zip(range(n), bias, bz, sums, packed, pos, neg, cmin, cmax, lower, upper,
                             strict=True))
    result.update(columns=str(output.relative_to(directory)), column_count=n,
                  columns_sha256=sha256(output.read_bytes()).hexdigest(),
                  centered_sum_range=bounds(packed),
                  estimated_output_range=[int(lower.min()), int(upper.max())])
    return result


def analyze(layer, directory):
    az, bz, bias = layer.az_range, layer.bz_range, bounds(layer.bias)
    a, b = layer.activation, layer.weight
    limit = layer.max_k * span(a, az) * span(b, bz)
    safe = limit <= I32[1] and I32[0] <= bias[0] - limit and bias[1] + limit <= I32[1]
    record = {
        "index": layer.index, "node": layer.node, "output": layer.output, "op": layer.op,
        "activation": a, "weight": b, "weight_kind": "initializer" if layer.weights is not None else "runtime",
        "k": layer.k, "max_k": layer.max_k, "n": layer.n, "az_range": az, "bz_range": bz,
        "bias_range": bias, "limit": limit, "details": layer.details,
        "status": "proved" if safe else "unresolved",
        "theorem": f"LinearAudit.layer_{layer.index}",
    }
    if layer.weights is not None:
        record.update(column_table(layer, directory))
    return record


def lean_band(b):
    return f"⟨{b[0]}, {b[1]}⟩"


def certificate(records):
    lines = [
        "import Quantization.Linear", "",
        "-- Numeric instance data only. Graph selection and extraction are separate checks.",
        "open Quantization.Linear", "namespace LinearAudit", "",
    ]
    names = []
    for r in records:
        n = r["n"] or 1  # Family covers all positive N
        i = r["index"]
        bands = ", ".join(lean_band(r[key]) for key in ("az_range", "bz_range", "bias_range"))
        lines.extend([
            f"def e{i} : Entry := ⟨{i},",
            f"  ⟨.{r['activation']}, .{r['weight']}, {r['max_k']}, {n}, {bands}⟩, {r['limit']}⟩",
        ])
        if r["status"] == "proved":
            names.append(f"e{i}")
            lines.append(f"theorem layer_{i} : e{i}.Correct := Entry.sound (by decide +kernel)")
        else:
            lines.append(f"theorem layer_{i} : ¬e{i}.shape.Safe := by decide +kernel")
    if len(names) == len(records):
        lines.extend([
            "", f"def entries : List Entry := [{', '.join(names)}]",
            "theorem checked : Certified entries := certify (by decide +kernel)",
            "#print axioms checked",
        ])
    return "\n".join([*lines, "", "end LinearAudit", ""])


def check_proof(directory, proof):
    path = directory / "Proof.lean"
    path.write_text(proof, encoding="utf-8")
    process = subprocess.run(["lake", "env", "lean", "-DwarningAsError=true", str(path)], cwd=ROOT,
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=300)
    require(not process.returncode, f"Lean rejected certificate: {process.stdout.decode(errors='replace')[:2000]}")
    (directory / "lean.log").write_bytes(process.stdout)
    return sha256(path.read_bytes()).hexdigest()


def generate(source, directory, request):
    data = source.read_bytes()
    mode = request["mode"]
    require(mode in ("raw", "onnx"), "expected raw or onnx model")
    maximum = request.get("max_k")
    if maximum is not None:
        require(type(maximum) is int and 0 < maximum <= I32[1], "invalid --max-k")
    if mode == "raw":
        layers = [raw_layer(data, source.parent)]
    else:
        layers = Graph(data).select(node=request["node"], output=request["output"],
                                    all=request["all"], max_k=maximum)
    records = [analyze(layer, directory) for layer in layers]
    digest = check_proof(directory, certificate(records))
    proved = sum(record["status"] == "proved" for record in records)
    report = {
        "schema": "lean-quantization.linear/v1",
        "scope": "i32 reduction, bias and zero-point compensation only; no floating-point or ISA claim",
        "request": request, "source_sha256": sha256(data).hexdigest(),
        "proof_sha256": digest, "status": "proved" if proved == len(records) else "unresolved",
        "proved": proved, "layers": records,
    }
    (directory / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report


def audit(source, output, request):
    """Only freshly rendered numerical certificates go through Lean."""
    if request is None:
        expected = json.loads((output / "report.json").read_bytes(), object_pairs_hook=unique_keys)
        with tempfile.TemporaryDirectory() as temp:
            result = generate(source, Path(temp), expected["request"])
            for item in Path(temp).rglob("*"):
                if item.is_file() and item.name != "lean.log":
                    rel = item.relative_to(temp)
                    require((output / rel).read_bytes() == item.read_bytes(), f"replay mismatch: {rel}")
            return result
    require(not output.exists() and not output.is_symlink(), "expected a new evidence directory")
    output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        work = Path(temp) / "evidence"
        work.mkdir()
        result = generate(source, work, request)
        work.rename(output)
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    for mode, desc in [("onnx", "inspect a self-contained model"), ("raw", "check a JSON weight descriptor"),
                       ("verify", "re-extract and replay an existing evidence directory")]:
        sub = modes.add_parser(mode, help=desc)
        sub.add_argument("source", type=Path)
        sub.add_argument("directory", type=Path)
        if mode == "onnx":
            group = sub.add_mutually_exclusive_group(required=True)
            group.add_argument("--all", action="store_true", help="all supported top-level operator kinds")
            group.add_argument("--node", help="unique node name")
            group.add_argument("--output", help="operator output tensor name")
            sub.add_argument("--max-k", type=int, help="assumed bound only where both K dimensions are dynamic")
    args = parser.parse_args()
    request = {k: v for k, v in vars(args).items() if k not in ("source", "directory")}
    try:
        result = audit(args.source, args.directory.absolute(), None if args.mode == "verify" else request)
    except Exception as error:
        print(json.dumps({"status": "error", "error": str(error)}), file=sys.stderr)
        return 2
    print(json.dumps({"status": result["status"], "proved": result["proved"], "layers": len(result["layers"]),
                      "report": str(args.directory / "report.json")}))
    return 0 if result["status"] == "proved" else 1


if __name__ == "__main__":
    sys.exit(main())
