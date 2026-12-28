#!/usr/bin/env python3
"""Check i32 accumulator safety and zero-point compensation for byte matrix products."""

import argparse
import csv
from fractions import Fraction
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


def save_tensor(directory, filename, array):
    path = directory / filename
    raw = array.tobytes(order="C")
    path.write_bytes(raw)
    return {"path": filename, "size": len(raw), "sha256": sha256(raw).hexdigest()}


def bind_columns(layer, directory, bz):
    """Write the normalized matrix plus a native i32 table in four column groups."""
    width = 4 * ((layer.n + 3) // 4)
    w = np.zeros((layer.k, width), dtype=layer.weights.dtype)
    w[:, :layer.n] = layer.weights
    z = np.full(width, bz[0], dtype=w.dtype)
    z[:layer.n] = bz
    packed = w.sum(axis=0, dtype=np.int64) - layer.k * z.astype(np.int64)
    require(np.all((I32[0] <= packed) & (packed <= I32[1])), "column sum outside i32")
    table = packed.reshape(-1, 4).T.astype("<i4")
    files = {}
    for name, array in [("weights", w), ("zeros", z), ("table", table)]:
        files[name] = save_tensor(directory, f"columns/{layer.index}.{name}.bin", array)
    return {"width": width, "files": files, "theorem": f"LinearPacked.layer_{layer.index}"}


def column_table(layer, directory, bind):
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
    if bind:
        result["pack"] = bind_columns(layer, directory, bz)
    result.update(columns=str(output.relative_to(directory)), column_count=n,
                  columns_sha256=sha256(output.read_bytes()).hexdigest(),
                  centered_sum_range=bounds(packed),
                  estimated_output_range=[int(lower.min()), int(upper.max())])
    return result


def integer_scale(ratio, low, high):
    require(ratio > 0, "expected a positive scale ratio")
    require(not (ratio.denominator & (ratio.denominator - 1)), f"non-dyadic output ratio {ratio}")
    for shift in range(62, 1, -1):
        multiplier = ratio * (1 << shift)
        if multiplier.denominator == 1 and 0 < multiplier.numerator < 1 << 31:
            require(-(1 << (shift - 1)) <= low and high < 1 << (shift - 1),
                    "TOSA input bound is too small for the accumulator interval")
            return {"numerator": ratio.numerator, "denominator": ratio.denominator,
                    "multiplier": multiplier.numerator, "shift": shift}
    raise ValueError(f"no exact scale32 multiplier and shift for {ratio}")


def parse_ratio(values):
    require(isinstance(values, list) and len(values) == 4 and all(isinstance(t, str) for t in values),
            "expected NUM DEN CODE ZERO")
    a, b, output, zero = values
    z = int(zero)
    require(output in CODES and CODES[output][0] <= z <= CODES[output][1], "invalid output zero point")
    require(int(a) > 0 and int(b) > 0, "expected positive numerator and denominator")
    return output, z, [Fraction(int(a), int(b))]


def analyze(layer, directory, bind=False):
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
    if layer.output_scales is not None:
        require(safe, "cannot scale an unresolved reduction")
        code, zero, ratios = layer.output_scales
        profiles = [integer_scale(q, bias[0] - limit, bias[1] + limit) for q in ratios]
        record["scale"] = {"output": code, "zero": zero, "profiles": profiles,
                           "theorem": f"LinearScale.layer_{layer.index}"}
    if layer.weights is not None:
        record.update(column_table(layer, directory, bind and safe))
    return record


def lean_band(b):
    return f"⟨{b[0]}, {b[1]}⟩"


def entry(r):
    n = r["n"] or 1  # Family covers all positive N
    bands = ", ".join(lean_band(r[key]) for key in ("az_range", "bz_range", "bias_range"))
    return (f"⟨{r['index']},\n  ⟨.{r['activation']}, .{r['weight']}, {r['max_k']}, "
            f"{n}, {bands}⟩, {r['limit']}⟩")


def literals(module, namespace):
    template = Path(__file__).with_name("linear_literal.lean").read_text(encoding="utf-8")
    return template.replace("Quantization.Linear.Pack", module).replace("namespace LinearPacked", f"namespace {namespace}")


def conjunction(proofs):
    statement = " ∧ ".join(p[0] for p in proofs)
    proof = "⟨" + ", ".join(p[1] for p in proofs) + "⟩" if len(proofs) > 1 else proofs[0][1]
    return f"theorem checked : {statement} := {proof}"


def packed_certificate(records):
    lines = [literals("Quantization.Linear.Pack", "LinearPacked")]
    proofs = []
    for r in records:
        if "pack" not in r:
            continue
        i = r["index"]
        lines.append(f"def p{i} : Pack := ⟨{entry(r)},")
        blobs = r["pack"]["files"]
        for name in ("weights", "zeros", "table"):
            ref = blobs[name]
            delim = "⟩" if name == "table" else ","
            lines.append(f'  packedBytes% "{ref["path"]}" {ref["size"]}{delim}')
        lines.append(f"theorem layer_{i} : p{i}.Correct := Pack.sound (by decide +kernel)\n")
        proofs.append((f"p{i}.Correct", f"layer_{i}"))
    require(proofs, "no static columns with fixed zero points to bind")
    lines += [conjunction(proofs), "#print axioms checked", "end LinearPacked", ""]
    return "\n".join(lines)


def scale_certificate(records):
    lines = ["import Quantization.Linear", "", "open Quantization.Linear", "namespace LinearScale", "",
             "set_option maxRecDepth 16384", "set_option maxHeartbeats 4000000"]
    proofs = []
    for r in records:
        if "scale" not in r:
            continue
        i, q = r["index"], r["scale"]
        profiles = [f"⟨.{q['output']}, {q['zero']}, {v['numerator']}, {v['denominator']}, "
                    f"{v['multiplier']}, {v['shift']}⟩" for v in q["profiles"]]
        lines.extend([
            f"def e{i} : Entry := {entry(r)}",
            f"noncomputable def q{i} : List Scale := [{', '.join(profiles)}]",
            f"theorem layer_{i} : Scale.Certified e{i}.shape q{i} :=",
            "  Scale.certify (by decide +kernel) (by decide +kernel) (by decide +kernel)", "",
        ])
        proofs.append((f"Scale.Certified e{i}.shape q{i}", f"layer_{i}"))
    require(proofs, "no quantized output scale found")
    lines += [conjunction(proofs), "#print axioms checked", "end LinearScale", ""]
    return "\n".join(lines)


def certificate(records):
    lines = [
        "import Quantization.Linear", "",
        "-- Numeric instance data only. Graph selection and extraction are separate checks.",
        "open Quantization.Linear", "namespace LinearAudit", "",
    ]
    names = []
    for r in records:
        i = r["index"]
        lines.append(f"def e{i} : Entry := {entry(r)}")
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


def check_proof(directory, proof, name="Proof", independent=None):
    path = directory / f"{name}.lean"
    path.write_text(proof, encoding="utf-8")
    with tempfile.TemporaryDirectory() as tmp:
        cmd = ["lake", "env", "lean", "-DwarningAsError=true"]
        if independent is not None:
            cmd += ["-R", str(directory), "-o", str(Path(tmp) / f"{name}.olean")]
        process = subprocess.run([*cmd, str(path)], cwd=ROOT, capture_output=True, timeout=600)
        if process.returncode or process.stderr.strip():
            diag = (process.stderr or process.stdout).decode(errors="replace")
            raise ValueError(f"Lean rejected certificate: {diag[:2000]}")
        if independent is not None:
            from linear_replay import replay_module
            ns = {"Packed": "LinearPacked", "Proof": "LinearAudit", "Recode": "LinearRecode",
                  "Scale": "LinearScale"}[name]
            independent.append(replay_module(name, f"{ns}.checked", Path(tmp)))
    (directory / ("lean.log" if name == "Proof" else f"{name.lower()}.log")).write_bytes(process.stdout)
    return sha256(path.read_bytes()).hexdigest()


def generate(source, directory, request, independent=None):
    data = source.read_bytes()
    mode = request["mode"]
    require(mode in ("raw", "onnx"), "expected raw or onnx model")
    maximum = request.get("max_k")
    if maximum is not None:
        require(type(maximum) is int and 0 < maximum <= I32[1], "invalid --max-k")
    scaled = request.get("integer_output", False)
    require(type(scaled) is bool, "invalid scaling flag")
    if mode == "raw":
        raw = raw_layer(data, source.parent)
        if "ratio" in request:
            raw.output_scales = parse_ratio(request["ratio"])
            scaled = True
        layers = [raw]
    else:
        layers = Graph(data).select(node=request["node"], output=request["output"],
                                    all=request["all"], max_k=maximum, integer_output=scaled)
    bind = request.get("bind_columns", False)
    require(type(bind) is bool, "invalid binding flag")
    records = [analyze(layer, directory, bind) for layer in layers]
    proved = sum(record["status"] == "proved" for record in records)
    require(independent is None or proved == len(records), "no aggregate theorem for unresolved layers")
    digest = check_proof(directory, certificate(records), independent=independent)
    report = {
        "schema": "lean-quantization.linear/v1",
        "scope": "i32 reduction, bias and zero-point compensation only; no floating-point or ISA claim",
        "request": request, "source_sha256": sha256(data).hexdigest(),
        "proof_sha256": digest, "status": "proved" if proved == len(records) else "unresolved",
        "proved": proved, "layers": records,
    }
    if bind:
        require(proved == len(records), "cannot bind an unresolved reduction")
        report["binding"] = {
            "theorem": "LinearPacked.checked",
            "columns": sum(r["n"] for r in records if "pack" in r),
            "proof_sha256": check_proof(directory, packed_certificate(records), "Packed", independent),
        }
    if scaled:
        report["scaling"] = {
            "scope": "exact rational output arithmetic, independent of runtime floating-point rounding",
            "theorem": "LinearScale.checked",
            "proof_sha256": check_proof(directory, scale_certificate(records), "Scale", independent),
        }
    (directory / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report


def evidence(output, verify, build):
    """Only freshly rendered numerical certificates go through Lean."""
    if verify:
        with tempfile.TemporaryDirectory() as temp:
            result = build(Path(temp))
            for item in Path(temp).rglob("*"):
                if item.is_file() and item.suffix != ".log":
                    rel = item.relative_to(temp)
                    require((output / rel).read_bytes() == item.read_bytes(), f"replay mismatch: {rel}")
            return result
    require(not output.exists() and not output.is_symlink(), "expected a new evidence directory")
    output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        work = Path(temp) / "evidence"
        work.mkdir()
        result = build(work)
        work.rename(output)
        return result


def audit(source, output, request, independent=None):
    verify = request is None
    if verify:
        expected = json.loads((output / "report.json").read_bytes(), object_pairs_hook=unique_keys)
        request = expected["request"]
    return evidence(output, verify, lambda dest: generate(source, dest, request, independent))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    for mode, desc in [("onnx", "inspect a self-contained model"), ("raw", "check a JSON weight descriptor"),
                       ("verify", "re-extract and replay an existing evidence directory")]:
        sub = modes.add_parser(mode, help=desc)
        sub.add_argument("source", type=Path)
        sub.add_argument("directory", type=Path)
        if mode == "verify":
            sub.add_argument("--nanoda", action="store_true",
                             help="also replay generated modules with leanchecker and Nanoda")
        else:
            sub.add_argument("--bind-columns", action="store_true", default=argparse.SUPPRESS,
                             help="save and kernel-check prepacked i32 sums against constant B bytes")
        if mode == "raw":
            sub.add_argument("--ratio", nargs=4, metavar=("NUM", "DEN", "CODE", "ZERO"),
                             default=argparse.SUPPRESS, help="certify exact output scaling after the dot")
        if mode == "onnx":
            sub.add_argument("--integer-output", action="store_true", default=argparse.SUPPRESS,
                             help="certify exact-rational scaling for quantized QLinearMatMul/QGemm outputs")
            group = sub.add_mutually_exclusive_group(required=True)
            group.add_argument("--all", action="store_true", help="all supported top-level operator kinds")
            group.add_argument("--node", help="unique node name")
            group.add_argument("--output", help="operator output tensor name")
            sub.add_argument("--max-k", type=int, help="assumed bound only where both K dimensions are dynamic")
    args = parser.parse_args()
    request = {k: v for k, v in vars(args).items() if k not in ("source", "directory")}
    independent = [] if getattr(args, "nanoda", False) else None
    try:
        result = audit(args.source, args.directory.absolute(), None if args.mode == "verify" else request,
                       independent=independent)
    except Exception as error:
        print(json.dumps({"status": "error", "error": str(error)}), file=sys.stderr)
        return 2
    summary = {"status": result["status"], "proved": result["proved"], "layers": len(result["layers"]),
               "report": str(args.directory / "report.json")}
    if independent is not None:
        summary["nanoda"] = independent
    print(json.dumps(summary))
    return 0 if result["status"] == "proved" else 1


if __name__ == "__main__":
    sys.exit(main())
