"""Emit isolated TOSA graphs for static, exact, signed-byte ONNX DQ -> Q edges."""

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
from functools import lru_cache
from pathlib import Path

import onnx

from inspect_onnx import inspect_model, lean_certificate
from tosa_graph import checked_mlir, tosa_graph

ROOT = Path(__file__).resolve().parents[1]


@lru_cache(maxsize=4096)
def fit_profile(m, s, iz, oz):
    run = subprocess.run([ROOT / ".lake/build/bin/qfit", "ratio", str(m), str(1 << s), str(iz), str(oz)],
                         capture_output=True, text=True, timeout=30)
    if run.returncode not in (0, 1):
        raise ValueError(run.stderr.strip() or "qfit failed")
    return json.loads(run.stdout)["candidate"]


def select(edge, try_fit):
    """Only change ratios if every failing channel has a single-op realization."""
    if edge["equivalent"]:
        return "direct_rescale"
    if try_fit:
        proposals = []
        for c in edge["channels"]:
            if c["equivalent"]:
                continue
            result = fit_profile(c["multiplier"], c["shift"], c["input_zero_point"], c["output_zero_point"])
            if result is None:
                return "input_mask_repair"
            proposals.append((c, result))
        for c, proposal in proposals:
            c["retuned"] = proposal
        return "retuned_rescale"
    return "input_mask_repair"


def fitted_proofs(report):
    lines = []
    for i, edge in enumerate(report["edges"]):
        for c in edge["channels"]:
            if "retuned" not in c:
                continue
            name = f"edge{i}_channel{c['channel']}"
            iz, oz = c["input_zero_point"], c["output_zero_point"]
            m, s = c["retuned"]["multiplier"], c["retuned"]["shift"]
            lines.extend([
                "", f"theorem {name}_retuned :",
                f"    Fit.Solution {name}.onnx ({iz}) ({oz}) {m} {s} :=",
                "  (Fit.verifies_iff _ _ _ _ _).mp (by decide +kernel)",
            ])
    return "\n".join(lines) + ("\n" if lines else "")


def emit(model, output, *, try_fit=False):
    if output.exists():
        raise FileExistsError(f"output must be a new directory: {output}")
    data = model.read_bytes()
    report = inspect_model(onnx.load_model_from_string(data))
    if report["status"] == "unsupported":
        reasons = [edge["unsupported"] for edge in report["edges"] if "unsupported" in edge]
        raise ValueError("; ".join(reasons))
    report["source_sha256"] = hashlib.sha256(data).hexdigest()
    report["target"] = "TOSA 1.0.2 PRO-INT"
    for i, edge in enumerate(report["edges"]):
        shape = edge["input_shape"]
        if not shape or not all(d is not None and d > 0 for d in shape):
            raise ValueError(f"edge {i}: lowering requires a positive static tensor shape")
        edge["lowering"] = select(edge, try_fit)
    # Publish only after theorem replay and strict MLIR validation succeed.
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        work = Path(tmp) / "artifacts"
        work.mkdir()
        proof = work / "Proof.lean"
        proof.write_text(lean_certificate(report) + fitted_proofs(report), encoding="utf-8")
        subprocess.run(["lake", "env", "lean", "-DwarningAsError=true", proof.resolve()],
                       check=True, cwd=ROOT)
        for i, edge in enumerate(report["edges"]):
            repair = edge["lowering"] == "input_mask_repair"
            channels = [{**c, **c.get("retuned", {})} for c in edge["channels"]]
            graph = tosa_graph(edge["input_shape"], channels, edge["per_channel"], repair=repair)
            flatbuffer = work / f"edge_{i}.tosa"
            flatbuffer.write_bytes(graph)
            checked_mlir(flatbuffer, flatbuffer.with_suffix(".mlir"))
            edge["target_name"] = flatbuffer.name
            edge["target_sha256"] = hashlib.sha256(graph).hexdigest()
        (work / "manifest.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n",
                                             encoding="utf-8")
        work.rename(output)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path, help="new directory for proofs, MLIR and FlatBuffers")
    parser.add_argument("--fit", action="store_true",
                        help="try changing the multiplier and shift to preserve all output codes in one op")
    args = parser.parse_args()
    try:
        report = emit(args.model, args.output, try_fit=args.fit)
    except Exception as error:
        print(f"lower_onnx: {error}", file=sys.stderr)
        return 2
    for edge in report["edges"]:
        print(f"{edge['target_name']} {edge['lowering']} {edge['input_shape']}")
    print(f"Wrote {args.output} after Lean replay and TOSA MLIR validation")
    return 0


if __name__ == "__main__":
    sys.exit(main())
