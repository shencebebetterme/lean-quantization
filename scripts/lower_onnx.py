"""Emit isolated TOSA graphs for static, exact, signed-byte ONNX DQ -> Q edges."""

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import onnx

from inspect_onnx import inspect_model, lean_certificate
from tosa_graph import checked_mlir, tosa_graph

ROOT = Path(__file__).resolve().parents[1]


def emit(model, output):
    if output.exists():
        raise FileExistsError(f"output must be a new directory: {output}")
    data = model.read_bytes()
    report = inspect_model(onnx.load_model_from_string(data))
    if report["status"] == "unsupported":
        reasons = [edge["unsupported"] for edge in report["edges"] if "unsupported" in edge]
        raise ValueError("; ".join(reasons))
    report["source_sha256"] = hashlib.sha256(data).hexdigest()
    report["target"] = "TOSA 1.0.2 PRO-INT"
    # Publish only after theorem replay and strict MLIR validation succeed.
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        work = Path(tmp) / "artifacts"
        work.mkdir()
        proof = work / "Proof.lean"
        proof.write_text(lean_certificate(report), encoding="utf-8")
        subprocess.run(["lake", "env", "lean", "-DwarningAsError=true", proof.resolve()],
                       check=True, cwd=ROOT)
        for i, edge in enumerate(report["edges"]):
            shape = edge["input_shape"]
            if not shape or not all(d is not None and d > 0 for d in shape):
                raise ValueError(f"edge {i}: lowering requires a positive static tensor shape")
            repair = not edge["equivalent"]
            edge["lowering"] = "input_mask_repair" if repair else "direct_rescale"
            graph = tosa_graph(shape, edge["channels"], edge["per_channel"], repair=repair)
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
    args = parser.parse_args()
    try:
        report = emit(args.model, args.output)
    except Exception as error:
        print(f"lower_onnx: {error}", file=sys.stderr)
        return 2
    for edge in report["edges"]:
        print(f"{edge['target_name']} {edge['lowering']} {edge['input_shape']}")
    print(f"Wrote {args.output} after Lean replay and TOSA MLIR validation")
    return 0


if __name__ == "__main__":
    sys.exit(main())
