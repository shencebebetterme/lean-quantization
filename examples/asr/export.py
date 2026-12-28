"""Convert the three FP32 Whisper graphs with ORT and audit every constant signed projection."""
from common import PARTS, PROFILE, ROOT, build, digest, read_json, validate, write_json
import json
import subprocess
import sys

import onnx
from onnxruntime.quantization import QuantType, quantize_dynamic
from guard import scan
from lower import rewrite


def prepare(cache, out, prefix=None):
    out.mkdir(parents=True, exist_ok=True)
    build(cache, out, prefix)
    details = {}
    models = {}
    for name, count in zip(PARTS, PROFILE, strict=True):
        source = cache / f"onnx/{name}_model.onnx"
        signed = out / f"{name}.signed.onnx"
        quantize_dynamic(source, signed, weight_type=QuantType.QInt8,
                         op_types_to_quantize=["MatMul"], per_channel=True, reduce_range=False,
                         extra_options={"MatMulConstBOnly": True})
        m = onnx.load(signed)
        onnx.checker.check_model(m)
        report = scan(m)
        validate(report["checked"] == count and report["runtime_rhs_outside_scope"] == 0,
                 "unexpected projection count")
        del report["witness"]
        details[name] = dict(source_sha256=digest(source), **report)
        models[signed.name] = digest(signed)
        for key in ("recode", "raw", "split", "dnnl"):
            if key == "dnnl" and prefix is None:
                continue
            graph = rewrite(m, "recode") if key == "recode" else rewrite(m, engine=key)
            dest = out / f"{name}.{key}.onnx"
            dest.write_bytes(graph.SerializeToString(deterministic=True))
            models[dest.name] = digest(dest)
        print(name, report["checked"], "signed projections,", report["unsafe"],
              "potentially unsafe pairs", flush=True)
    write_json(out / "graphs.json", dict(models=models, controls=details,
                                        build=read_json(out / "build.json")))


def checked(cache, out):
    info = read_json(out / "graphs.json")
    validate(digest(out / "kernel.so") == info["build"]["plugin_sha256"], "plugin changed")
    for name in PARTS:
        validate(digest(cache / f"onnx/{name}_model.onnx") == info["controls"][name]["source_sha256"],
                 "FP32 source changed")
    for name, expected in info["models"].items():
        validate(digest(out / name) == expected, f"{name} changed")
    return info


def recode(cache, out, nanoda):
    info = checked(cache, out)
    subprocess.run(["lake", "--wfail", "build", "Quantization.Linear"], cwd=ROOT, check=True)
    summary = {}
    for name, count in zip(PARTS, PROFILE, strict=True):
        cert = out / f"weights-{name}"
        source, target = out / f"{name}.signed.onnx", out / f"{name}.recode.onnx"
        cmd = [sys.executable, ROOT / "scripts/linear_recode.py", source, target, cert]
        if cert.is_dir():
            cmd.append("--verify")
        if nanoda:
            cmd.append("--nanoda")
        stats = json.loads(subprocess.check_output(cmd, text=True, cwd=ROOT))
        report = read_json(cert / "report.json")
        validate(stats["status"] == "proved" and stats["layers"] == count and
                 stats["weights"] == 2*info["controls"][name]["pairs"] and
                 stats["zero_points"] == info["controls"][name]["columns"] and
                 report["source_sha256"] == digest(source) and report["target_sha256"] == digest(target),
                 "weight certificate mismatch")
        summary[name] = dict(stats, **{k: report[k] for k in
                                      ("source_sha256", "target_sha256", "proof_sha256")})
        print(name, "verified", stats, flush=True)
    write_json(out / "weights.json", summary)
