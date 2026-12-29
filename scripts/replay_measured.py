"""Check all recorded runtime positions and replay a byte-bound Lean certificate."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

from measured_record import RUNNERS, decode, require
from observed_table import DOMAIN, ROOT, ideal_outputs, solve


def disagreement(data, table, runners):
    for i, x in enumerate(data["inputs"]):
        expected = table[x + 128]
        for name, values in runners:
            if values[i] != expected:
                return dict(position=i, runtime=name, x=x, expected=expected, observed=values[i])
    return None


def verdict(data, ratio):
    edge = data["edge"]
    iz, oz = edge["input_zero_point"], edge["output_zero_point"]
    table = data["reference"][:256]
    different = [x for x, y, z in zip(DOMAIN, table, ideal_outputs(ratio, iz, oz), strict=True)
                 if y != z]
    report = dict(positions=len(data["inputs"]), ratio=str(ratio),
                  reference_vs_exact_ratio_inputs=different)
    bad = disagreement(data, table, [(k, data[k]) for k in RUNNERS])
    if bad:
        return dict(report, status="runtime_disagreement", first=bad)
    _, candidate, conflict = solve(table, iz, oz)
    arm = data["target"]
    if candidate is None:
        require(arm is None, "recorded target for a table with no legal profile")
        rows = [{"x": x, "y": table[x + 128]} for x in conflict]
        return dict(report, status="no_single_rescale", conflict_rows=rows)
    require(arm is not None, "a fitted record requires a measured TOSA target")
    require(all(arm[k] == v for k, v in candidate.items()), "recorded profile differs from qfit")
    bad = disagreement(data, table, [("tosa", arm["tosa"])])
    if bad:
        return dict(report, status="target_disagreement", first=bad, candidate=candidate)
    return dict(report, status="measured_fit", candidate=candidate)


def codes(values):
    # Two's-complement bytes, least significant byte first. Keep each
    # runtime's literal independent, even when all of them agreed.
    payload = bytes(x % 256 for x in reversed(values))
    return f"(decodeCodes {len(values)} 0x{payload.hex()})"


def certificate(raw, data, ratio, report):
    # Every interpolation is a digest, a checked integer or a list of checked
    # integers. Never copy version strings, paths or other text into Lean.
    edge, arm = data["edge"], data["target"]
    target = "none" if arm is None else f'some {codes(arm["tosa"])}'
    lines = [
        "import Quantization.MeasuredTrace",
        f"-- capture SHA-256 {hashlib.sha256(raw).hexdigest()}",
        "open Quantization Quantization.Measured",
        "namespace MeasuredReplay",
        "set_option maxRecDepth 16384",
        "set_option maxHeartbeats 8000000",
        f'def table : Vector Int 256 := #v{data["reference"][:256]}',
        "def trace : Measured.Trace :=",
        f'  ⟨{edge["shape"]}, {int(edge["input_scale_bits"], 16)}, {int(edge["output_scale_bits"], 16)},',
        f'   {edge["input_zero_point"]}, {edge["output_zero_point"]},',
        f'   {codes(data["inputs"])},',
        f'   {codes(data["reference"])},',
        f'   {codes(data["ORT_DISABLE_ALL"])},',
        f'   {codes(data["ORT_ENABLE_ALL"])},',
        f'   {target}⟩',
        f'theorem scale_ratio : scaleUnits trace.inputScale * {ratio.denominator} =',
        f'    scaleUnits trace.outputScale * {ratio.numerator} := by decide +kernel',
        "theorem exact_differences : Measured.differences table",
        f'    (Fit.ratio {ratio.numerator} {ratio.denominator} trace.iz trace.oz) =',
        f'    {report["reference_vs_exact_ratio_inputs"]} := by decide +kernel',
    ]
    status = report["status"]
    if status == "runtime_disagreement":
        lines.append("theorem checked : trace.sourceOK table = false := by decide +kernel")
    else:
        lines += [
            "theorem source : trace.sourceOK table = true := by decide +kernel",
            "theorem covered : ∀ x, Int8Value x → x ∈ trace.inputs := Trace.coverage source",
            "theorem observations : trace.reference = trace.inputs.map (lookup table) ∧",
            "    trace.disabled = trace.inputs.map (lookup table) ∧",
            "    trace.enabled = trace.inputs.map (lookup table) := Trace.source_rows source",
        ]
        if status == "no_single_rescale":
            xs = [row["x"] for row in report["conflict_rows"]]
            values = [row["y"] for row in report["conflict_rows"]]
            lines += [
                f"theorem conflict_values : ({xs} : List Int).map (lookup table) = {values} :=",
                "  by decide +kernel",
                f"theorem conflict_rows : trace.reject table {xs} = true := by decide +kernel",
                "theorem checked : ¬∃ s m, Fit.Solution (lookup table) trace.iz trace.oz m s :=",
                "  Trace.impossible conflict_rows",
            ]
        else:
            m, s = arm["multiplier"], arm["shift"]
            accepted = status == "measured_fit"
            lines += [f'theorem checked : trace.accept table {m} {s} = {str(accepted).lower()} :=',
                      "  by decide +kernel"]
            if accepted:
                lines += [
                    f"theorem solution : Fit.Solution (lookup table) trace.iz trace.oz {m} {s} :=",
                    "  Trace.solution checked",
                    "theorem deployment {i : Nat} {x : Int} (h : trace.inputs[i]? = some x) :",
                    f"    let y := clip (-128) 127 ((wordScale32 (x - trace.iz) {m} {s}).toInt + trace.oz)",
                    "    trace.reference[i]? = some y ∧ trace.disabled[i]? = some y ∧",
                    "    trace.enabled[i]? = some y ∧ trace.target.bind (·[i]?) = some y :=",
                    "  Trace.word_at checked h",
                    "#print axioms deployment",
                ]
    if "first" in report:
        fault = report["first"]
        i = fault["position"]
        row = {
            "reference": f"trace.reference[{i}]?",
            "ORT_DISABLE_ALL": f"trace.disabled[{i}]?",
            "ORT_ENABLE_ALL": f"trace.enabled[{i}]?",
            "tosa": f"trace.target.bind (·[{i}]?)",
        }[fault["runtime"]]
        lines += [
            f'theorem mismatch : trace.inputs[{i}]? = some ({fault["x"]}) ∧',
            f'    lookup table ({fault["x"]}) = {fault["expected"]} ∧',
            f'    {row} = some ({fault["observed"]}) ∧',
            f'    ({fault["observed"]} : Int) ≠ {fault["expected"]} := by decide +kernel',
        ]
    return "\n".join(lines + ["#print axioms checked", "end MeasuredReplay", ""]).encode()


def replay(proof, dest, required):
    save = False
    if dest is not None:
        try:
            with dest.open("rb") as stream:
                require(stream.read(len(proof) + 1) == proof,
                        "stored certificate does not match regenerated bytes")
        except FileNotFoundError:
            require(not required, "required certificate is missing")
            save = True
    # Only locally regenerated code reaches Lean. A supplied file is inert bytes.
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "Replay.lean"
        path.write_bytes(proof)
        run = subprocess.run(["lake", "env", "lean", "-DwarningAsError=true", path], cwd=ROOT,
                             capture_output=True, text=True, timeout=120)
        printed = any(f"'MeasuredReplay.checked' {message}" in run.stdout for message in
                      ("depends on axioms", "does not depend on any axioms"))
        if run.returncode != 0 or not printed or "sorryAx" in run.stdout:
            raise ValueError("Lean replay failed: " + (run.stdout + run.stderr)[:1500])
    if save:
        with dest.open("xb") as stream:
            stream.write(proof)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    for artifact in ("source", "probe", "target"):
        parser.add_argument("--" + artifact, type=Path, help=f"also check the {artifact} file digest")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--certificate", type=Path, help="write a new certificate or match an existing one")
    group.add_argument("--require-certificate", type=Path, help="require an existing matching certificate")
    args = parser.parse_args()
    try:
        with args.capture.open("rb") as stream:
            raw = stream.read(262145)
        require(len(raw) <= 262144, "capture exceeds 256 KiB")
        data, ratio = decode(raw, args.source, args.probe, args.target)
        report = verdict(data, ratio)
        proof = certificate(raw, data, ratio, report)
        replay(proof, args.require_certificate or args.certificate, args.require_certificate is not None)
    except (ValueError, OSError, RecursionError, subprocess.SubprocessError) as error:
        print(json.dumps({"error": str(error)}), file=sys.stderr)
        return 2
    print(json.dumps({**report, "kernel_replay": True}))
    return 0 if report["status"] == "measured_fit" else 1


if __name__ == "__main__":
    raise SystemExit(main())
