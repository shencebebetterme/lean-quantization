"""Check per-axis INT8 QDQ across Transpose and replay a byte-bound Lean certificate."""

import argparse
from fractions import Fraction
import hashlib
import itertools
import json
from pathlib import Path
import subprocess
import sys
import tempfile

from axis_record import ROOT, RUNNERS, RUNS, SIDES, axis, load, output_shape, require, validate


def positions(plan):
    """Walk the output tensor in row order. Invert perm independently of Lean's pack/unpack."""
    shape, perm = plan["shape"], plan["perm"]
    source = axis(plan["source"], len(shape))
    target = axis(plan["target"], len(shape))
    for coord in itertools.product(*(range(n) for n in output_shape(plan))):
        src = [0] * len(perm)
        for dim, value in zip(perm, coord, strict=True):
            src[dim] = value
        offset = 0
        for n, value in zip(shape, src, strict=True):
            offset = offset * n + value
        yield offset, src[source], coord[target]


def qdq(q, channel, value):
    step, zero = q["steps"][channel], q["zeros"][channel]
    code = max(-128, min(127, round(Fraction(value, step)) + zero))
    return code, (code - zero) * step


def words(frame):
    return list(zip(frame["q"], frame["dq"], strict=True))


def verdict(data):
    plan = data["plan"]
    rank = len(plan["shape"])
    source = axis(plan["source"], rank)
    target = axis(plan["target"], rank)
    expected = plan["perm"].index(source)
    reads = list(positions(plan))
    report = dict(positions=len(reads), source_axis=source, target_axis=target, expected_axis=expected,
                  misrouted=sum(a != b for _, a, b in reads), runtime_mismatches=0)
    error = None
    if target != expected:
        error = "axis_mismatch"
    else:
        for field in ("steps", "zeros"):
            pairs = zip(plan["source"][field], plan["target"][field], strict=True)
            for k, (a, b) in enumerate(pairs):
                if a != b:
                    error = "channel_parameter_mismatch"
                    report.setdefault("first_parameter_mismatch", dict(
                        field=field, channel=k, source=a, target=b))
    for name in RUNS:
        run = data[name]
        for side, channel in zip(SIDES, (1, 2), strict=True):
            for mode in RUNNERS:
                for j, observed in enumerate(words(run[side][mode])):
                    i, lane = reads[j][0], reads[j][channel]
                    actual = qdq(plan[side], lane, run["input"][i])
                    if observed != actual:
                        report["runtime_mismatches"] += 1
                        report.setdefault("first_runtime_mismatch", dict(
                            run=name, side=side, mode=mode, index=j, expected=actual, observed=observed))
        before, after = (run[s]["reference"] for s in SIDES)
        for field in ("q", "dq"):
            diff = [j for j, (a, b) in enumerate(zip(before[field], after[field], strict=True)) if a != b]
            report[f"{name}_{field}_differences"] = len(diff)
            if diff and field == "dq":
                j = diff[0]
                i, a, b = reads[j]
                report.setdefault("first_dq_difference", dict(
                    run=name, index=j, input_index=i, input=run["input"][i],
                    source_channel=a, target_channel=b, source=before[field][j], target=after[field][j]))
    if report["runtime_mismatches"]:
        error = "runtime_mismatch"
    return dict(report, accepted=error is None, error=error)


def quantizer(q):
    attr = "none" if q["axis"] is None else f'some ({q["axis"]})'
    return f'⟨{attr}, {q["steps"]}, {q["zeros"]}⟩'


def readings(ys):
    return "⟨" + ",\n     ".join(str(words(ys[mode])) for mode in RUNNERS) + "⟩"


def recording(run):
    return f'⟨{run["input"]},\n    {readings(run["source"])},\n    {readings(run["target"])}⟩'


def refusal(report):
    lines = [
        "theorem rejected : sample.check = false := by decide +kernel",
        "theorem legal : sample.plan.legal = true := by decide +kernel",
        "theorem different : ¬sample.Preserves := by",
        "  intro h",
        "  exact Bool.false_ne_true (rejected.symm.trans ((Trace.check_iff legal).mpr h))",
    ]
    if report["runtime_mismatches"]:
        first = report["first_runtime_mismatch"]
        run, j = first["run"], first["index"]
        mode = dict(zip(RUNNERS, ("reference", "disabled", "enabled"), strict=True))[first["mode"]]
        side = first["side"]
        op = "before" if side == "source" else "after"
        lines += [
            "theorem discrepancy :",
            f"    sample.{run}.{side}.{mode}[{j}]? = some {first['observed']} ∧",
            f"    sample.plan.{op} sample.{run}.read {j} = {first['expected']} ∧",
            f"    ({first['observed']} : Word) ≠ {first['expected']} := by decide +kernel",
        ]
        return lines
    lines.append("theorem ownGraphs : sample.measured = true := by decide +kernel")
    if report["error"] == "axis_mismatch":
        lines += [
            "theorem wrongAxis : sample.plan.layout.perm[sample.plan.targetDim]? ≠",
            "    some sample.plan.sourceDim := by decide +kernel",
        ]
    else:
        first = report["first_parameter_mismatch"]
        field, k = first["field"], first["channel"]
        lines += [
            "theorem wrongParameter :",
            f"    sample.plan.source.{field}[{k}]? = some ({first['source']}) ∧",
            f"    sample.plan.target.{field}[{k}]? = some ({first['target']}) ∧",
            f"    ({first['source']} : Int) ≠ {first['target']} := by decide +kernel",
        ]
    if not report["calibration_dq_differences"]:
        lines += [
            "theorem sameCalibration :",
            "    sample.calibration.source.reference.map Prod.snd =",
            "      sample.calibration.target.reference.map Prod.snd := by decide +kernel",
        ]
    if "first_dq_difference" in report:
        first = report["first_dq_difference"]
        run, j = first["run"], first["index"]
        lines += [
            "theorem separation :",
            f"    sample.plan.layout.read {j} = {first['input_index']} ∧",
            f"    sample.{run}.read {first['input_index']} = {first['input']} ∧",
            f"    sample.plan.sourceLane {j} = {first['source_channel']} ∧",
            f"    sample.plan.targetLane {j} = {first['target_channel']} ∧",
            f"    (sample.{run}.source.reference[{j}]?).map Prod.snd = some ({first['source']}) ∧",
            f"    (sample.{run}.target.reference[{j}]?).map Prod.snd = some ({first['target']}) ∧",
            f"    (sample.plan.before sample.{run}.read {j}).2 ≠",
            f"      (sample.plan.after sample.{run}.read {j}).2 := by decide +kernel",
        ]
    return lines


def certificate(raw, data, report):
    # No user-supplied strings or paths are interpolated. Only the SHA-256,
    # validated integers, and names fixed by this issuer can enter the proof.
    p = data["plan"]
    lines = [
        "import Quantization.QAxis",
        f"-- capture SHA-256 {hashlib.sha256(raw).hexdigest()}",
        "open Quantization.QAxis",
        "namespace AxisReplay",
        "set_option maxRecDepth 32768",
        "set_option maxHeartbeats 16000000",
        "def sample : Trace :=",
        f'  ⟨⟨⟨{p["shape"]}, {p["perm"]}⟩, {quantizer(p["source"])}, {quantizer(p["target"])}⟩,',
        f'   {recording(data["calibration"])},',
        f'   {recording(data["probe"])}⟩',
        "theorem axes :",
        f"    sample.plan.sourceDim = {report['source_axis']} ∧",
        f"    sample.plan.targetDim = {report['target_axis']} ∧",
        f"    sample.plan.layout.perm[{report['expected_axis']}]? =",
        "      some sample.plan.sourceDim := by decide +kernel",
        "theorem counts :",
        f"    sample.plan.layout.output.prod = {report['positions']} ∧",
        f"    sample.plan.misrouted = {report['misrouted']} ∧",
        f"    sample.calibration.changes Prod.fst = {report['calibration_q_differences']} ∧",
        f"    sample.calibration.changes Prod.snd = {report['calibration_dq_differences']} ∧",
        f"    sample.probe.changes Prod.fst = {report['probe_q_differences']} ∧",
        f"    sample.probe.changes Prod.snd = {report['probe_dq_differences']} := by decide +kernel",
    ]
    if report["accepted"]:
        lines += [
            "theorem checked : sample.check = true := by decide +kernel",
            "theorem result : sample.Preserves := Trace.sound checked",
            "#print axioms result",
        ]
    else:
        lines += refusal(report)
        lines.append("#print axioms rejected")
    return ("\n".join(lines + ["end AxisReplay", ""])).encode()


def replay(proof, dest, required):
    if required:
        try:
            with dest.open("rb") as stream:
                require(stream.read(len(proof) + 1) == proof, "certificate mismatch")
        except FileNotFoundError as error:
            raise ValueError("certificate mismatch (file missing)") from error
    # Only this invocation's generated bytes are compiled, even on --verify.
    with tempfile.TemporaryDirectory() as tmp:
        local = Path(tmp) / "Replay.lean"
        local.write_bytes(proof)
        result = subprocess.run(["lake", "env", "lean", "--trust=0", "-s64000",
                                 "-DwarningAsError=true", local], cwd=ROOT, timeout=120,
                                capture_output=True, text=True)
        if result.returncode or "'AxisReplay." not in result.stdout or "sorryAx" in result.stdout:
            raise ValueError("Lean replay failed: " + (result.stdout + result.stderr)[:1500])
    if dest is not None and not required:
        with dest.open("xb") as stream:
            stream.write(proof)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("record", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", type=Path, help="issue to a new file")
    mode.add_argument("--verify", type=Path, help="require an exact byte match and replay in Lean")
    args = parser.parse_args()
    try:
        raw, data = load(args.record)
        validate(data)
        report = verdict(data)
        replay(certificate(raw, data, report), args.verify or args.write, args.verify is not None)
    except (ValueError, OSError, RecursionError, subprocess.SubprocessError) as error:
        print(json.dumps({"error": str(error)}), file=sys.stderr)
        return 2
    print(json.dumps(dict(report, kernel_replay=True), sort_keys=True))
    return 0 if report["accepted"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
