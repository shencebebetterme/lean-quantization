"""Live CPU differential tests over permutations, channel parameters and boundary shapes."""

import argparse
from itertools import permutations
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from axis_record import require
from capture_axis import capture, encode, examples
from qdq_axis import verdict


def layouts():
    for rank in range(2, 5):
        for perm in permutations(range(rank)):
            for src in range(rank):
                yield list(perm), src
    yield [0, 4, 1, 2, 3], 4
    yield [2, 5, 4, 0, 3, 1], 3


def cases():
    for index, (perm, src) in enumerate(layouts()):
        rank, dst = len(perm), perm.index(src)
        s = dict(axis=src - rank if index % 2 else src,
                 steps=[1 << (index % 9), 1 << ((index + 3) % 9)],
                 zeros=[(7 * index) % 256 - 128, 127 - (17 * index) % 256])
        for good in (True, False):
            target = dst if good else (dst + 1) % rank
            raw = None if target == 1 else target - rank if index % 3 else target
            plan = dict(shape=[2] * rank, perm=perm, source=s, target=dict(s, axis=raw))
            n = 2 ** rank
            yield dict(plan=plan, calibration=[(k - n // 2) * 16 for k in range(n)],
                       probe=[-32768, 32767] + [(-1)**k * (k + index) for k in range(n - 2)]), (
                           None if good else "axis_mismatch")
    # Vary one parameter vector at a time at the maximum channel count.
    q = dict(axis=-2, steps=[1 << (i % 9) for i in range(64)], zeros=list(range(-32, 32)))
    for field in (None, "steps", "zeros"):
        target = dict(q, axis=None)
        if field:
            target[field] = target[field][::-1]
        plan = dict(shape=[64, 1], perm=[1, 0], source=q, target=target)
        yield dict(plan=plan, calibration=[0] * 64,
                   probe=[-32768, 32767] * 32), "channel_parameter_mismatch" if field else None
    # The numerical control in tests/QAxis.lean, evaluated by all three engines.
    q = dict(axis=0, steps=[2, 2], zeros=[-5, -5])
    yield dict(plan=dict(shape=[2, 2], perm=[1, 0], source=q, target=q),
               calibration=[1, 2, 3, 4], probe=[-32768, -3, 5, 32767]), "axis_mismatch"


def replay(raw, out, expected, index):
    record = out / "live.json"
    record.write_bytes(raw)
    proof = out / f"Case{index}.lean"
    for mode in ("--write", "--verify"):
        run = subprocess.run([sys.executable, "-S", "scripts/qdq_axis.py", record, mode, proof],
                             cwd=ROOT, text=True, capture_output=True, timeout=150)
        require(run.returncode == int(expected is not None), (run.stdout, run.stderr))
        reply = json.loads(run.stdout)
        require(reply["error"] == expected and reply["kernel_replay"], reply)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all-certificates", action="store_true", help="issue and verify every sweep case")
    args = parser.parse_args()
    count = failures = slots = replays = 0
    with tempfile.TemporaryDirectory() as tmp:
        area = Path(tmp)
        fresh = area / "capture"
        command = [sys.executable, "scripts/capture_axis.py", fresh]
        subprocess.run(command, cwd=ROOT, check=True)
        retry = subprocess.run(command, cwd=ROOT, capture_output=True)
        require(retry.returncode == 2 and b"expected empty output directory" in retry.stderr,
                "producer accepted a nonempty directory")
        for name in examples():
            path = Path(f"{name}.json")
            require((fresh / path).read_bytes() == (ROOT / "examples/axis" / path).read_bytes(),
                    f"{name} capture changed")
        for case, error in cases():
            data = capture(case)
            report = verdict(data)
            size = math.prod(case["plan"]["shape"])
            require(report["error"] == error and report["runtime_mismatches"] == 0, report)
            require(report["misrouted"] == (size // 2 if error == "axis_mismatch" else 0), report)
            q = case["plan"]["source"]
            repeated = len(set(zip(q["steps"], q["zeros"], strict=True))) == 1
            if repeated:
                require(error == "axis_mismatch", report)
                require(all(report[k] == 0 for k in report if k.endswith("_differences")), report)
            if error == "channel_parameter_mismatch":
                # Reversing 64 powers of two with period nine leaves both endpoints at 1.
                if q["steps"] != case["plan"]["target"]["steps"]:
                    first = dict(field="steps", channel=1, source=2, target=256)
                else:
                    first = dict(field="zeros", channel=0, source=-32, target=31)
                require(report["first_parameter_mismatch"] == first, report)
            if args.all_certificates or size == 64 or repeated:
                replay(encode(data), area, error, count)
                replays += 1
            count += 1
            failures += error is not None
            slots += 12 * size
            if args.all_certificates and count % 40 == 0:
                print(f"Verified {count} graph pairs", flush=True)
        # Custom case generation may use only the typed plan and two inputs.
        custom = area / "plan.json"
        custom.write_text(json.dumps(examples()["nhwc"]))
        subprocess.run([sys.executable, "scripts/capture_axis.py", area / "custom", "--case", custom],
                       cwd=ROOT, check=True)
        require((area / "custom/custom.json").read_bytes() == (fresh / "nhwc.json").read_bytes(),
                "custom plan failed to reproduce the NHWC capture")
        bad = examples()["nhwc"]
        bad["plan"]["target"]["axis"] = "1>(X, Scale, Zero)"
        custom.write_text(json.dumps(bad))
        invalid = subprocess.run([sys.executable, "scripts/capture_axis.py", area / "bad", "--case", custom],
                                 cwd=ROOT, capture_output=True)
        require(invalid.returncode == 2 and not (area / "bad").exists(), "untyped axis accepted")
    print(f"QDQ transpose sweep: {count} pairs, {failures} refused, {count * 12} executions, "
          f"{slots} (Q, DQ) pairs checked against Fraction, {replays} certificates issued and verified")


if __name__ == "__main__":
    main()
