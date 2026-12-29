#!/usr/bin/env python3
"""Replay an int8 checkpoint rewrite against all four Lean projects, offline."""

import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
QUANT = HERE.parents[1]
SIBLINGS = ("lean-safetensors", "lean-apache-arrow", "lean-stablehlo")
sys.path.insert(0, str(QUANT / "scripts"))
from replay import CONFIG, confirm


def require(ok, message):
    if not ok:
        raise ValueError(message)


def fixture(work):
    fields = {
        "version": {"dtype": "I32", "shape": [], "data_offsets": [0, 4]},
        "codes": {"dtype": "I8", "shape": [260], "data_offsets": [4, 264]},
    }
    header = json.dumps(fields, separators=(",", ":")).encode()
    header += b" " * (-len(header) % 8)
    payload = struct.pack("<i2b256b2b", 1, 56, -7, *range(-128, 128), 75, 22)
    path = work / "codes.safetensors"
    path.write_bytes(struct.pack("<Q", len(header)) + header + payload)
    return path, payload


def run(args, work, expected=0, env=None):
    result = subprocess.run(args, cwd=work, text=True, stdout=subprocess.PIPE, env=env)
    if result.returncode != expected:
        raise SystemExit(f"{args[0]} exited {result.returncode}, expected {expected}\n{result.stdout[:2000]}")
    return result.stdout


def arrow_certificate(root, snapshot, diff):
    """Independently recheck the complete physical comparison in lean-apache-arrow."""
    folder = snapshot.with_name(snapshot.stem + "-proof")
    project = root / "lean-apache-arrow"
    cmd = [sys.executable, project / "scripts/certify.py", snapshot, "--output", folder]
    report = json.loads(run(cmd, project, expected=int(bool(diff["mismatch_count"]))))
    require(report == json.loads((folder / "report.json").read_text(encoding="utf-8")) and
            report["matches"] == (diff["mismatch_count"] == 0) and report["diff"] == diff and
            report["snapshot_sha256"] == hashlib.sha256(snapshot.read_bytes()).hexdigest() and
            report["proof_sha256"] == hashlib.sha256((folder / "Proof.lean").read_bytes()).hexdigest(),
            f"unexpected Arrow certificate for {snapshot.name}")
    require(report["roots"] == ["ArrowCase." + n for n in
            ("slice", "statistics", "checked", "positions", "decision")] and report["declarations"] >= 5,
            f"missing replay evidence for {snapshot.name}")
    print(f"{snapshot.name}: proved {diff['mismatch_count']} differences across "
          f"{diff['expected_length']} selected Arrow rows", flush=True)
    return report


def independent(work, env, toolchain, modules, roots):
    tools = ["elan", "run", toolchain]
    (work / "Joint.lean").write_text("".join(f"import {mod}\n" for mod in modules))
    run([*tools, "lean", "-o", "Joint.olean", "Joint.lean"], work, env=env)
    config = work / "nanoda.json"
    config.write_text(json.dumps(CONFIG))
    with tempfile.TemporaryFile() as stream:
        proc = subprocess.run([*tools, "leanexport", "Joint", "--", *roots], cwd=work,
                              env=env, stdout=stream, stderr=subprocess.PIPE, check=True)
        require(not proc.stderr.strip(), proc.stderr[:500])
        stream.seek(0)
        confirm(stream, roots)
        stream.seek(0)
        proc = subprocess.run([*tools, "nanoda_bin", config], cwd=work, env=env,
                              stdin=stream, stdout=subprocess.PIPE, check=True, text=True)
        require("declarations with no errors" in proc.stdout, proc.stdout[-500:])
        print("Nanoda:", proc.stdout.strip().splitlines()[-1])


def setup_lean(root, work, build):
    projects = (QUANT, *(root / name for name in SIBLINGS))
    toolchain = (QUANT / "lean-toolchain").read_text().strip()
    env = dict(os.environ)
    env.setdefault("LEAN_NUM_THREADS", "4")
    for directory in projects:
        tc = directory / "lean-toolchain"
        require(tc.exists(), f"Missing checkout: {directory}")
        require(tc.read_text().strip() == toolchain, f"Toolchain mismatch: {directory}")
        if build:
            subprocess.run(["lake", "build"], cwd=directory, env=env, check=True)
    env["LEAN_PATH"] = os.pathsep.join(map(str, [work, *(p / ".lake/build/lib/lean" for p in projects)]))
    dirs = [p / ".lake/build/bin" for p in projects]
    return env, toolchain, dirs


def replay(root, work, build=True):
    env, toolchain, dirs = setup_lean(root, work, build)
    audit, safe, arrow, shlo = [d / bin_name for d, bin_name in zip(
        dirs, ("qaudit", "safetensors-check", "arrow-slice", "shlo-check"))]
    for src in ("Pipeline.lean", "Execute.lean", "layout.json"):
        shutil.copyfile(HERE / src, work / src)
    path, payload = fixture(work)
    report = json.loads(run([safe, "--json", "--list", path], work))
    tensor = next(t for t in report["tensors"] if t["name"] == "codes")
    begin, end = tensor["data_offsets"]
    require(tensor["dtype"] == "I8" and (begin, end) == (4, 264), "wrong tensor metadata")
    # The same prefix paired with a truncated file must be rejected.
    short = work / "truncated.safetensors"
    short.write_bytes(path.read_bytes()[:-1])
    require(json.loads(run([safe, "--json", short], work, 1))["code"] == "truncated",
            "expected a diagnostic for a missing payload byte")
    snapshot = {"column": {"type": "int8", "data": payload.hex(),
                           "offset": begin, "length": end - begin},
                "slices": [[1, 258], [1, 256]]}
    (work / "slice.json").write_text(json.dumps(snapshot))
    sliced = json.loads(run([arrow, "slice.json"], work))
    require(sliced["offset"] == 6 and sliced["values"] == list(range(-128, 128)),
            "the Arrow view selected the wrong physical bytes")

    verdict = json.loads(run([shlo, "--limit", "0", "layout.json"], work))
    require(verdict["status"] == "equivalent" and verdict["output_shape"] == [16, 16],
            "the layout rewrite was not verified")
    cert = run([shlo, "--emit-lean", "--limit", "0", "layout.json"], work)
    (work / "LayoutCase.lean").write_text(cert)
    lean = ["elan", "run", toolchain, "lean", "-DwarningAsError=true"]
    for mod in ("Pipeline", "LayoutCase"):
        log = run([*lean, "-o", f"{mod}.olean", f"{mod}.lean"], work, env=env)
        require("sorryAx" not in log, "unresolved proof obligation")
        print(log, end="")
    run(["elan", "run", toolchain, "leanchecker", "Pipeline", "LayoutCase"], work, env=env)
    roots = ["checked", *("Deployment.Source." + name for name in
                          ("accepted", "address", "decode_eq", "deployment", "trace_mismatch"))]
    independent(work, env, toolchain, ["Pipeline", "LayoutCase"], roots)
    table = json.loads(run([*lean, "--run", "Execute.lean", path], work, env=env))
    with (work / "trace.csv").open("w", newline="") as trace:
        writer = csv.writer(trace)
        writer.writerow(("payload_offset", "signed_input", "onnx", "tosa", "repaired_rvv"))
        writer.writerows(table)

    params = ["1073741824", "31", "0", "0"]
    cli = list(csv.DictReader(io.StringIO(run([audit, "rows", *params], work))))
    require(len(table) == len(cli) == 256, "incomplete output")
    for i, (x, row, result) in enumerate(zip(sliced["values"], cli, table)):
        reference = [sliced["offset"] + i, x, round(x / 2), (x + 1) // 2, round(x / 2)]
        exported = [sliced["offset"] + i, *(int(row[k]) for k in ("x", "onnx", "tosa", "corrected"))]
        require(result == reference == exported, f"divergence at [row, col] = {divmod(i, 16)}")
    bad = [row for row in table if row[2] != row[3]]
    require([r[1] for r in bad] == list(range(-127, 128, 4)), "unexpected mismatch set")
    address, x, onnx, tosa, rvv = table[125]
    absolute = report["requested_bytes"] + address
    require(path.read_bytes()[absolute] == x % 256, "wrong source address")
    print(f"Payload [{begin}, {end}) -> slice [6, 262) -> 4x8x8 -> 16x16")
    print(f"Output [7, 13] reads file byte {absolute}, payload byte {address}, x={x}")
    print(f"ONNX {onnx}, direct TOSA {tosa}, repaired RVV {rvv}")
    print(f"PASS  256 addresses checked, direct differences {len(bad)}, repaired differences 0")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=QUANT.parent,
                        help="directory containing the three other checkouts")
    parser.add_argument("--output", type=Path, help="new directory to keep the fixture and trace")
    parser.add_argument("--skip-build", action="store_true", help="reuse current Lake builds")
    args = parser.parse_args()
    if args.output is not None:
        work = args.output.resolve()
        work.mkdir()
        replay(args.workspace.resolve(), work, not args.skip_build)
    else:
        with tempfile.TemporaryDirectory() as tmp:
            replay(args.workspace.resolve(), Path(tmp), not args.skip_build)


if __name__ == "__main__":
    main()
