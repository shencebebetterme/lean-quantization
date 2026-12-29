#!/usr/bin/env python3
"""Run all four Lean suites, independent proof replay and a shared checkpoint."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from demo import HERE, QUANT, SIBLINGS, require
from runtime_env import setup

QWEN_SHA256 = "cdfc5310172fd41fa100c2003275a3447f322fd3ffd3ded0c383ade4e1caec4e"


def revision(path):
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=path, text=True).strip()
    if not (path / ".git").exists():
        return None
    return {"commit": git("rev-parse", "HEAD"), "modified": bool(git("status", "--porcelain"))}


def qwen(check, safe, env, output, local):
    """Read the pinned metadata once, then independently query an embedding row offline."""
    capture = output / "qwen.headers.json"
    cmd = [sys.executable, "examples/hub.py", "qwen7b"]
    if local is not None:
        with local.open("rb") as f:
            raw = f.read(1_000_001)
        require(hashlib.sha256(raw).hexdigest() == QWEN_SHA256, "unexpected Qwen header recording")
        capture.write_bytes(raw)
    mode = "--save-headers" if local is None else "--from-headers"
    inventory = json.loads(check("hub", safe, env, *cmd, "--list", mode, capture))
    require(hashlib.sha256(capture.read_bytes()).hexdigest() == QWEN_SHA256,
            "the captured Qwen metadata differs from the pinned recording")
    require(inventory["ok"] and inventory["source"] == "index_capture" and
            inventory["offline"] == (local is not None) and inventory["requested_bytes"] == 66616 and
            inventory["tensor_count"] == 339 and inventory["file_bytes"] == 15231271888 and
            len(inventory["tensors"]) == 339, "unexpected Hub result")
    name = "model.embed_tokens.weight"
    expected = next(t for t in inventory["tensors"] if t["name"] == name)
    row = json.loads(check("hub-row", safe, env, *cmd, "--from-headers", capture,
                           "--tensor", name, "--rows", "42", "1"))
    selection = row["selected"].pop("rows")
    require(row["offline"] and row["ok"] and row["selected"] == expected and
            selection["file_offsets"] == [310432, 317600] and selection["byte_count"] == 7168 and
            selection["http_range"] == "bytes=310432-317599", "unexpected Qwen embedding row")
    folder = output / "qwen"
    check("hub-proof", safe, env, sys.executable, "examples/certify.py", "--from-headers", capture,
          "--output", folder)
    audit = json.loads((folder / "audit.json").read_text())
    require(audit["capture_sha256"] == QWEN_SHA256 and
            all(audit[k] == inventory[k] for k in ("tensor_count", "shard_count", "data_bytes",
                                                  "declared_size", "requested_bytes")) and
            all(f"CertifiedCheckpoint.{name}" in audit["roots"] for name in
                ("checked", "statistics", "inventory", "owns", "minimal", "row42")),
            "the certificate must cover the complete Qwen inventory and embedding rows")


def verify(args, output):
    root = args.workspace.resolve()
    projects = [QUANT, *(root / name for name in SIBLINGS)]
    for path in projects:
        require((path / "scripts/check.sh").is_file(), f"Missing checkout under {path}")
    versions = {path.name: revision(path) for path in projects}
    base = os.environ.copy()
    base.setdefault("LEAN_NUM_THREADS", "4")
    base.update(PYTHON=sys.executable, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
                JAX_PLATFORMS="cpu", PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1")
    base.pop("PYTHONPATH", None)
    data, quant, rvv = setup(QUANT, root, args.cache.resolve(), base) if args.all else (base,) * 3
    steps = []

    def check(label, cwd, env, *cmd):
        print(f"  {label} ... ", end="", flush=True)
        log = output / (label + ".log")
        with log.open("wb") as fp:
            rc = subprocess.run(cmd, cwd=cwd, env=env, stdout=fp, stderr=subprocess.STDOUT).returncode
        text = log.read_text(errors="replace")
        if rc:
            print(f"FAILED (exit {rc})")
            raise SystemExit(text[-6000:])
        print("passed")
        steps.append(label)
        return text

    for path in projects:
        name = "arrow" if path.name == "lean-apache-arrow" else path.name.removeprefix("lean-")
        env = quant if path == QUANT else data
        extra = []
        if args.all and path != QUANT:
            extra.append("--pyarrow" if name == "arrow" else "--all")
        check(name, path, env, "./scripts/check.sh", *extra)
        replay = check(name + "-nanoda", path, env, env["PYTHON"], "scripts/replay.py")
        print("   ", replay.strip().splitlines()[-1])
    case = output / "trace"
    shared = check("joint", QUANT, base, sys.executable, HERE / "demo.py",
                   "--workspace", root, "--skip-build", "--output", case)
    print("\n".join(shared.strip().splitlines()[-4:]))
    if args.all:
        check("onnx-tosa", QUANT, quant, "./scripts/check-backends.sh")
        check("rvv", QUANT, rvv, sys.executable, "examples/rvv/check.py")
        check("duckdb", root / "lean-apache-arrow", data, data["PYTHON"], "scripts/duckdb_demo.py")
        check("joint-runtimes", QUANT, data, data["PYTHON"], HERE / "runtimes.py", case,
              "--workspace", root, "--quant-python", quant["PYTHON"])
        # Keep the portable models and exact changed decision list for inspection.
        if args.output:
            check("argmax-export", QUANT, quant, quant["PYTHON"], "examples/argmax/check.py",
                  "--output", output / "argmax")
            for label, env in (("tables", quant), ("rewrites", data), ("dictionary", data)):
                check(label + "-export", QUANT, env, env["PYTHON"], HERE / "exports.py",
                      label, output / label, "--workspace", root)
        if args.digits:
            data_args = ["--archive", args.archive.resolve()] if args.archive else ["--download"]
            print("  Checking all 1,797 labeled digit rows in the Lean kernel")
            check("classifier", QUANT, quant, quant["PYTHON"], "examples/digits/run.py",
                  *data_args, "--output", output / "digits")
            summary = check("classifier-pipeline", QUANT, data, data["PYTHON"], HERE / "digits.py",
                            output / "digits", "--workspace", root)
            print(summary.strip())
        else:
            check("cohort", QUANT, base, sys.executable, "examples/digits/replay_cohort.py")
    lab_args = [sys.executable, HERE / "showcase/refresh.py", "--check", "--case", case,
                "--workspace", root]
    if args.hub or args.hub_capture:
        qwen(check, root / "lean-safetensors", base, output, args.hub_capture)
        lab_args.extend(["--hub-report", output / "hub.log"])
    if args.digits:
        lab_args[0] = data["PYTHON"]
        lab_args.extend(["--digits-case", output / "digits"])
    check("showcase", QUANT, data if args.digits else base, *lab_args)
    require(versions == {path.name: revision(path) for path in projects},
            "A checkout changed during verification. Repeat on stable revisions.")
    manifest = {"toolchain": (QUANT / "lean-toolchain").read_text().strip(),
                "projects": versions, "steps": steps, "backends": args.all,
                "hub": args.hub or bool(args.hub_capture), "hub_offline": bool(args.hub_capture),
                "digits": args.digits}
    (output / "report.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Passed {len(steps)} steps across four projects")
    if args.output:
        print(f"Logs, report and test data in {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=QUANT.parent,
                        help="directory of the three sibling checkouts")
    parser.add_argument("--output", type=Path, help="new folder for per-step logs and artifacts")
    parser.add_argument("--all", action="store_true",
                        help="install missing optional runtimes in a user cache and run backend tests")
    hub = parser.add_mutually_exclusive_group()
    hub.add_argument("--hub", action="store_true", help="add the live Qwen header/index test")
    hub.add_argument("--hub-capture", type=Path, help="recheck a saved qwen.headers.json offline")
    parser.add_argument("--digits", action="store_true",
                        help="with --all, run the UCI classifier using a pinned download or --archive")
    parser.add_argument("--archive", type=Path, help="use this UCI ZIP for --digits without fetching it")
    cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    parser.add_argument("--cache", type=Path, default=cache / "lean-portfolio/ai-standards",
                        help="directory for optional backend environments and RISC-V tools")
    args = parser.parse_args()
    if args.digits and not args.all:
        parser.error("--digits requires --all")
    if args.archive and not args.digits:
        parser.error("--archive requires --digits")
    if args.output:
        args.output.mkdir(parents=True)
        verify(args, args.output.resolve())
    else:
        with tempfile.TemporaryDirectory() as tmp:
            verify(args, Path(tmp))


if __name__ == "__main__":
    main()
