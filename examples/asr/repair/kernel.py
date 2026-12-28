"""Compile generated, self-contained ASR certificates and optionally rerun two checkers."""
from plan import digest, dump, read, require
from evidence import ROOT
from pathlib import Path
import subprocess
import sys
import tempfile


def check(module, theorem, body, out, receipt, recorded, nanoda,
          *, axioms="[propext, Classical.choice, Quot.sound]"):
    require(out.resolve() != recorded.parent.resolve(), "choose a separate verification directory")
    out.mkdir(parents=True, exist_ok=True)
    (out / "verified.json").unlink(missing_ok=True)
    path = out / f"{module}.lean"
    path.write_text(body, encoding="utf-8")
    result = dict(root=theorem, proof_sha256=digest(path), **receipt)
    with tempfile.TemporaryDirectory() as tmp:
        cmd = ["lake", "env", "lean", "-DwarningAsError=true", "-R", out,
               "-o", Path(tmp) / f"{module}.olean", path]
        p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=900)
        (out / "lean.log").write_text(p.stdout + p.stderr)
        require(p.returncode == 0 and not p.stderr and
                f"'{theorem}' depends on axioms: {axioms}" in p.stdout,
                "certificate failed: " + (p.stderr + p.stdout)[:1000])
        if nanoda:
            sys.path.insert(1, str(ROOT / "scripts"))
            from linear_replay import replay_module
            result["independent"] = replay_module(module, theorem, Path(tmp))
    if recorded.exists():
        locked = read(recorded)
        require(all(locked[k] == v for k, v in result.items()), "certificate differs from release")
    dump(out / "verified.json", result)
    return result
