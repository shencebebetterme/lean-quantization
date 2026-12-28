#!/usr/bin/env python3
"""Recheck the complete score/label certificate offline, including independent kernel replay."""
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from replay import CONFIG, confirm


def replay_cohort(source):
    toolchain = (ROOT / "lean-toolchain").read_text().strip()
    with tempfile.TemporaryDirectory() as tmp:
        scratch = Path(tmp)
        env = os.environ.copy()
        env.setdefault("LEAN_NUM_THREADS", "4")
        env["LEAN_PATH"] = os.pathsep.join(map(str, (scratch, ROOT / ".lake/build/lib/lean")))
        shutil.copyfile(source, scratch / "Cohort.lean")
        (scratch / "config.json").write_text(json.dumps(CONFIG))

        def run(*args, **kwargs):
            print(f"Running {args[0]} on Optdigits.checked", flush=True)
            return subprocess.run(["elan", "run", toolchain, *args], cwd=scratch, env=env,
                                  check=True, timeout=1200, **kwargs)

        run("lean", "-DwarningAsError=true", "-o", "Cohort.olean", "Cohort.lean")
        run("leanchecker", "Cohort")
        root = "Optdigits.checked"
        with tempfile.TemporaryFile() as stream:
            export = run("leanexport", "Cohort", "--", root, stdout=stream, stderr=subprocess.PIPE)
            if export.stderr.strip():
                raise ValueError(export.stderr.decode(errors="replace")[:2000])
            stream.seek(0)
            confirm(stream, [root])
            stream.seek(0)
            output = run("nanoda_bin", "config.json", stdin=stream, stdout=subprocess.PIPE,
                         text=True).stdout
        match = re.search(r"Checked [1-9][0-9]* declarations with no errors", output)
        if not match:
            raise ValueError(f"incomplete Nanoda replay: {output[-1000:]}")
        print(f"Nanoda: {match[0]} (including dependencies)")


if __name__ == "__main__":
    replay_cohort(Path(__file__).with_name("Cohort.lean"))
