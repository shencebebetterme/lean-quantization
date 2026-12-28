"""Recheck both MobileNet certificates using the standalone Nanoda checker."""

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
from replay import CONFIG, confirm, invoke

ROOTS = """import Proof
import Sensitivity
import Lean
open Lean
run_cmd do
  let env ← getEnv
  for (name, info) in env.constants do
    if info.isTheorem && !name.isInternal && !isPrivateName name && (`MobileNet).isPrefixOf name then
      IO.println name.toString
"""


def main():
    subprocess.run(["lake", "--wfail", "build", "Quantization.LiteGraph", "Quantization.ArgMax"],
                   cwd=ROOT, check=True)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        (path / "Both.lean").write_text(ROOTS, encoding="utf-8")
        os.environ["LEAN_PATH"] = os.pathsep.join(filter(None, (tmp, os.environ.get("LEAN_PATH"))))
        for name in ("Proof", "Sensitivity", "Both"):
            source = path / f"{name}.lean"
            if name != "Both":
                shutil.copyfile(Path(__file__).with_name(source.name), source)
            output = invoke("lean", "-DwarningAsError=true", "-R", tmp,
                            "-o", source.with_suffix(".olean"), source)
        roots = sorted(output.decode().splitlines())
        required = {"MobileNet.all_layers", "MobileNet.same_prediction", "MobileNet.topology",
                    "MobileNet.every_patch", "MobileNet.lane_changes", "MobileNet.measured_winners",
                    "MobileNet.Sensitivity.valid", "MobileNet.Sensitivity.winner",
                    "MobileNet.Sensitivity.totals"}
        if not required.issubset(roots) or any(not r.startswith("MobileNet.") for r in roots):
            raise SystemExit("unexpected MobileNet root list")
        config = path / "nanoda.json"
        config.write_text(json.dumps(CONFIG), encoding="utf-8")
        with tempfile.TemporaryFile() as stream:
            invoke("leanexport", "Both", "--", *roots, stdout=stream)
            stream.seek(0)
            confirm(stream, roots)
            stream.seek(0)
            result = invoke("nanoda_bin", str(config), stdin=stream).decode()
        match = re.search(r"Checked ([0-9]+) declarations with no errors", result)
        if not match or int(match[1]) < len(roots):
            raise SystemExit(f"incomplete Nanoda replay: {result[-1000:]}")
        print(f"MobileNet: {len(roots)} theorem roots including generated lemmas")
        print(f"Nanoda: {match[0]}")


if __name__ == "__main__":
    main()
