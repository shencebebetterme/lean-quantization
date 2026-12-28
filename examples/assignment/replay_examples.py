#!/usr/bin/env python3
"""Replay the embedded examples in Nanoda using the repository's export checks."""

import json
import os
from pathlib import Path
import re
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from replay import CONFIG, confirm, invoke

CASES = {
    "MiniLM": ("accepted", "adjacent", "chosen", "minimum", "unrestricted_zero"),
    "OddCut": ("accepted", "minimum", "vertex_only"),
    "ZeroProof": ("rewritten", "strict", "minimum", "obstruction", "impossible", "needs_cut"),
    "CoverProof": ("accepted", "gap", "minimum"),
    "ClauseProof": ("accepted", "gap", "minimum"),
}


def main():
    with tempfile.TemporaryDirectory() as directory:
        config = Path(directory) / "nanoda.json"
        config.write_text(json.dumps(CONFIG), encoding="utf-8")
        os.environ["LEAN_PATH"] = os.pathsep.join(
            filter(None, (directory, os.environ.get("LEAN_PATH"))))
        for module, lemmas in CASES.items():
            roots = [f"{module}.{name}" for name in lemmas]
            invoke("lean", "-DwarningAsError=true", "--root=examples/assignment",
                   "-o", Path(directory) / f"{module}.olean", f"examples/assignment/{module}.lean")
            with tempfile.TemporaryFile() as stream:
                invoke("leanexport", module, "--", *roots, stdout=stream)
                stream.seek(0)
                confirm(stream, roots)
                stream.seek(0)
                result = invoke("nanoda_bin", config, stdin=stream).decode()
            match = re.search(r"Checked ([0-9]+) declarations with no errors", result)
            if not match or int(match[1]) < len(roots):
                raise SystemExit(f"independent replay failed for {module}: {result[-1000:]}")
            print(f"{module}: confirmed {len(roots)} theorem records. {match[0]}")


if __name__ == "__main__":
    main()
