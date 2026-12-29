"""Negative control: permute rows across chunks while preserving both Arrow diffs."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from demo import require, run
from prediction_inputs import arrow_source


def swap(chunks, start):
    def replace(position, old, new):
        for chunk in chunks:
            if position < chunk["length"]:
                require(chunk["type"] == "int8" and chunk["validity"] is None, "unexpected column")
                data = bytearray.fromhex(chunk["data"])
                offset = chunk["offset"] + position
                require(data[offset] == old, "unexpected prediction to swap")
                data[offset] = new
                chunk["data"] = data.hex()
                return
            position -= chunk["length"]
        raise ValueError("row outside physical chunks")

    replace(start + 69, 8, 7)
    replace(start + 275, 7, 8)


def check_alignment(root, folder, work, env, toolchain):
    """Use the already compiled batch and predictions. Leave positive evidence intact."""
    arrow = root / "lean-apache-arrow/.lake/build/bin/arrow-slice"
    tools = ["elan", "run", toolchain, "lean", "-DwarningAsError=true"]
    with TemporaryDirectory() as tmp:
        other = Path(tmp)
        for key, rc in (("direct", 1), ("corrected", 0)):
            src, mutated = folder / f"{key}.json", other / f"{key}.json"
            obj = json.loads(src.read_bytes())
            require(obj["slices"] == [[7, 1797]], "unexpected reference slice")
            swap(obj["chunks"], 7)
            swap(obj["candidate"]["chunks"], 0)
            mutated.write_text(json.dumps(obj), encoding="utf-8")
            cmd = [arrow, "--diff-limit", "1797"]
            before = json.loads(run([*cmd, src], work, rc))
            after = json.loads(run([*cmd, mutated], work, rc))
            require(before == after, f"row swap affected {key} diff")
            proof = run([arrow, "--emit-lean", mutated], work, rc)
            dest = other / (key+"-proof")
            dest.mkdir()
            (dest / "Proof.lean").write_text(proof, encoding="utf-8")

        # The physical comparisons are true even after swapping both sides.
        (work / "SwappedViews.lean").write_text(arrow_source(other), encoding="utf-8")
        result = run([*tools, "-o", "SwappedViews.olean", "SwappedViews.lean"], work, env=env)
        require("sorryAx" not in result, "could not certify swapped comparisons")
        # Use the exact same model-to-column statements against the changed buffers.
        binding = (folder / "PredictionAudit.lean").read_text(encoding="utf-8")
        modified = binding.replace("import PredictionViews", "import SwappedViews")
        require(modified != binding, "missing import")
        (work / "SwappedAudit.lean").write_text(modified, encoding="utf-8")
        rejected = run([*tools, "SwappedAudit.lean"], work, expected=1, env=env)
        require(rejected.count("is false") == 2 and rejected.count("error:") == 2 and
                "Replay.cells (Direct.source.slice Direct.steps)" in rejected and
                "Replay.cells Direct.candidate" in rejected, f"unexpected rejection: {rejected[:600]}")
    print("Swapping predictions 69 and 275 kept both Arrow diffs. Lean rejected both model bindings.")
