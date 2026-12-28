"""Replay the Softmax, channel order, captured column and greedy theorems."""

from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
from linear_replay import replay_module
from replay import invoke


def main():
    subprocess.run(["lake", "--wfail", "build", "Quantization.Choice", "Quantization.Pair.Zero"],
                   cwd=HERE.parents[1], check=True, stdout=sys.stderr)
    with tempfile.TemporaryDirectory(prefix="mlas-proof-") as tmp:
        path = Path(tmp)
        for module in ("Softmax", "Adjacent", "Boundaries", "Projection", "Choices", "OnePair",
                       "Correction", "Mercury", "Layouts", "Direct", "GuardTrace"):
            invoke("lean", "-DwarningAsError=true", "--root=examples/mlas",
                   "-o", path / f"{module}.olean", HERE / f"{module}.lean")
        for module, namespace, names in (
            ("Softmax", "Mlas", ("threshold", "captured_exact", "row_effect")),
            ("Adjacent", "Mlas.Adjacent", ("difference", "at_zero")),
            ("Boundaries", "Mlas.Boundaries", ("nearest", "replay", "captured", "double_rounding")),
            ("Projection", "Mlas.Projection", ("offsets", "sound")),
            ("Choices", "Mlas.Choices", ("offsets", "sound", "first", "swing")),
            ("OnePair", "Mlas.OnePair", ("spec", "minimum", "difference", "equal_iff")),
            ("OnePair", "Mlas.OnePair.Guard", ("mask_spec", "trigger", "centered", "row", "either",
                                               "ranges", "repair", "correct", "threshold")),
            ("OnePair", "Mlas.OnePair.Full", ("sparse", "offsets", "all_outputs")),
            ("Correction", "Mlas.Correction", ("one_bound", "bounds", "remaining", "step", "support", "offsets",
                                              "zero_row", "qwen_zero_cell")),
            ("Mercury", "Mlas.Mercury", ("sound", "centered", "defects", "one_cell", "offsets",
                                        "record_valid", "unrestricted", "answers")),
            ("Layouts", "Mlas.Layouts", ("sound", "pattern", "hits", "reversal")),
            ("Direct", "Mlas.Direct", ("sound", "offsets", "centered", "one_cell", "unrestricted",
                                      "selected", "answers", "direct")),
            ("GuardTrace", "Mlas.GuardTrace", ("sound", "offsets", "centered_iff", "support_iff",
                                               "windows", "location", "single", "verified",
                                               "record_valid", "robust")),
            ("Quantization.Pair.Order", "Order", ("permutation_lower", "accept_minimum", "from_bytes",
                                                 "from_clean_bytes")),
            ("Quantization.Greedy", "Greedy", ("check_iff", "offset_lt", "Verdict.argmax", "unique")),
            ("Quantization.Greedy", "Greedy.Rows", ("rank_le", "read_eq", "offset_lt", "check_iff",
                                                       "stream", "stream_unique")),
        ):
            for name in names:
                print(replay_module(module, f"Quantization.{namespace}.{name}", path), flush=True)


if __name__ == "__main__":
    main()
