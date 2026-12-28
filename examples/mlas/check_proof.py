"""Replay the Softmax and greedy decoding theorems in independent kernels."""

from pathlib import Path
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
from linear_replay import replay_module
from replay import invoke


def main():
    with tempfile.TemporaryDirectory(prefix="mlas-proof-") as tmp:
        path = Path(tmp)
        invoke("lean", "-DwarningAsError=true", "--root=examples/mlas",
               "-o", path / "Softmax.olean", HERE / "Softmax.lean")
        for name in ("threshold", "captured_exact", "row_effect"):
            print(replay_module("Softmax", f"Quantization.Mlas.{name}", path))
        for name in ("check_iff", "offset_lt", "Verdict.argmax", "unique"):
            print(replay_module("Quantization.Greedy", f"Quantization.Greedy.{name}", path))


if __name__ == "__main__":
    main()
