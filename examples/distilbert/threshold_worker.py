"""Run the optimized model or an instrumented snapshot in the measured CPU environment."""
import argparse
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "mlas"))
from replay import session


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("optimize", "observe", "replace"))
    parser.add_argument("model", type=Path)
    parser.add_argument("batch", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    with np.load(args.batch, allow_pickle=False) as f:
        feed = dict(f)
    if args.stage == "optimize":
        run = session(args.model, threads=4, enable_all=True,
                      save_optimized=args.out / "optimized.onnx")
        logits, = run.run(None, feed)
        np.save(args.out / "logits.npy", logits)
        return
    # Preserve the captured graph. No second pass through ORT's optimizer.
    run = session(args.model, threads=4)
    if args.stage == "observe":
        np.savez(args.out / "prefix.npz", *run.run(None, feed))
        return
    for name in ("original", "swapped"):
        a = np.load(args.out / f"{name}.npy", allow_pickle=False)
        values = run.run(None, dict(feed, projected_input=a))
        np.savez(args.out / f"{name}.npz", *values)


if __name__ == "__main__":
    main()
