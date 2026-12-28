"""Run complete validation batches or the isolated signed tile on the guest."""
import argparse
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "mlas"))
from replay import session


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--plugin", type=Path)
    task = parser.add_mutually_exclusive_group()
    task.add_argument("--tile", action="store_true")
    task.add_argument("--sample", action="store_true")
    parser.add_argument("--optimized", action="store_true")
    args = parser.parse_args()
    runtime = session(args.model, args.plugin, threads=4, enable_all=args.optimized)
    if args.tile:
        with np.load(args.data, allow_pickle=False) as file:
            rows = file["activation"]
        if rows.dtype != np.uint8 or rows.shape != (16, 768):
            raise ValueError("expected 16 activation rows")
        scores = np.stack(runtime.run(["naive", "guarded"], {"activation": rows}))
        if scores.shape != (2, 16, 16) or scores.dtype != np.int32:
            raise ValueError("invalid matrix outputs")
        scores.tofile(args.dest)
        return
    if [m.name for m in runtime.get_outputs()] != ["logits"]:
        raise ValueError("expected one logit tensor")
    with np.load(args.data, allow_pickle=False) as file:
        x = dict(file)
    count = 16 if args.sample else 872
    if sorted(x) != ["attention_mask", "input_ids"] or any(
            values.shape != (count, 64) or values.dtype != np.int64 for values in x.values()):
        raise ValueError(f"expected {count} tokenized samples")
    with args.dest.open("wb") as stream:
        for i in range(0, count, 8):
            y, = runtime.run(None, {k: v[i:i+8] for k, v in x.items()})
            if y.shape != (8, 2) or y.dtype != np.float32 or not np.isfinite(y).all():
                raise ValueError("invalid classifier output")
            y.tofile(stream)
            if i % 80 == 0 or i+8 == count:
                print(f"{args.model.stem} {i+8}/{count}", flush=True)


if __name__ == "__main__":
    main()
