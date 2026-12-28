"""One batched invocation of isolated projection operators. Safe to run as a QEMU guest."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"mlas"))
from replay import session


def run(root, output, engine="model", library=None, optimized=False):
    manifest = json.loads((root/"manifest.json").read_text())
    runtime = session(root/(engine+".onnx"), library, threads=4, enable_all=optimized)
    with np.load(root/"inputs.npz", allow_pickle=False) as f:
        feeds = dict(f)
    results = runtime.run(None, feeds)
    sites = len(manifest["cases"])
    expected = [f"__census_{k}" for k,_ in manifest["quantizers"]]
    if len(results) != sites+3*len(expected):
        raise RuntimeError("checker output count mismatch")
    for i, name in enumerate(expected):
        a, scale, zero = results[sites+3*i:sites+3*i+3]
        if not (scale.shape == zero.shape == () and float(scale) == 1 and int(zero) == 255
                and a.dtype == np.uint8 and np.array_equal(a, feeds[name]+255)):
            raise RuntimeError("DynamicQuantizeLinear probe failed")
    with output.open("xb") as f:
        for result, site in zip(results[:sites], manifest["cases"], strict=True):
            if result.dtype != np.dtype("<i4") or result.shape != (site["rows"], site["n"]):
                raise RuntimeError("wrong i32 projection shape")
            result.tofile(f)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--engine", choices=["model","raw","dnnl"], default="model")
    parser.add_argument("--library", type=Path)
    parser.add_argument("--optimized", action="store_true")
    run(**vars(parser.parse_args()))
