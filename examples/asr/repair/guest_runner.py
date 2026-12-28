"""Run an ordinary ORT CPU graph on a Haswell-v2 guest. Normalize text on the host."""
from plan import dump, require
from common import PARTS, fingerprint, masks
from pathlib import Path
import sys

import numpy as np
from tokenizers import Tokenizer

import recognize as r


def run(cache, graphs, stock, work, route):
    require(route in ("signed", "repair", "recode"), "unknown stock path")
    models = [stock / f"{p}.onnx" if route == "repair" else graphs / f"{p}.{route}.onnx"
              for p in PARTS]
    enc, prefill, step = [r.session(model, cached=i == 2) for i, model in enumerate(models)]
    tok = Tokenizer.from_file(str(cache / "tokenizer.json"))
    mask = masks(cache)
    features = np.load(work / "features.npy", allow_pickle=False)
    require(features.shape == (6, 1, 80, 3000), "expected six precomputed features")
    for i, x in enumerate(features):
        hidden = r.features_to_hidden(enc, x)
        # The guest's text is discarded. Save scores and winning IDs for independent host checking.
        t = r.decode(hidden, prefill, step, mask, tok, str)
        np.save(work / f"{route}-{i}.npy", t.logits)
        dump(work / f"{route}-{i}.json",
             dict(tokens=t.tokens, features=fingerprint(x), hashes=dict(t.hashes, hidden=fingerprint(hidden))))
        print(route, "finished", i+1, "/", len(features), flush=True)


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:5]), sys.argv[5])
