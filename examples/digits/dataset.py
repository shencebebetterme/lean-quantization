"""Pinned UCI Optdigits inputs and a deterministic, training-only calibration."""
import hashlib
from io import BytesIO
from pathlib import Path
import time
import urllib.error
import urllib.request
from zipfile import ZipFile

import numpy as np

DOI = "https://doi.org/10.24432/C50P49"
ZIP = "https://archive.ics.uci.edu/static/public/80/optical+recognition+of+handwritten+digits.zip"
DIGEST = "0d7b054fea010270e9b3f06411c654c5e59547732ad626381980baffe0a23fb0"
LIMIT = 1_000_000
NOTICE = f"""E. Alpaydin & C. Kaynak (1998). Optical Recognition of Handwritten Digits.
UCI Machine Learning Repository. {DOI}
Dataset license CC BY 4.0 https://creativecommons.org/licenses/by/4.0/
Source archive {ZIP}
SHA-256 {DIGEST}

The official training rows were aggregated into fixed-point class centroids
and used for calibration. The test features were reshaped, scored, quantized
and compared with the original labels. This experiment, its models, predictions
and proofs were produced independently of the dataset authors.
"""


def require(condition, message):
    if not condition:
        raise ValueError(message)


def archive(path):
    if path is not None:
        with Path(path).open("rb") as fp:
            raw = fp.read(LIMIT + 1)
    else:
        for attempt in range(3):
            try:
                with urllib.request.urlopen(ZIP, timeout=30) as response:
                    raw = response.read(LIMIT + 1)
                break
            except (urllib.error.URLError, TimeoutError, ConnectionError) as error:
                if (isinstance(error, urllib.error.HTTPError) and
                        error.code not in (408, 429, 500, 502, 503, 504)) or attempt == 2:
                    raise
                time.sleep(2 ** attempt)
    require(len(raw) <= LIMIT and hashlib.sha256(raw).hexdigest() == DIGEST,
            "unexpected UCI archive length or SHA-256")
    return raw


def load(path):
    splits = []
    with ZipFile(BytesIO(archive(path))) as z:
        for key, rows in [("tra", 3823), ("tes", 1797)]:
            with z.open("optdigits." + key) as fp:
                data = np.loadtxt(fp, delimiter=",", dtype=np.int64)
            require(data.shape == (rows, 65), f"bad {key} split dimensions")
            x, labels = data[:, :64].copy(), data[:, 64].copy()
            require(x.min() == 0 and x.max() == 16 and set(labels) == set(range(10)),
                    f"bad {key} features or labels")
            splits.append((x, labels))
    return splits


def fit(x, labels):
    """Score by negative squared distance, omitting the common input norm."""
    # Round feature means to 1/16, with nonnegative half ties rounded up.
    centroids = []
    for k in range(10):
        group = x[labels == k]
        require(len(group) > 0, "missing training class")
        centroids.append((16 * group.sum(axis=0) + len(group) // 2) // len(group))
    c = np.stack(centroids)
    weight, bias = 32 * c, -(c ** 2).sum(axis=1)
    # Every partial sum of products plus the bias is an exact binary32
    # integer, independently of the accumulation order used in MatMul.
    bound = 16 * np.abs(weight).sum(axis=1) + np.abs(bias)
    require(int(bound.max()) < (1 << 24), "inexact binary32 accumulator bound")
    peak = int(np.abs(x @ weight.T + bias).max())
    scale = 1
    while scale * 127 < peak:
        scale *= 2
    return weight.astype(np.int32), bias.astype(np.int32), scale
