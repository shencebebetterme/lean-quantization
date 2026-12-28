"""Cross-check exported arrays before using them in a separate data environment."""
import json
from pathlib import Path
import re


def labeled_codes(source=Path(__file__).with_name("Cohort.lean")):
    text = source.read_text(encoding="utf-8")
    return [(json.loads(row), int(label))
            for row, label in re.findall(r"^  \(#v(\[[^\n]+?\]), (\d)\)", text, re.M)]


def check_arrays(arrays, rows):
    """Compare all scores and decisions, including changes that cancel in the totals."""
    import numpy as np

    n = len(rows)

    def same(key, expected):
        actual = arrays[key]
        if actual.shape != expected.shape or actual.dtype != expected.dtype:
            raise ValueError(f"{key}: wrong shape or dtype")
        if not np.array_equal(actual, expected):
            where = tuple(map(int, np.argwhere(actual != expected)[0]))
            raise ValueError(f"{key}{where} disagrees with the independent computation")

    for key, shape in (("x", (n, 64)), ("weight", (10, 64)), ("bias", (10,))):
        if arrays[key].shape != shape or arrays[key].dtype != np.int32:
            raise ValueError(f"invalid signed i32 array {key}")
    x, w, bias = [arrays[key].astype(np.int64) for key in ("x", "weight", "bias")]
    if np.any((x < 0) | (x > 16)) or np.any(16 * np.abs(w).sum(1) + np.abs(bias) >= (1 << 24)):
        raise ValueError("features or accumulator magnitude out of range")
    step = int(arrays["scale"].item())
    if step < 1 or step & (step - 1) or step >= 1 << 24:
        raise ValueError("invalid training scale")
    same("scale", np.array(step, dtype=np.int64))
    scores = x @ w.T + bias
    same("scores", scores.astype(np.int32))
    # Independently round the first quantizer using integer quotient and remainder.
    quotient, rem = np.divmod(scores, step)
    carry = (2 * rem > step) | ((2 * rem == step) & (quotient % 2 == 1))
    codes = np.clip(quotient + carry, -128, 127)
    same("codes", codes.astype(np.int8))
    np.testing.assert_array_equal(codes, np.array([row for row, _ in rows], dtype=np.int64), strict=True)
    same("labels", np.array([label for _, label in rows], dtype=np.int64))

    direct = (codes + 1) // 2
    source = direct - (codes % 4 == 1)
    for branch, field, expected in (("onnx", "reference_scores", source),
                                     ("direct", "direct_scores", direct),
                                     ("corrected", "corrected_scores", source)):
        same(field, expected.astype(np.int8))
        same(branch, expected.argmax(1).astype(np.int64))

    # Simultaneously maximize all non-winning scores and leave the first winner alone.
    winners = source.argmax(1)
    worst = source + (np.arange(10) != winners[:, None])
    same("robust", worst.argmax(1) == winners)
