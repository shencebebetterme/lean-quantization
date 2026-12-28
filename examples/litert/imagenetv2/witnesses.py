"""Check and summarize the measured one-lane changes at the XNNPACK cut."""

from bisect import bisect_right
from collections import Counter
from hashlib import sha256
import lzma
import struct

from corpus import CLASSES, TOTAL, check
from protocol import WITNESS, WIDTH
from thresholds import thresholds


# Number of changes in the stem, logits and all 64 body tensors. Followed by
# a scalar witness iff exactly one byte in the first tensor differs.
COUNTS = struct.Struct("<III")
SIZE = COUNTS.size + WITNESS.size
F32 = struct.Struct("<f")
U32 = struct.Struct("<I")
SHAPE = 112 * 112 * 32


def real(bits):
    return F32.unpack(U32.pack(bits))[0]


def lane_rows(path, digest):
    h = sha256()
    with lzma.open(path, "rb") as src:
        for i in range(TOTAL):
            raw = src.read(SIZE)
            check(len(raw) == SIZE, f"truncated diagnostics on row {i}")
            h.update(raw)
            yield raw
        check(not src.read(1), "extra diagnostics")
    check(h.hexdigest() == digest, "lane data digest mismatch")


class Cases:
    def __init__(self, channels):
        check(len(channels) == 32, "wrong number of input channels")
        self.channels = channels
        self.tables = []
        for bits, num, den, m, s, lo, hi in channels:
            check(real(bits).as_integer_ratio() == (num, den), "bad multiplier")
            check(-(1 << 30) <= lo <= hi <= 1 << 24, "invalid accumulator bounds")
            self.tables.append(thresholds(num, den, m, s))
        self.digest = sha256()
        self.histogram = Counter()
        self.histogram_flips = Counter()
        self.categories = Counter()
        self.earliest = {}
        self.totals = Counter()

    def verify(self, data):
        index, x, original, candidate, m, s, bits, product = WITNESS.unpack(data)
        check(1 <= index <= SHAPE, "invalid stem coordinate")
        pixel, c = divmod(index - 1, 32)
        row, col = divmod(pixel, 112)
        verified_bits, _, _, mult, shift, lo, hi = self.channels[c]
        check((m, s, bits) == (mult, shift, verified_bits), "wrong stem parameters")
        # At most 24 + 24 significand bits, so the product before narrowing
        # is exact in a Python binary64 float.
        check(lo <= x <= hi and 0 < x <= 1 << 24, "unreachable lane accumulator")
        check(F32.pack(x * real(bits)) == U32.pack(product), "wrong rounded product")
        fixed = (x * m + (1 << (s - 1))) >> s
        level = round(real(product))
        check(abs(original - candidate) == 1 and original + 128 == min(255, level)
              and candidate + 128 == min(255, fixed), "wrong output code")
        table = self.tables[c]
        q = candidate + 128
        repaired = q + int(x >= table[q + 1]) - int(x < table[q])
        check(repaired == original + 128 == bisect_right(table, x) - 1, "bad integer correction")
        return {
            "coordinate": [row, col, c], "accumulator": x, "original_i8": original,
            "candidate_i8": candidate, "fp32_bits": bits, "fp32_product_bits": product,
            "multiplier": m, "shift": s, "thresholds": table[q:q + 2],
        }

    def observe(self, i, raw, outputs, orders):
        self.digest.update(raw)
        n, logits, changes = COUNTS.unpack_from(raw)
        check(0 <= n <= SHAPE and logits <= WIDTH and n + logits <= changes,
              "inconsistent difference counts")
        old, new = outputs["default"], outputs["single"]
        check(logits or old == new, "scores differ for identical logits")
        check(n or not changes, "differences with identical cut")
        self.totals.update({"first": n, "logits": logits, "body": changes})
        self.histogram[n] += 1
        base, alt = orders["default"], orders["single"]
        a, b = base.leaders[0], alt.leaders[0]
        if a != b:
            self.histogram_flips[n] += 1
        data = raw[COUNTS.size:]
        if n != 1:
            check(data == bytes(WITNESS.size), "unexpected witness")
            return
        case = self.verify(data)
        if a == b:
            return
        label = i % CLASSES + 1
        kind = "tied" if base.ties[0] or alt.ties[0] else "strict"
        transition = "lost" if label == a else "gained" if label == b else "both_wrong"
        group = f"{kind}_{transition}"
        self.categories[group] += 1
        self.earliest.setdefault(group, {
            **case, "row": i, "label": label, "winners": [a, b],
            "original_pair": [old[a], old[b]], "candidate_pair": [new[a], new[b]],
            "body_changes": changes, "logit_changes": logits,
            "score_changes": sum(u != v for u, v in zip(old, new, strict=True)),
        })

    def report(self, body, logits):
        check(self.totals["first"] == body["changed_per_layer"][0] and
              self.totals["body"] == body["changed"] and self.totals["logits"] == logits["changed"],
              "one-lane diagnostics disagree with body totals")
        return {
            "lane_sha256": self.digest.hexdigest(),
            "rows_by_changed_stem_bytes": {str(k): v for k, v in self.histogram.items()},
            "top1_flips_by_changed_stem_bytes": {
                str(k): v for k, v in self.histogram_flips.items()
            },
            "one_lane_top1_flips": dict(self.categories),
            "first_case_per_transition": self.earliest,
        }
