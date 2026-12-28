"""Exhaustive first-layer scalar counterexamples packed in one synthetic NHWC input."""

import argparse
from bisect import bisect_right
from collections import Counter
from hashlib import sha256
import lzma
import struct
from pathlib import Path

import artifact
from corpus import SPLITS, check
from protocol import WITNESS
from witnesses import COUNTS, lane_rows


ROOT = artifact.ROOT
REPORT = ROOT / "catalog.json"
SITE = struct.Struct("<Iibb")


def patch(weights, bias, target):
    """Start at the lower bound. Each tap can add |w| times any 8-bit value."""
    lo = bias + sum(min(-127 * w, 128 * w) for w in weights)
    diff = target - lo
    check(0 <= diff <= 255 * sum(map(abs, weights)), "input outside accumulator bounds")
    # One bit per reachable sum. Keep predecessor masks for backtracking.
    mask = 1
    path = []
    for i, w in enumerate(weights):
        for bit in range(8):
            shift = abs(w) << bit
            path.append((mask, i, bit, shift))
            mask |= mask << shift
    check((mask >> diff) & 1, "candidate requires an unreachable accumulator")
    values = [0] * len(weights)
    for before, i, bit, shift in reversed(path):
        if not (before >> diff) & 1:
            values[i] |= 1 << bit
            diff -= shift
    xs = [v - 128 if w > 0 else 127 - v if w < 0 else -1
          for w, v in zip(weights, values, strict=True)]
    check(diff == 0 and dot(xs, weights, bias) == target, "failed to realize a gap")
    return xs


def dot(xs, weights, bias):
    return sum((x + 1) * w for x, w in zip(xs, weights, strict=True)) + bias


def corrections(params, rows):
    result = []
    for i, ((w, z, _, _, m, s, _), table) in enumerate(zip(params, rows, strict=True)):
        lo = z + sum(min(-127 * v, 128 * v) for v in w)
        hi = z + sum(max(-127 * v, 128 * v) for v in w)
        for j in range(1, 256):
            q31 = (((2 * j - 1) << (s - 1)) + m - 1) // m
            fp = table[j]
            for x in range(max(lo, min(q31, fp)), min(hi + 1, max(q31, fp))):
                result.append((i, x, 1 if fp < q31 else -1))
    check(len(set((i, x) for i, x, _ in result)) == len(result), "repeated key")
    return result


def cases(params, rows):
    return [(i, x, patch(*params[i][:2], x)) for i, x, _ in corrections(params, rows)]


def stimulus(trials):
    check(len(trials) <= 56, "too many probes to fit")
    raw = bytearray([255] * (224 * 224 * 3))
    for k, (_, _, xs) in enumerate(trials):
        for j, x in enumerate(xs):
            raw[224 * 3 * (4 * k + j // 9) + j % 9] = x & 255
    return bytes(raw)


def prediction(params, rows, raw):
    """Compute both output maps using Python integers. Reuse equal padded windows."""
    check(len(raw) == 224 * 224 * 3, "wrong input size")
    reference = bytearray()
    variant = bytearray()
    cache = {}
    for y in range(0, 224, 2):
        for x in range(0, 224, 2):
            xs = tuple(raw[(yy * 224 + xx) * 3 + c] if yy < 224 and xx < 224 else 255
                       for yy in range(y, y + 3) for xx in range(x, x + 3) for c in range(3))
            if xs not in cache:
                signed = [t if t < 128 else t - 256 for t in xs]
                ref, alt = bytearray(), bytearray()
                for (w, z, _, _, m, s, _), table in zip(params, rows, strict=True):
                    v = dot(signed, w, z)
                    q = (v * m + (1 << (s - 1))) >> s
                    alt.append((min(255, max(0, q)) - 128) & 255)
                    ref.append((bisect_right(table, v) - 129) & 255)
                cache[xs] = ref, alt
            ref, alt = cache[xs]
            reference.extend(ref)
            variant.extend(alt)
    return bytes(reference), bytes(variant)


def catalogue():
    params, rows, _ = artifact.inputs()
    trials = cases(params, rows)
    raw = stimulus(trials)
    ref, alt = prediction(params, rows, raw)
    diff = [i for i, (u, v) in enumerate(zip(ref, alt, strict=True)) if u != v]
    check(len(ref) == 401408 and diff == [2 * k * 112 * 32 + c for k, (c, _, _) in enumerate(trials)],
          "unexpected differences outside the selected cells")
    return trials, raw, ref, alt


def observed():
    result = {}
    for name in SPLITS:
        report = artifact.read(ROOT / f"{name}.json")
        digest = report["cases"]["lane_sha256"]
        counts = Counter()
        for data in lane_rows(ROOT / f"{name}.lanes.xz", digest):
            if COUNTS.unpack_from(data)[0] == 1:
                site, value, old, new, *_ = WITNESS.unpack_from(data, COUNTS.size)
                counts[(site - 1) % 32, value, old, new] += 1
        check(sum(counts.values()) == report["cases"]["rows_by_changed_stem_bytes"]["1"],
              "missing single-byte witnesses")
        result[name] = counts
    return result


def summary(trials, raw, ref, alt):
    hist = observed()
    events = []
    for k, (c, x, _) in enumerate(trials):
        pos = 2 * k * 112 * 32 + c
        key = (c, x, struct.unpack_from("b", ref, pos)[0], struct.unpack_from("b", alt, pos)[0])
        events.append({
            "coordinate": [2*k, 0, c], "accumulator": x, "mixed": key[2], "single": key[3],
            "one_byte_rows": {name: counts.pop(key, 0) for name, counts in hist.items()},
        })
    check(not any(hist.values()), "an observed one-byte discrepancy is absent from the catalogue")
    return {
        "input_i8_sha256": sha256(raw).hexdigest(),
        "mixed_i8_sha256": sha256(ref).hexdigest(),
        "single_i8_sha256": sha256(alt).hexdigest(),
        "channels": len(set(c for c, _, _ in trials)), "cases": events,
    }


def generate(path):
    params, rows, _ = artifact.inputs()
    trials = cases(params, rows)
    keys = [(i, x) for i, x, _ in trials]
    data = ",\n  ".join(str(xs) for _, _, xs in trials)
    path.write_text(f"""import Disagreements
import Compiled

namespace MobileNet.ImageNetV2.Catalog

open Disagreements Compiled

set_option maxRecDepth 8192
set_option maxHeartbeats 8000000

def keys : List Key := {keys}

def patches : List (List Int) := [
  {data}]

theorem count : keys.length = 12 ∧ keys.Nodup ∧
    (keys.map Prod.fst).eraseDups.length = 11 := by decide +kernel

theorem exhaustive : pairs literals = keys := by decide +kernel

theorem probe_inputs : keys.zipIdx.all (atKey literals patches) = true := by decide +kernel

theorem exact (key : Key) : Reachable literals key ↔ key ∈ keys :=
  exact_set parameters exhaustive probe_inputs key

theorem packed {{key : Key}} (h : key ∈ keys) :
    ∃ p r, Lookup.layer.out.has p ∧ literals[p.channel]? = some r ∧
      (p.channel, acc r (probe patches) p) = key ∧
      single r key.2 ≠ Lookup.mixed r key.2 :=
  witnesses parameters exhaustive probe_inputs h

end MobileNet.ImageNetV2.Catalog
""", encoding="utf-8")


def census(name, path):
    doc = artifact.read(ROOT / f"{name}.json")
    trials, _, ref, alt = catalogue()
    keys = [(c, x, ref[2*k*112*32+c], alt[2*k*112*32+c]) for k, (c, x, _) in enumerate(trials)]
    digest = sha256()
    counts = Counter()
    witnesses = lane_rows(ROOT / f"{name}.lanes.xz", doc["cases"]["lane_sha256"])
    with lzma.open(path, "rb") as stream:
        for row in witnesses:
            n = COUNTS.unpack_from(row)[0]
            check(n <= 401408, "invalid number of differences")
            last = -1
            for _ in range(n):
                data = stream.read(SITE.size)
                digest.update(data)
                check(len(data) == SITE.size, "missing differing byte")
                site, x, orig, new = SITE.unpack(data)
                check(last < site < 401408, "unsorted or invalid coordinates")
                last = site
                if n == 1:
                    check((site + 1, x, orig, new) == WITNESS.unpack_from(row, COUNTS.size)[:4],
                          "disagreement with previously published scalar")
                key = (site % 32, x, orig & 255, new & 255)
                check(key in keys, f"discrepancy outside the proved list at {site}")
                counts[key] += 1
        check(not stream.read(1), "trailing discrepancy data")
    return {"sha256": digest.hexdigest(), "by_key": [counts[k] for k in keys],
            "covered": len(counts), "changed": sum(counts.values())}


def save(directory, raw, ref, alt):
    directory.mkdir(mode=0o700, parents=True)
    for name, data in (("input", raw), ("mixed", ref), ("single", alt)):
        (directory / f"{name}.bin").write_bytes(data)


def compare(actual, ref, alt, target):
    check(len(actual) == len(ref) == len(alt) == 401408, "expected 401,408 output bytes")
    before = sum(u != v for u, v in zip(actual, ref, strict=True))
    after = sum(u != v for u, v in zip(actual, alt, strict=True))
    bad = before if target == "mixed" else after
    print(f"Changed bytes vs mixed {before:,}, vs single {after:,}")
    if bad:
        expected = ref if target == "mixed" else alt
        pos = next(i for i, (u, v) in enumerate(zip(actual, expected, strict=True)) if u != v)
        y, rem = divmod(pos, 112 * 32)
        x, c = divmod(rem, 32)
        raise ValueError(f"{target} mismatch at ({y}, {x}, {c})")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", type=Path, help="write binary input and expectations here")
    parser.add_argument("--check", type=Path, help="compare a headerless signed NHWC int8 output")
    parser.add_argument("--target", choices=("mixed", "single"), default="mixed")
    args = parser.parse_args()
    if args.export and args.export.exists():
        parser.error("--export requires a new directory")
    trials, raw, ref, alt = catalogue()
    report = summary(trials, raw, ref, alt)
    report["observed"] = {name: census(name, ROOT / f"{name}.sites.xz") for name in SPLITS}
    check(artifact.read(REPORT) == report, "catalogue differs from published evidence")
    print(f"{len(trials)} distinct pairs in {report['channels']} channels verified")
    for name, stats in report["observed"].items():
        print(f"{name}: {stats['changed']:,} differing bytes from {stats['covered']} pairs")
    if args.export:
        save(args.export, raw, ref, alt)
    if args.check:
        compare(args.check.read_bytes(), ref, alt, args.target)


if __name__ == "__main__":
    main()
