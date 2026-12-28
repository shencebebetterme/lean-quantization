#!/usr/bin/env python3
"""Replay paired ARC decisions, exact transition sets and the sharp stability radius."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/"scripts"))
from linear_replay import replay_module
import binding

STRIDE = 44
UNIT = 1 << 149
SPLITS = {"challenge": (0, 1172), "easy": (1172, 3548), "all": (0, 3548)}


def read(path, start=0, end=None):
    data = path.read_bytes()
    if len(data) % STRIDE or not data or (end is not None and end*STRIDE > len(data)):
        raise ValueError("truncated record file")
    stop = len(data) if end is None else end*STRIDE
    return [data[i:i+STRIDE] for i in range(start*STRIDE, stop, STRIDE)]


def units(score):
    """Every finite binary32 value is exactly representable after this power-of-two shift."""
    if not math.isfinite(score):
        raise ValueError("nonfinite score")
    return int(math.ldexp(float(score), 149))


def bound(row):
    n, gold, a, b = row[:4]
    if not (2 <= n <= 4 and max(gold, a, b) <= n):
        raise ValueError("invalid answer or number of choices")
    limits = []
    for key, offset, w in [("recode", 4, a), ("raw", 24, b)]:
        scores = [units(x) for x in struct.unpack_from("<5f", row, offset)]
        if row[offset+4*(n+1):offset+20] != bytes.fromhex("ffff7fff")*(4-n):
            raise ValueError("unexpected choice padding")
        for j in range(n+1):
            if j != w:
                gap = scores[w] - scores[j]
                e = (gap - int(j < w)) // 2
                if e < 0:
                    raise ValueError("prediction differs from first maximum")
                limits.append((e, key, w, j, gap))
    return min(limits)


def summary(rows, offset=0):
    base = observed = 0
    changed, losses, gains, other = [], [], [], []
    for i, row in enumerate(rows, offset):
        _, gold, a, b = row[:4]
        base += int(a == gold)
        observed += int(b == gold)
        if a != b:
            changed.append(i)
            (losses if a == gold else gains if b == gold else other).append(i)
    return len(rows), base, observed, changed, losses, gains, other


def counts(s):
    return (*s[:3], *map(len, s[3:]))


def tuple_text(fields):
    def literal(item):
        if isinstance(item, int):
            return str(item)
        # Keep the export grammar independent of the elaborator's optimization
        # for long bracketed lists. One block has at most 128 entries.
        result = "List.nil"
        for value in reversed(item):
            result = f"(List.cons {value} {result})"
        return result
    return "⟨" + ", ".join(map(literal, fields)) + "⟩"


def emit(rows, offset=0, block=128):
    limits = [bound(row) for row in rows]
    e, index = min((v[0], i) for i, v in enumerate(limits))
    _, key, answer, alternative, gap = limits[index]
    initial = summary(rows, offset)
    result = dict(rows=len(rows), offset=offset,
                  totals=dict(zip(("rows", "recode", "raw", "changed", "lost", "gained", "switched"),
                                  counts(initial), strict=True)),
                  first_limit=dict(sample_id=index+offset, path=key, winner=answer,
                                   challenger=alternative, gap_units=str(gap)),
                  radius_units=str(e), radius=e/UNIT,
                  records_sha256=sha256(b"".join(rows)).hexdigest(),
                  changed_sha256=sha256(b"".join(struct.pack("<I", i)
                                                   for i in initial[3])).hexdigest())

    text = [
        "import Quantization.Choice",
        "open Quantization.Choice",
        "open Quantization.Score (Summary)",
        "set_option maxRecDepth 50000",
        "set_option maxHeartbeats 20000000",
        "set_option exponentiation.threshold 400",
        "namespace ArcTrial",
        f"def radius : Nat := {e}",
    ]
    layer = []
    for i in range(0, len(rows), block):
        part = rows[i:i+block]
        witness = i <= index < i+len(part)
        value = b"".join(part)[::-1].hex()
        label = f"b{i}"
        kind = "Sharp" if witness else "Checked"
        text += [
            f"def r{label} := records {len(part)} 0x{value}",
            f"def s{label} : Summary := {tuple_text(summary(part, offset+i))}",
            f"theorem h{label} : {kind} radius {i+offset} r{label} s{label} := by",
            *(["  apply Checked.sharp"] if witness else []),
            "  · apply verify_iff.mp",
            "    decide +kernel",
            *(["  · decide +kernel"] if witness else []),
        ]
        layer.append((label, i+offset, witness))

    # Use a balanced tree. The one sharp block witnesses tightness for the entire split.
    depth = 0
    while len(layer) > 1:
        parents = []
        for i in range(0, len(layer)-1, 2):
            a, start, first = layer[i]
            b, _, second = layer[i+1]
            label = f"j{depth}_{i}"
            proof = "Sharp.joinLeft" if first else "Checked.joinRight" if second else "Checked.join"
            kind = "Sharp" if first or second else "Checked"
            text += [
                f"def r{label} := List.append r{a} r{b}",
                f"def s{label} := s{a}.merge s{b}",
                f"theorem h{label} : {kind} radius {start} r{label} s{label} :=",
                f"  {proof} h{a} h{b}",
            ]
            parents.append((label, start, first or second))

        layer = parents + (layer[-1:] if len(layer) % 2 else [])
        depth += 1
    root = layer[0][0]
    text += [
        f"theorem result : Report radius {offset} r{root} s{root} {tuple_text(counts(initial))} :=",
        f"  Sharp.report h{root} (by decide +kernel)",
        "end ArcTrial",
    ]
    body = "\n".join(text)+"\n"
    result["lean_sha256"] = sha256(body.encode()).hexdigest()
    return body, result


def replay(rows, offset, directory, block=128):
    text, result = emit(rows, offset, block)
    module = "ArcPacked"
    file = directory/f"{module}.lean"
    file.write_text(text, encoding="utf-8")
    subprocess.run(["lake", "env", "lean", "-s65536", "-DwarningAsError=true",
                    f"--root={directory}", "-o", directory/f"{module}.olean", file],
                   cwd=ROOT, check=True, stdout=sys.stderr)
    def validate(stream):
        expected = summary(rows, offset)
        binding.confirm(stream, b"".join(rows), int(result["radius_units"]), offset,
                        counts(expected), expected)

    proof = replay_module(module, "ArcTrial.result", directory, check_export=validate)
    return dict(**result, proof=dict(**proof, exported_bytes_and_positions=True))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("records", type=Path)
    p.add_argument("--split", choices=SPLITS, default="all")
    p.add_argument("--limit", type=int, help="only replay the first N questions of the split")
    p.add_argument("--keep", type=Path, help="keep the generated proof in a new local directory")
    args = p.parse_args()
    start, stop = SPLITS[args.split]
    if args.limit is not None:
        if not 0 < args.limit <= stop-start:
            p.error("invalid number of questions")
        stop = start+args.limit
    if args.records.stat().st_size != STRIDE*3548:
        p.error("expected exactly 3,548 paired records")
    rows = read(args.records, start, stop)
    subprocess.run(["lake", "--wfail", "build", "Quantization.Choice"],
                   cwd=ROOT, check=True, stdout=sys.stderr)
    if args.keep:
        args.keep.mkdir(parents=True, exist_ok=False)
        result = replay(rows, start, args.keep.resolve())
    else:
        with tempfile.TemporaryDirectory() as directory:
            result = replay(rows, start, Path(directory))
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
