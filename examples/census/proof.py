#!/usr/bin/env python3
"""Verify every retained i32 word, count, peak and cancellation without model data."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/"scripts"))
sys.path.insert(0, str(ROOT/"examples/scores"))
from linear_replay import replay_module
from score_export import Export

QUALIFIED = "Quantization.Pair.Census.Records."


def parse(data):
    pos, last = 0, (-1,-1)
    rows = []
    while pos < len(data):
        i, j, length, expected = struct.unpack_from("<IIBH", data, pos)
        if (i,j) <= last or not 3 <= length <= 35:
            raise ValueError("invalid projection order, channel or probe length")
        ys = struct.unpack_from("<"+"i"*length, data, pos+11)
        clips = sum((-2*y)%255 for y in ys[2:])
        if not clips == expected > 0 or ys[0]%255 or (-2*ys[1])%255 != clips%255:
            raise ValueError("count or residue mismatch")
        end = pos+11+4*length
        rows.append((int.from_bytes(data[pos:end], "little"), clips, ys[1]))
        pos, last = end, (i,j)
    if not rows:
        raise ValueError("empty probe records")
    return rows


def totals(rows):
    return (len(rows), sum(r[1] for r in rows), sum(r[2]!=0 for r in rows),
            max(abs(r[2]) for r in rows), max(r[1] for r in rows))


def bind(stream, data, result):
    exp = Export(stream, namespace="ProbeTrial")
    goal = exp.thms["ProbeTrial.result"]
    rows, stats = exp.call(goal, QUALIFIED+"Report", 2)
    values = tuple(map(exp.nat, exp.call(stats, QUALIFIED+"Stats.mk", 5)))
    if values != result:
        raise ValueError("wrong exported aggregates")
    buf = bytearray()
    pending, seen = [rows], set()
    while pending:
        name, args = exp.spine(pending.pop())
        if args or not name or not name.startswith("ProbeTrial.rs") or name in seen:
            raise ValueError("unexpected record reference")
        seen.add(name)
        node = exp.defs[name]
        head, args = exp.spine(node)
        if head == "List.append":
            typ, left, right = args
            exp.call(typ, "Nat", 0)
            pending.extend([right, left])
        else:
            for elem in exp.elements(node, "Nat"):
                value = exp.nat(elem)
                length = (value >> 64) & 255
                buf.extend(value.to_bytes(11+4*length, "little"))
    if buf != data:
        raise ValueError("exported probe words differ from input")

def source(rows):
    lines = ["import Quantization.Pair.CensusRecords",
             "open Quantization.Pair.Census.Records", "namespace ProbeTrial",
             "set_option maxRecDepth 4000", "set_option maxHeartbeats 10000000"]

    def build(part, name, final=False):
        if len(part) <= 32:
            expr = "["+",\n".join(hex(x[0]) for x in part)+"]"
            proof = "checked (by decide +kernel)"
        else:
            mid = len(part)//2
            build(part[:mid], name+"l")
            build(part[mid:], name+"r")
            expr = f"List.append rs{name}l rs{name}r"
            proof = f"combine t{name}l t{name}r"
        token = "result" if final else "t"+name
        count = ", ".join(map(str, totals(part)))
        lines.append(f"def rs{name} : List Nat := {expr}")
        lines.append(f"theorem {token} : Report rs{name} ⟨{count}⟩ := {proof}")

    build(rows, "Root", True)
    return "\n".join(lines+["end ProbeTrial", ""])


def check(data, directory):
    rows = parse(data)
    stats = totals(rows)
    text = source(rows).encode("utf-8")
    module = "ProbeResults"
    path = directory/f"{module}.lean"
    path.write_bytes(text)
    subprocess.run(["lake","env","lean","-s65536","-DwarningAsError=true",f"--root={directory}",
                    "-o",directory/f"{module}.olean",path], cwd=ROOT, check=True, stdout=sys.stderr)
    result = replay_module(module, "ProbeTrial.result", directory,
                           check_export=lambda stream: bind(stream, data, stats))
    return dict(columns=stats[0], clips=stats[1], nonzero=stats[2], peak=stats[3],
                max_per_column=stats[4], proof=result, lean_sha256=sha256(text).hexdigest(),
                exported_records_sha256=sha256(data).hexdigest())

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", type=Path)
    parser.add_argument("--keep", type=Path)
    args = parser.parse_args()
    subprocess.run(["lake","--wfail","build","Quantization.Pair.CensusRecords"],
                   cwd=ROOT, check=True, stdout=sys.stderr)
    data = args.records.read_bytes()
    if args.keep:
        args.keep.mkdir(parents=True, exist_ok=False)
        result = check(data, args.keep.resolve())
    else:
        with tempfile.TemporaryDirectory() as work:
            result = check(data, Path(work))
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
