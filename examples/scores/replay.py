#!/usr/bin/env python3
"""Prove paired binary64 first-argmax decisions and all transition IDs in Lean and Nanoda."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

import margins
from score_export import COUNTS, FILES, LISTS, ROOTS, confirm_inputs

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from scripts.replay import CONFIG, confirm

BLOCK = 40
MODULE = "ScoreReplay"


def read_inputs(folder, classes):
    if not 1 <= classes <= 256:
        raise ValueError("the byte prediction format requires 1 to 256 classes")
    files = {name: (folder / name).read_bytes() for name in FILES}
    count = len(files["labels.bin"])
    if count == 0:
        raise ValueError("empty cohort")
    for name, data in files.items():
        size = count * (classes * 8 if name.endswith(".scores.bin") else 1)
        if len(data) != size:
            raise ValueError(f"{name} has {len(data)} bytes, expected {size}")
    return files


def rows(files, classes):
    stride = 8 * classes
    a, b, p, q, labels = (files[k] for k in FILES)
    return [(a[i*stride:(i+1)*stride], b[i*stride:(i+1)*stride], p[i], q[i], label)
            for i, label in enumerate(labels)]


def summarize(start, block):
    # Only propose targets using the supplied predictions. Every number
    # and every position here is checked again by kernel reduction.
    result = dict(rows=len(block), recodeCorrect=0, rawCorrect=0)
    result.update({key: [] for key in LISTS})
    for i, (_, _, p, q, label) in enumerate(block, start):
        result["recodeCorrect"] += p == label
        result["rawCorrect"] += q == label
        if p != q:
            result["changes"].append(i)
            kind = "regressions" if p == label else "improvements" if q == label else "wrongSwitches"
            result[kind].append(i)
    return result


def snapshot(classes, files, summary):
    return {"classes": classes, "summary": summary,
            "sha256": {k: hashlib.sha256(data).hexdigest() for k, data in files.items()}}


def sample(files):
    ids = [1, 3, 93, 138, 305, 2231]
    extracted = {}
    for name in FILES:
        size = 77 * 8 if name.endswith(".scores.bin") else 1
        extracted[name] = [files[name][i*size:(i+1)*size].hex() for i in ids]
    return {"ids": ids, "hex": extracted}


def banking77(current, exact_bytes):
    expected = json.loads((HERE / "banking77.json").read_text(encoding="utf-8"))
    if current["classes"] != expected["classes"] or current["summary"] != expected["summary"]:
        raise ValueError("BANKING77 shape, correct counts or transition IDs differ")
    for name in FILES:
        if not exact_bytes and name.endswith(".scores.bin"):
            continue
        if current["sha256"][name] != expected["sha256"][name]:
            raise ValueError(f"BANKING77 snapshot mismatch in {name}")
    matched = current["sha256"] == expected["sha256"]
    if matched and "stability" in current and current["stability"] != expected["stability"]:
        raise ValueError("BANKING77 stability limits differ on the pinned score bytes")
    return matched


def concat(parts, op):
    if len(parts) == 1:
        return parts[0]
    mid = len(parts) // 2
    return f"({op} {concat(parts[:mid], op)} {concat(parts[mid:], op)})"


def literal(items):
    # Spell out List.cons and List.append so the byte reader never needs
    # to normalize implicit append instances or elaborator-generated lets.
    parts = []
    for i in range(0, len(items), BLOCK):
        tail = "List.nil"
        for value in reversed(items[i:i + BLOCK]):
            tail = f"(List.cons {value} {tail})"
        parts.append(tail)
    return concat(parts, "List.append") if parts else "List.nil"


def summary_term(summary):
    args = [str(summary[key]) for key in COUNTS]
    args += [literal(summary[key]) for key in LISTS]
    return "⟨" + ", ".join(args) + "⟩"


def source(classes, records, summary):
    # Literals are proof inputs only. Skip native code generation so a long
    # list of changes cannot overflow the compiler's recursive traversal.
    lines = ["import Quantization.ScoreCohort", "open Quantization.Score", "namespace ScoreReplay",
             "set_option maxHeartbeats 4000000", "set_option maxRecDepth 4096"]
    blocks, proofs = [], []
    for start in range(0, len(records), BLOCK):
        part = records[start:start + BLOCK]
        term = literal([f"\n  ⟨0x{x[::-1].hex()}, 0x{y[::-1].hex()}, {p}, {q}, {label}⟩"
                        for x, y, p, q, label in part])
        target = summary_term(summarize(start, part))
        blocks.append(f"block{start}")
        proofs.append(f"checked{start}")
        lines.extend([f"\nnoncomputable def block{start} : List Row := {term}",
                      f"theorem checked{start} : Checked {classes} {start} block{start} {target} :=",
                      "  verify_iff.mp (by decide +kernel)"])
    n = classes - 1
    eqs = [f"s.{k} = {summary[k]}" for k in COUNTS]
    eqs += [f"s.{k}.length = {len(summary[k])}" for k in LISTS]
    equalities = " ∧\n    ".join(eqs)
    lines.append(f"""
noncomputable def items := {concat(blocks, "List.append")}
noncomputable def result : Summary := {summary_term(summary)}

theorem checked : Checked {classes} 0 items result :=
  {concat(proofs, "Checked.append")}

theorem predictions : items.map (Row.recomputed {n}) = items := checked.recomputed_eq
theorem from_bytes : summarize 0 (items.map (Row.recomputed {n})) = result := checked.from_bytes
theorem changes (i : Nat) : i ∈ result.changes ↔
    ∃ r, items[i]? = some r ∧ winner {n} r.recodeScores ≠ winner {n} r.rawScores :=
  checked.change_iff i
theorem distinct : result.changes.Nodup := checked.distinct
theorem balanced : result.balanced := checked.balanced
theorem totals :
    let s := summarize 0 (items.map (Row.recomputed {n}))
    {equalities} := by
  rw [from_bytes]
  decide +kernel

end ScoreReplay
""")
    return "\n".join(lines)


def run(directory, *cmd, stdin=None, stdout=subprocess.PIPE):
    env = dict(os.environ, LEAN_PATH=str(directory), LEAN_NUM_THREADS="2")
    result = subprocess.run(["lake", "env", *cmd], cwd=ROOT, env=env, stdin=stdin,
                            stdout=stdout, stderr=subprocess.PIPE)
    # A missing leanexport root can print a panic and still return zero.
    if result.returncode or result.stderr.strip():
        log = result.stderr or result.stdout or b"(no diagnostic)"
        raise ValueError(f"{cmd[0]} failed ({result.returncode})\n{log.decode(errors='replace')[:1600]}")
    return result.stdout


def prove(directory, files, classes, records, summary, stability=None):
    src = directory / f"{MODULE}.lean"
    text = source(classes, records, summary)
    roots = ROOTS
    bounds = None
    if stability is not None:
        bounds, certs = stability
        text = "import Quantization.ScoreStability\n" + text
        text += margins.source(classes, bounds, certs, BLOCK, concat)
        roots += margins.roots(bounds)
    src.write_text(text, encoding="utf-8")
    run(directory, "lean", "-DwarningAsError=true", f"--root={directory}",
        "-o", src.with_suffix(".olean"), src)
    run(directory, "leanchecker", MODULE)
    config = directory / "nanoda.json"
    config.write_text(json.dumps(CONFIG), encoding="utf-8")
    with (directory / "export.jsonl").open("w+b") as stream:
        run(directory, "leanexport", MODULE, "--", *roots, stdout=stream)
        stream.seek(0)
        confirm(stream, roots)
        stream.seek(0)
        confirm_inputs(stream, classes, files, summary, bounds)
        stream.seek(0)
        log = run(directory, "nanoda_bin", config, stdin=stream).decode()
    match = re.search(r"Checked ([0-9]+) declarations with no errors", log)
    if not match or int(match[1]) < len(roots):
        raise ValueError(f"incomplete Nanoda replay\n{log[-1000:]}")
    return {"roots": roots, "leanchecker": True, "exportBytesEqual": True,
            "nanodaDeclarations": int(match[1])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="directory containing five .bin files")
    parser.add_argument("--classes", type=int, default=77, help="columns per score row (default 77)")
    parser.add_argument("--banking77", action="store_true",
                        help="require the published labels, prediction bytes, counts and change IDs")
    parser.add_argument("--exact-bytes", action="store_true",
                        help="also require both score hashes from the BANKING77 run (implies --banking77)")
    parser.add_argument("--stability", action="store_true",
                        help="prove sharp rational and binary64 tolerances (at least two classes)")
    parser.add_argument("--keep", type=Path, help="new directory for source, export and Nanoda config")
    args = parser.parse_args()
    files = read_inputs(args.folder, args.classes)
    records = rows(files, args.classes)
    summary = summarize(0, records)
    result = snapshot(args.classes, files, summary)
    stability = margins.propose(records) if args.stability else None
    if stability is not None:
        result["stability"] = stability[0]
    if args.banking77 or args.exact_bytes:
        result["banking77AllBytesMatch"] = banking77(result, args.exact_bytes)
        if result["banking77AllBytesMatch"]:
            if sample(files) != json.loads((HERE / "sample.json").read_text(encoding="utf-8")):
                raise ValueError("the checked-in sample rows differ from the full run")
    if args.keep and args.keep.exists():
        raise ValueError(f"--keep requires a new path, already exists: {args.keep}")
    target = "Quantization.ScoreStability" if args.stability else "Quantization.ScoreCohort"
    subprocess.run(["lake", "--wfail", "build", target],
                   cwd=ROOT, check=True, stdout=sys.stderr)
    with tempfile.TemporaryDirectory(prefix="score-replay-") as tmp:
        directory = Path(tmp)
        result["proof"] = prove(directory, files, args.classes, records, summary, stability)
        if args.keep:
            args.keep.mkdir(parents=True)
            for name in (f"{MODULE}.lean", "export.jsonl", "nanoda.json"):
                shutil.copyfile(directory / name, args.keep / name)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        raise SystemExit(str(error)) from error
