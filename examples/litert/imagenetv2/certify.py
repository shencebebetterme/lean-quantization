"""Turn the measured ImageNetV2 score rows into kernel proofs. Replay with Lean and Nanoda."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

from audit import directory, load, score_rows
from corpus import SPLITS, TOTAL, check
from metrics import Measurement
from protocol import ALL, CPU, STEM, HERE, WIDTH, WITNESS
from witnesses import COUNTS, Cases, lane_rows


ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from replay import CONFIG, confirm, invoke


CHUNK = 100
PART = 1000
PROOFS = ("Rank", "Paired")
CPU_THEOREMS = (
    "upward_eq", "tie_delta", "clipped_delta", "legal_pair", "mean_eq", "legal_mean",
    "optimized_code", "reference_code", "mean_bound", "changed_iff", "changed_count",
)
STEM_PROOFS = ("Threshold", "Tables")
STEM_THEOREMS = (
    "one_step", "repair_eq", "gather_indices", "earlier_le", "search_prefix", "search_level",
    "ceil_iff", "fixed_iff", "candidate_level", "target_iff", "calibration", "legal",
    "corrected_eq", "corrected_iff", "channel_count", "checked", "every_channel", "mobileNet",
    "muzzle_case", "observed", "observed_all",
)
NAMESPACE = "MobileNet.ImageNetV2"
THEOREMS = (
    "count_eq", "position_eq", "position_zero_iff", "hamming_eq", "tiedRank_stable",
    "possible", "guaranteed", "Prediction.Correct.winner_eq", "Prediction.Correct.hit_iff",
    "Row.check_iff", "verify_iff", "verify_append", "summary_append", "join", "Checked.row",
)


def pack_score(row, tag):
    """Put a local tag in the unused high two bits of the first eight lanes.

    Many sparse predictions start with all zeros. Vary the low word of
    the Nat literals to avoid slow expression hash collisions in export.
    Rank.lane takes the low eight bits and its theorems hold for any Nat.
    """
    check(len(row) == WIDTH, "expected 1001 unsigned score bytes")
    value = sum(byte << (10 * j) for j, byte in enumerate(row) if byte)
    check(0 <= tag < 65536, "guard tag overflow")
    value |= sum(((tag >> (2 * j)) & 3) << (10 * j + 8) for j in range(8))
    check(all((value >> (10 * j)) & 255 == byte for j, byte in enumerate(row)),
          "score embedding does not round trip")
    return f"0x{value:x}"


def render_row(rows, orders, modes, index):
    """Share equal measured literals within a row, including corrected copies."""
    values = {}
    for name in modes:
        raw = rows[name]
        if raw not in values:
            values[raw] = "v" + str(len(values))

    def prediction(name):
        obs = orders[name]
        return f"⟨{values[rows[name]]}, {obs.leaders[0]}, {obs.rank}⟩"

    def changed(name):
        return sum(a != b for a, b in zip(rows[modes[0]], rows[name], strict=True))

    fields = [*(prediction(name) for name in modes[:3]), *(values[rows[n]] for n in modes[-2:]),
              str(changed(modes[1])), str(changed(modes[2]))]
    bindings = "".join(f"let {key} := {pack_score(raw, len(modes) * index + j)}; "
                       for j, (raw, key) in enumerate(values.items()))
    return f"  ({bindings}⟨{', '.join(fields)}⟩)"


def fields(report):
    modes = report["modes"]
    anchor, left, right, _, _ = modes
    counts = [report["rows"], modes[anchor]["top1"]["correct"], modes[anchor]["top5"]["correct"]]
    for name in (left, right):
        row = modes[name]
        for key in ("top1", "top5"):
            counts.extend(row[key][kind] for kind in ("correct", "lost", "gained"))
        counts.extend((row["top1"]["changed_set"], row["errors"]["changed"]))
    return counts


def literal(values):
    def group(*items):
        return "⟨" + ", ".join(map(str, items)) + "⟩"

    def variant(i):
        return group(group(*values[i:i+3]), group(*values[i+3:i+6]), *values[i+6:i+8])

    check(len(values) == 19, "expected 19 totals")
    return group(*values[:3], variant(3), variant(11))


def merge(line, blocks):
    """Use a balanced proof tree to keep each conversion small and bound recursion."""
    while len(blocks) > 1:
        pairs = []
        for i in range(0, len(blocks), 2):
            if i + 1 == len(blocks):
                pairs.append(blocks[i])
                break
            a, start, x = blocks[i]
            b, _, y = blocks[i+1]
            counts = [u + v for u, v in zip(x, y, strict=True)]
            tag = f"{start}_{counts[0]}"
            line(f"def block{tag} := block{a} ++ block{b}")
            line(f"private theorem check{tag} : Checked {start} block{tag} {literal(counts)} := "
                 f"join check{a} check{b}")
            pairs.append((tag, start, counts))
        blocks = pairs
    return blocks[0][0]


def generate(records, target, modes=ALL, start=0):
    """Check per-block claims in the kernel. The join theorem preserves labels and counts."""
    with target.open("w", encoding="utf-8") as out:
        def line(s):
            print(s, file=out)

        line(f"""import Paired

namespace {NAMESPACE}.{target.stem}

set_option maxRecDepth 16384
set_option maxHeartbeats 8000000
""")
        line("-- Order: " + ", ".join(modes))
        blocks = []
        overall = Measurement(start=start, modes=modes)
        for offset in range(0, len(records), CHUNK):
            i = start + offset
            chunk = Measurement(start=i, modes=modes)
            name = f"block{i}"
            entries = []
            for index, sample in enumerate(records[offset:offset + CHUNK], start=i):
                orders = overall.observe(sample)
                chunk.observe(sample)
                entries.append(render_row(sample, orders, modes, index))
            counts = fields(chunk.report())
            blocks.append((str(i), i, counts))
            line(f"def {name} : List Row := [")
            line(",\n".join(entries))
            line("]")
            line(f"private theorem check{i} : Checked {i} {name} {literal(counts)} := by decide +kernel\n")
        check(blocks, "empty certificate")
        finish(line, target.stem, blocks, fields(overall.report()))
        return overall.report()


def finish(line, scope, blocks, totals):
    first = blocks[0][1]
    last = merge(line, blocks)
    line(f"def rows := block{last}")
    line(f"def totals : Summary := {literal(totals)}")
    line(f"theorem checked : Checked {first} rows totals := check{last}\n")
    if scope == "Observed":
        check(first == 0, "incomplete start of split")
        line("""theorem each (j : Nat) (hj : j < rows.length) : rows[j].Correct j := by
  simpa using checked.row j hj

theorem counts : summary rows = totals := checked.2
""")
    line(f"end {NAMESPACE}.{scope}")


def connect(parts, records, modes, path):
    """Join independently elaborated parts into one theorem about the entire split."""
    overall = Measurement(modes=modes)
    for row in records:
        overall.observe(row)
    with (path / "Observed.lean").open("w", encoding="utf-8") as out:
        def line(s):
            print(s, file=out)

        for name, _, _ in parts:
            line(f"import {name}")
        line(f"\nnamespace {NAMESPACE}.Observed\n")
        blocks = []
        for name, i, counts in parts:
            line(f"def block{i} := {name}.rows")
            line(f"private theorem check{i} : Checked {i} block{i} {literal(counts)} := "
                 f"{name}.checked")
            blocks.append((str(i), i, counts))
        finish(line, "Observed", blocks, fields(overall.report()))
    return overall.report()


def replay_module(path, name):
    source = path / f"{name}.lean"
    invoke("lean", "-j1", "-DwarningAsError=true", "-R", str(path),
           "-o", str(source.with_suffix(".olean")), str(source))


def nanoda(path, module, names):
    roots = [NAMESPACE + "." + name for name in names]
    config = path / "nanoda.json"
    config.write_text(json.dumps(CONFIG), encoding="utf-8")
    with tempfile.TemporaryFile() as stream:
        print(f"{module}: exporting {len(roots)} theorem roots", flush=True)
        invoke("leanexport", module, "--", *roots, stdout=stream)
        stream.seek(0)
        confirm(stream, roots)
        stream.seek(0)
        print(f"{module}: checking transitive dependencies in Nanoda", flush=True)
        result = invoke("nanoda_bin", str(config), stdin=stream).decode()
    match = re.search(r"Checked ([0-9]+) declarations with no errors", result)
    check(match and int(match[1]) >= len(roots), "incomplete Nanoda replay")
    print(f"Nanoda verified {len(roots)} roots. {match[0]}", flush=True)


def parameters():
    channels = load(directory(STEM) / "channels.json")
    Cases(channels)
    records = ",\n".join(f"  ⟨{num}, {den}, {m}, {s}⟩"
                         for _, num, den, m, s, _, _ in channels)
    definition = "def channels : List Channel := [\n" + records + "\n  ]"
    check(definition in (HERE / "Tables.lean").read_text(encoding="utf-8"),
          "Lean channel parameters do not match the deployment")
    return channels


def lanes(path, split, report, limit):
    """Replay every observed one-byte arithmetic change, in image row order."""
    cases = Cases(parameters())
    samples = []
    for i, raw in enumerate(lane_rows(directory(STEM) / f"{split}.lanes.xz",
                                      report["cases"]["lane_sha256"])):
        n, _, _ = COUNTS.unpack_from(raw)
        if n != 1 or i >= limit:
            continue
        data = raw[COUNTS.size:]
        cases.verify(data)
        lane, x, old, new, *_ = WITNESS.unpack(data)
        samples.append(f"  ⟨{(lane - 1) % 32}, {x}, {old}, {new}⟩")
    if limit == TOTAL:
        check(len(samples) == report["cases"]["rows_by_changed_stem_bytes"]["1"],
              "inconsistent single-lane count")
    with (path / "Lanes.lean").open("w", encoding="utf-8") as out:
        print("""import Tables

namespace MobileNet.ImageNetV2.Threshold

set_option maxRecDepth 8192
set_option maxHeartbeats 8000000

def measured : List Observation := [""", file=out)
        print(",\n".join(samples), file=out)
        print("  ]", file=out)
        print(f"theorem measured_size : measured.length = {len(samples)} := by decide +kernel",
              file=out)
        print("""theorem verified : measured.all agrees = true := by decide +kernel

end MobileNet.ImageNetV2.Threshold""", file=out)
    replay_module(path, "Lanes")
    nanoda(path, "Lanes", ["Threshold." + x for x in ("measured_size", "verified", "observed_all")])


def setup(path, cpu=False, stem=False):
    os.environ["LEAN_PATH"] = os.pathsep.join(filter(None, (str(path), os.environ.get("LEAN_PATH"))))
    modules = ["Quantization.ArgMax"]
    if cpu or stem:
        modules.append("Quantization.LitePortable")
    subprocess.run(["lake", "--wfail", "build", *modules], cwd=ROOT, check=True)
    if stem:
        parameters()
    for name in (*PROOFS, *(["CPU"] if cpu else []), *(STEM_PROOFS if stem else [])):
        shutil.copyfile(HERE / f"{name}.lean", path / f"{name}.lean")
        replay_module(path, name)


def certify(path, split, limit, modes, jobs):
    report = load(directory(modes) / f"{split}.json")
    rows = score_rows(directory(modes) / f"{split}.scores.xz", report["scores_sha256"], modes)
    # Exhaust the iterator even for a prefix so length and digest are verified.
    records = [row for i, row in enumerate(rows) if i < limit]
    if modes == STEM:
        lanes(path, split, report, limit)
    print(f"{split}/{modes[0]}: encoding {len(records)} labeled rows", flush=True)
    parts = []
    if len(records) <= PART:
        stats = generate(records, path / "Observed.lean", modes)
    else:
        for start in range(0, len(records), PART):
            name = f"Part{start}"
            stats = generate(records[start:start + PART], path / f"{name}.lean", modes, start)
            parts.append((name, start, fields(stats)))
        stats = connect(parts, records, modes, path)
    if limit == TOTAL:
        check(stats == report["scores"], "mismatch with published score counts")
    print(f"{split}/{modes[0]}: Lean kernel checking {limit * len(ALL) * WIDTH:,} scores", flush=True)
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        tasks = [pool.submit(replay_module, path, name) for name, _, _ in parts]
        for i, task in enumerate(tasks):
            task.result()
            print(f"{split}/{modes[0]}: checked part {i + 1} of {len(parts)}", flush=True)
    replay_module(path, "Observed")
    nanoda(path, "Observed", [*THEOREMS, "Observed.checked", "Observed.each", "Observed.counts"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--laws", action="store_true",
                        help="only replay the rank, pairing, CPU arithmetic and threshold theorems")
    profile = parser.add_mutually_exclusive_group()
    profile.add_argument("--cpu", action="store_true", help="use the optimized CPU profile")
    profile.add_argument("--stem", action="store_true", help="use the XNNPACK partition profile")
    parser.add_argument("--jobs", type=int, default=1, help="parallel Lean workers for 1000-row parts")
    parser.add_argument("--split", choices=[*SPLITS, "all"], default="matched")
    parser.add_argument("--limit", type=int, default=TOTAL, help="check a prefix of each split")
    parser.add_argument("--export", type=Path, help="write Lean sources to a fresh directory")
    args = parser.parse_args()
    if args.export and args.export.exists():
        parser.error("--export needs a new directory")
    if not 1 <= args.jobs <= TOTAL // PART:
        parser.error("--jobs must be in 1..10")
    if not 1 <= args.limit <= TOTAL:
        parser.error("--limit must be in 1..10000")
    if args.export:
        args.export.mkdir(parents=True)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        setup(path, args.cpu or args.laws, args.stem or args.laws)
        if args.stem or args.laws:
            nanoda(path, "Tables", ["Threshold." + x for x in STEM_THEOREMS])
            if args.export:
                for module in STEM_PROOFS:
                    shutil.copyfile(path / f"{module}.lean", args.export / f"{module}.lean")
        if args.cpu or args.laws:
            nanoda(path, "CPU", ["CPU." + x for x in CPU_THEOREMS])
            if args.export:
                shutil.copyfile(path / "CPU.lean", args.export / "CPU.lean")
        if args.laws:
            nanoda(path, "Paired", THEOREMS)
            if args.export:
                for module in PROOFS:
                    shutil.copyfile(path / f"{module}.lean", args.export / f"{module}.lean")
            return
        for name in SPLITS if args.split == "all" else [args.split]:
            certify(path, name, args.limit, CPU if args.cpu else STEM if args.stem else ALL, args.jobs)
            if args.export:
                dest = args.export / name
                dest.mkdir()
                if args.stem:
                    for module in (*STEM_PROOFS, "Lanes"):
                        shutil.copyfile(path / f"{module}.lean", dest / f"{module}.lean")
                for part in path.glob("Part*.lean"):
                    shutil.copyfile(part, dest / part.name)
                for module in (*PROOFS, "Observed"):
                    shutil.copyfile(path / f"{module}.lean", dest / f"{module}.lean")


if __name__ == "__main__":
    main()
