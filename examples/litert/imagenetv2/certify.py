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

import artifact
import catalog
import sparse_core
from audit import directory, load, score_rows
from corpus import CLASSES, SPLITS, TOTAL, check
from metrics import Measurement, order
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
STEM_PROOFS = ("Threshold", "Tables", "Binary32", "Cases", "Lookup", "Disagreements", "Sparse")
LOOKUP_THEOREMS = (
    "fetch", "decimal_eq", "valid", "checked", "weight_eq", "bounds", "scale_bound",
    "unit_eq", "unit_valid", "table_size", "refine_rescales", "pointwise",
)
DISAGREEMENT_THEOREMS = (
    "lane", "sum_range", "band", "mem_gap", "mem_gaps", "mem_pairs",
    "classified", "complete", "witnesses", "exact_set",
)
SPARSE_THEOREMS = ("lookup", "test", "refine_codes", "pointwise", "activation")
CASE_THEOREMS = ("Cases.unique_winner", "Cases.totals_append", "Cases.join",
                 "Cases.Certified.one", "Cases.Certified.binary")
FLOAT_THEOREMS = (
    "bounded", "best", "crosses", "units_step", "value_increasing", "intGrid_increasing",
    "scaled_increasing", "boundaries", "boundary", "integer_iff", "product_iff", "times",
    "representable", "convert_exact", "multiply_exact", "nearest_le", "value_le",
    "magnitude_bound", "corrected_bounds", "negative", "positive_iff", "corrected_output",
    "bit_count", "exact_scales", "lookup", "mobileNet", "observation",
)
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

    check(len(values) in (19, 26), "expected 19 or 26 totals")
    return group(*values[:3], variant(3), variant(11))


def tagged(counts, tags):
    if not tags:
        return counts
    return counts + [sum(fields) for fields in zip(*(v for _, v in tags), strict=True)]


def case_literal(counts):
    n, moved, lost, gained, unique, lost_u, gained_u = counts[19:]
    return f"⟨{n}, ⟨{moved}, {lost}, {gained}⟩, ⟨{unique}, {lost_u}, {gained_u}⟩⟩"


def certify_tags(line, name, counts, proof):
    line(f"private theorem cut{name} : Cases.Certified block{name} tags{name} "
         f"{case_literal(counts)} := {proof}")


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
            if len(counts) > 19:
                line(f"def tags{tag} := tags{a} ++ tags{b}")
                certify_tags(line, tag, counts, f"Cases.join cut{a} cut{b}")
            pairs.append((tag, start, counts))
        blocks = pairs
    return blocks[0][0]


def generate(records, target, modes=ALL, start=0, tags=()):
    """Check per-block claims in the kernel. The join theorem preserves labels and counts."""
    with target.open("w", encoding="utf-8") as out:
        def line(s):
            print(s, file=out)

        check(len(tags) == (len(records) if modes == STEM else 0), "wrong tag count")
        dependency = "Cases" if tags else "Paired"
        line(f"""import {dependency}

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
            marks = tags[offset:offset + CHUNK]
            counts = tagged(fields(chunk.report()), marks)
            blocks.append((str(i), i, counts))
            line(f"def {name} : List Row := [")
            line(",\n".join(entries))
            line("]")
            line(f"private theorem check{i} : Checked {i} {name} {literal(counts)} := by decide +kernel\n")
            if marks:
                line(f"def tags{i} : List Cases.Tag := [")
                line(",\n".join(f"  {expr}" for expr, _ in marks))
                line("]")
                certify_tags(line, i, counts, "by decide +kernel")
        check(blocks, "empty certificate")
        finish(line, target.stem, blocks, tagged(fields(overall.report()), tags))
        return overall.report()


def finish(line, scope, blocks, totals):
    first = blocks[0][1]
    last = merge(line, blocks)
    line(f"def rows := block{last}")
    line(f"def totals : Summary := {literal(totals)}")
    line(f"theorem checked : Checked {first} rows totals := check{last}\n")
    if len(totals) > 19:
        line(f"def tags := tags{last}")
        line(f"def outcomes : Cases.Totals := {case_literal(totals)}")
        line(f"theorem paired : Cases.Certified rows tags outcomes := cut{last}")
    if scope == "Observed":
        check(first == 0, "incomplete start of split")
        if len(totals) > 19:
            line("""theorem transitions : Cases.totals rows tags = outcomes := paired.2.2

theorem joint : Checked 0 rows totals ∧ Cases.Certified rows tags outcomes :=
  ⟨checked, paired⟩

theorem binary (i : Nat) (hi : i < tags.length) (one : tags[i].distance = 1) :
    ∃ w, tags[i].witness = some w ∧ ∃ b, Binary32.bits[w.channel]? = some b ∧
      Binary32.output w.acc b - 128 = w.original :=
  paired.binary i hi one
""")
        line("""theorem each (j : Nat) (hj : j < rows.length) : rows[j].Correct j := by
  simpa using checked.row j hj

theorem counts : summary rows = totals := checked.2
""")
    line(f"end {NAMESPACE}.{scope}")


def connect(parts, records, modes, path, tags=()):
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
            if tags:
                line(f"def tags{i} := {name}.tags")
                certify_tags(line, i, counts, f"{name}.paired")
            blocks.append((str(i), i, counts))
        finish(line, "Observed", blocks, tagged(fields(overall.report()), tags))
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
    patterns = ",\n".join("  " + ", ".join(str(c[0]) for c in channels[i:i+4])
                            for i in range(0, len(channels), 4))
    bits = "def bits : List Nat := [\n" + patterns + "]"
    check(bits in (HERE / "Binary32.lean").read_text(encoding="utf-8"),
          "Lean binary32 bit patterns do not match the deployment")
    return channels


def annotation(raw, rows, index, cases):
    """Produce a tag and provisional counts. Lean recalculates from this row's predictions."""
    n, _, _ = COUNTS.unpack_from(raw)
    label = index % CLASSES + 1
    orders = {name: order(rows[name], label) for name in ("default", "single")}
    cases.observe(index, raw, rows, orders)
    if n != 1:
        return f"⟨{n}, none⟩", [0] * 7
    lane, x, old, new, *_ = WITNESS.unpack_from(raw, COUNTS.size)
    expr = f"⟨1, some ⟨{(lane - 1) % 32}, {x}, {old}, {new}⟩⟩"
    before, after = orders["default"], orders["single"]
    a, b = before.leaders[0], after.leaders[0]
    moved, lost, gained = a != b, a == label != b, a != label == b
    strict = not before.ties[0] and not after.ties[0]
    return expr, [1, moved, lost, gained, strict and moved, strict and lost, strict and gained]


def annotations(split, report, rows):
    cases = Cases(parameters())
    stream = lane_rows(directory(STEM) / f"{split}.lanes.xz", report["cases"]["lane_sha256"])
    tags = [annotation(raw, rows[i], i, cases) for i, raw in enumerate(stream) if i < len(rows)]
    if len(rows) == TOTAL:
        summary = cases.report(report["body"]["modes"]["single"],
                               report["logits"]["modes"]["single"]["errors"])
        check(summary == report["cases"], "inconsistent single-lane outcomes")
    return tags


def setup(path, cpu=False, stem=False):
    os.environ["LEAN_PATH"] = os.pathsep.join(filter(None, (str(path), os.environ.get("LEAN_PATH"))))
    modules = ["Quantization.ArgMax"]
    if cpu or stem:
        modules.append("Quantization.LitePortable")
    if stem:
        modules.append("Quantization.LiteGrid")
    subprocess.run(["lake", "--wfail", "build", *modules], cwd=ROOT, check=True)
    if stem:
        parameters()
    for name in (*PROOFS, *(["CPU"] if cpu else []), *(STEM_PROOFS if stem else [])):
        shutil.copyfile(HERE / f"{name}.lean", path / f"{name}.lean")
        replay_module(path, name)
    if stem:
        artifact.generate(path / "Compiled.lean")
        replay_module(path, "Compiled")
        shutil.copyfile(HERE / "Sweep.lean", path / "Sweep.lean")
        replay_module(path, "Sweep")
        catalog.generate(path / "Catalog.lean")
        replay_module(path, "Catalog")
        sparse_core.generate(path / "Specialized.lean")
        replay_module(path, "Specialized")


def certify(path, split, limit, modes, jobs):
    report = load(directory(modes) / f"{split}.json")
    rows = score_rows(directory(modes) / f"{split}.scores.xz", report["scores_sha256"], modes)
    # Exhaust the iterator even for a prefix so length and digest are verified.
    records = [row for i, row in enumerate(rows) if i < limit]
    tags = annotations(split, report, records) if modes == STEM else []
    print(f"{split}/{modes[0]}: encoding {len(records)} labeled rows", flush=True)
    parts = []
    if len(records) <= PART:
        stats = generate(records, path / "Observed.lean", modes, tags=tags)
    else:
        for start in range(0, len(records), PART):
            name = f"Part{start}"
            marks = tags[start:start + PART]
            stats = generate(records[start:start + PART], path / f"{name}.lean", modes, start, marks)
            parts.append((name, start, tagged(fields(stats), marks)))
        stats = connect(parts, records, modes, path, tags)
    if limit == TOTAL:
        check(stats == report["scores"], "mismatch with published score counts")
    print(f"{split}/{modes[0]}: Lean kernel checking {limit * len(ALL) * WIDTH:,} scores", flush=True)
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        tasks = [pool.submit(replay_module, path, name) for name, _, _ in parts]
        for i, task in enumerate(tasks):
            task.result()
            print(f"{split}/{modes[0]}: checked part {i + 1} of {len(parts)}", flush=True)
    replay_module(path, "Observed")
    roots = [*THEOREMS, "Observed.checked", "Observed.each", "Observed.counts"]
    if tags:
        roots.extend([*CASE_THEOREMS, "Observed.paired", "Observed.transitions", "Observed.joint",
                      "Observed.binary"])
    nanoda(path, "Observed", roots)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--laws", action="store_true",
                        help="only replay laws and the proof about the first-layer MLIR inputs")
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
            nanoda(path, "Cases", [*("Threshold." + x for x in STEM_THEOREMS),
                                    *("Binary32." + x for x in FLOAT_THEOREMS), *CASE_THEOREMS])
            nanoda(path, "Specialized", [
                *("Lookup." + x for x in LOOKUP_THEOREMS),
                *("Disagreements." + x for x in DISAGREEMENT_THEOREMS),
                *("Sparse." + x for x in SPARSE_THEOREMS),
                "Compiled.parameters", "Compiled.table", "Compiled.deployed",
                "Sweep.size", "Sweep.unique", "Sweep.interval", "Sweep.exact_range", "Sweep.covered",
                "Catalog.count", "Catalog.exhaustive", "Catalog.probe_inputs",
                "Catalog.exact", "Catalog.packed", "Specialized.size", "Specialized.checked",
                "Specialized.deployed", "Specialized.activation", "Specialized.suffix",
            ])
            if args.export:
                for module in (*STEM_PROOFS, "Compiled", "Sweep", "Catalog", "Specialized"):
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
                    for module in STEM_PROOFS:
                        shutil.copyfile(path / f"{module}.lean", dest / f"{module}.lean")
                for part in path.glob("Part*.lean"):
                    shutil.copyfile(part, dest / part.name)
                for module in (*PROOFS, "Observed"):
                    shutil.copyfile(path / f"{module}.lean", dest / f"{module}.lean")


if __name__ == "__main__":
    main()
