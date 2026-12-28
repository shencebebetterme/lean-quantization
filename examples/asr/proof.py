"""Rebuild minimum-edit certificates from relabeled traces using only Python stdlib and Lean."""
import argparse
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

from evidence import BUDGET, HERE, ROOT, WORK, digest, dump, first_change, load, read, require

MODULE = "WhisperCapture"
THEOREM = "ASR.Capture.checked"


def literal(values):
    return "[" + ",".join(str(int(k)) for k in values) + "]"


def certify_cell(cell, rows, stats, names, lines, theorem):
    """Bind an integer projection, binary32 score reversal and all timed schedules."""
    require(len(rows) == 1 and cell["key"] == "past_key_values.1.encoder.value" and
            cell["position"] == [0, 5, 147, 23], "not the observed V coordinate")
    dot = cell["dot"]
    precise, raw = cell["recode"], cell["raw"]
    require(dot["exact"] == precise["integer"] and dot["raw"] == raw["integer"] and
            cell.get("dnnl", raw) == raw, "inconsistent integer probes")
    k, = dot["saturated"]
    before = dot["pairs"][k]
    after = min(max(before, -32768), 32767)
    data = [dot["zero"], dot["column_sum"], dot["exact"], dot["raw"]]
    args = ", ".join([literal(dot["pairs"]), *[str(int(x)) for x in data]])
    lines.append(f"def dot : Cell.Dot := ⟨{args}⟩")
    theorem("projection", f"Cell.Saturated dot {int(k)} ({int(before)}) ({after})",
            "by unfold Cell.Saturated; decide +kernel")
    index = ((1*6 + 5)*1500 + 147)*64 + 23
    theorem("singleCell", f"Cell.Single {index} {int(precise['cache_bits'])} {int(raw['cache_bits'])}",
            "Cell.single _ _ _ (by decide +kernel)")
    row, = rows
    e = row["streams"][row["route"]["pair"]]["versus_recode"]
    scores = []
    for pair in e["scores"]:
        for v in pair:
            word = struct.pack("<f", v)
            require(struct.unpack("<f", word)[0] == v, "first-divergence score is not binary32")
            scores.append(struct.unpack("<I", word)[0])
    theorem("overtake", "Cell.Overtake " + " ".join(map(str, scores)),
            "by unfold Cell.Overtake; decide +kernel")
    n = stats["systems"]["recode"]["decisions"] - 1
    solo = [f"read{i:02}" for i in range(1, n+1)]
    require(cell["solo_costs"] == [stats["systems"][s]["minimum_edits"] for s in solo],
            "missing singleton outcomes")
    lines.append("def solo : List Nat := [" + ", ".join(f"total run{names.index(s)}" for s in solo) + "]")
    i, j = map(int, cell["schedule"])
    t, p, reset = int(cell["trigger_step"]), names.index("pair"), names.index("reset")
    theorem("delay", f"solo.length + 1 = steps run0 ∧ {j} < {t} ∧ "
            f"events run{p} run0 = [some {t}] ∧ events run{reset} run0 = [none]",
            "by decide +kernel")
    theorem("minimumTwo", f"Cell.MinimumTwo (total run0) solo {i} {j} (total run{p})",
            "Cell.minimal _ _ _ _ _ (by decide +kernel)")


def source(rows, stats, cell=None):
    body = (HERE / "Edit.lean").read_text(encoding="utf8")
    if cell:
        imports, remaining = (HERE / "Cell.lean").read_text(encoding="utf8").split("\n\n", 1)
        body = imports + "\n" + body + "\n" + remaining
    lines = [body, "namespace ASR.Capture",
             "set_option maxRecDepth 16384", "set_option maxHeartbeats 10000000"]
    words, seen, entries, proofs, goals = {}, {}, {}, [], []

    def constant(xs):
        key = tuple(xs)
        if key not in words:
            name = f"l{len(words)}"
            words[key] = name
            lines.append(f"def {name} : List Nat := {literal(xs)}")
        return words[key]

    def utterance(row, output):
        args = constant(row["reference"]), constant(output["words"]), constant(output["tokens"])
        if args not in entries:
            name = f"u{len(entries)}"
            entries[args] = name
            lines.append(f"def {name} : Utterance := ⟨{', '.join(args)}⟩")
        return entries[args]

    def theorem(name, statement, proof):
        proofs.append(name)
        goals.append(f"({statement})")
        lines.append(f"theorem {name} : {statement} := {proof}")

    names = ["recode", *sorted(set(stats["systems"]) - {"recode"})]
    for i, name in enumerate(names):
        counts = stats["systems"][name]
        outputs = [row["streams"][row["route"][name]] for row in rows]
        records = tuple(utterance(r, t) for r, t in zip(rows, outputs, strict=True))
        prior = seen.setdefault(records, i)
        definition = "[" + ",".join(records) + "]" if prior == i else f"run{prior}"
        lines.append(f"def run{i} : List Utterance := {definition}")
        args = [BUDGET, len(rows), stats["reference_words"], counts["decisions"], counts["minimum_edits"]]
        statement = f"Verified run{i} " + " ".join(str(int(k)) for k in args)
        proof = "certify _ _ _ _ _ _ (by decide +kernel)" if prior == i else f"verified{prior}"
        theorem(f"verified{i}", statement, proof)
        if i > 0:
            first = [first_change(t["tokens"], row["streams"][0]["tokens"])
                     for row, t in zip(rows, outputs, strict=True)]
            events = ",".join("none" if k is None else f"some {k}" for k in first)
            lines.append(f"def d{i} : List (Option Nat) := [{events}]")
            c = counts["versus_recode"]
            values = [c["token_sequences"], c["texts"], c["word_edits"]]
            comparison = f"Compared run{i} run0 d{i} " + " ".join(str(int(v)) for v in values)
            theorem(f"compare{i}", comparison, "by unfold Compared; decide +kernel")
    if cell:
        certify_cell(cell, rows, stats, names, lines, theorem)
    lines += ["theorem checked : " + " ∧\n    ".join(goals) + " :=",
              "  ⟨" + ", ".join(proofs) + "⟩", "#print axioms checked", "end ASR.Capture", ""]
    return "\n".join(lines), names


def prove(directory, dest, nanoda):
    rows, stats = load(directory)
    cell = read(directory / "result.json")["metadata"].get("cell")
    require(len(stats["systems"]) >= 2, "expected paired trajectories")
    payload, names = source(rows, stats, cell)
    dest.mkdir(parents=True, exist_ok=True)
    require(dest.resolve() != directory.resolve(), "write proofs separately from evidence")
    (dest / "verified.json").unlink(missing_ok=True)
    path = dest / f"{MODULE}.lean"
    path.write_text(payload, encoding="utf8")
    result = dict(names=names, root=THEOREM, source_sha256=digest(path),
                  table_sha256=digest(directory / "utterances.jsonl"))
    with tempfile.TemporaryDirectory() as tmp:
        cmd = ["lake", "env", "lean", "-DwarningAsError=true", "-R", dest,
               "-o", Path(tmp) / f"{MODULE}.olean", path]
        p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=900)
        (dest / "lean.log").write_text(p.stdout + p.stderr)
        axioms = "[propext, Classical.choice, Quot.sound]" if cell else "[propext, Quot.sound]"
        require(p.returncode == 0 and not p.stderr and
                f"'{THEOREM}' depends on axioms: {axioms}" in p.stdout,
                "Lean verification failed: " + (p.stderr + p.stdout)[:1500])
        if nanoda:
            sys.path.insert(1, str(ROOT / "scripts"))
            from linear_replay import replay_module
            result["independent"] = replay_module(MODULE, THEOREM, Path(tmp))
    recorded = directory / "verified.json"
    if recorded.is_file():
        record = read(recorded)
        require(all(record[k] == v for k, v in result.items()), "recorded proof changed")
    dump(dest / "verified.json", result)
    print(THEOREM, stats["utterances"], "utterances,", stats["reference_words"], "words")
    for name in names:
        if cell and name.startswith("read"):
            continue
        s = stats["systems"][name]
        print(f"{name:12} {s['minimum_edits']:5} edits {s['wer_percent']:9.5f}% WER "
              f"{s['decisions']:6} token decisions")
    if nanoda:
        print("Nanoda checked", result["independent"]["declarations"], "declarations")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--evidence", type=Path, default=HERE / "evidence")
    p.add_argument("--out", type=Path, default=WORK / "replay")
    p.add_argument("--nanoda", action="store_true")
    a = p.parse_args()
    prove(a.evidence.resolve(), a.out.resolve(), a.nanoda)
