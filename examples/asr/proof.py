"""Rebuild minimum-edit certificates from relabeled traces using only Python stdlib and Lean."""
import argparse
from pathlib import Path
import subprocess
import sys
import tempfile

from evidence import BUDGET, HERE, ROOT, WORK, digest, dump, first_change, load, require

MODULE = "WhisperCapture"
THEOREM = "ASR.Capture.checked"


def literal(values):
    return "[" + ",".join(str(int(k)) for k in values) + "]"


def source(rows, stats):
    lines = [(HERE / "Edit.lean").read_text(encoding="utf8"), "namespace ASR.Capture",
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
    lines += ["theorem checked : " + " ∧\n    ".join(goals) + " :=",
              "  ⟨" + ", ".join(proofs) + "⟩", "#print axioms checked", "end ASR.Capture", ""]
    return "\n".join(lines), names


def prove(directory, dest, nanoda):
    rows, stats = load(directory)
    payload, names = source(rows, stats)
    dest.mkdir(parents=True, exist_ok=True)
    path = dest / f"{MODULE}.lean"
    path.write_text(payload, encoding="utf8")
    result = dict(names=names, root=THEOREM, source_sha256=digest(path),
                  table_sha256=digest(directory / "utterances.jsonl"))
    with tempfile.TemporaryDirectory() as tmp:
        cmd = ["lake", "env", "lean", "-DwarningAsError=true", "-R", dest,
               "-o", Path(tmp) / f"{MODULE}.olean", path]
        p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=900)
        (dest / "lean.log").write_text(p.stdout + p.stderr)
        require(p.returncode == 0 and not p.stderr and
                f"'{THEOREM}' depends on axioms: [propext, Quot.sound]" in p.stdout,
                "Lean verification failed: " + (p.stderr + p.stdout)[:1500])
        if nanoda:
            sys.path.insert(1, str(ROOT / "scripts"))
            from linear_replay import replay_module
            result["independent"] = replay_module(MODULE, THEOREM, Path(tmp))
    dump(dest / "verified.json", result)
    print(THEOREM, stats["utterances"], "utterances,", stats["reference_words"], "words")
    for name in names:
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
