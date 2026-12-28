"""Replay the held-out table without an audio file, a model or a neural runtime."""
from plan import ASR, HERE, digest, load, read, require
from policy import PLAN, calls
from locked import DECISION, LOCK, frozen
from collections import Counter
import argparse
from pathlib import Path
from kernel import check
import speaker

from evidence import WORK, distance, score_with_jiwer, sha, show
from proof import source as asr_certificate, literal

MODULE = "WhisperHeldOut"
THEOREM = "WhisperTransfer.Capture.checked"
LABELS = ("kept", "restored", "lost", "stuck", "redirected")


def check_data(directory):
    bundle = frozen()
    rows, stats = load(directory)
    metadata = read(directory / "result.json")["metadata"]
    prior, _ = load(ASR / "evidence")
    ids = [r["uid"] for r in rows]
    require(ids == PLAN["held_out"] and len(ids) == len(set(ids)) == 160 and
            not set(ids) & {r["uid"] for r in prior} and
            Counter(x.split("-")[0] for x in ids) ==
            Counter({r["uid"].split("-")[0]: 4 for r in prior}), "wrong utterance split")
    require(metadata["decision"] == DECISION and metadata["lock"] == LOCK and
            sha(metadata["plugin_sha256"]) and sha(metadata["runs_sha256"]) and
            set(stats["systems"]) == {"dnnl", "recode", "repair", "raw_repair"},
            "wrong test settings")
    expected = calls((), len(rows), stats["systems"]["dnnl"]["decisions"])
    expected.update(calls(bundle["ids"], len(rows), stats["systems"]["repair"]["decisions"]))
    require(metadata["onednn"] == dict(isa="AVX2", version="3.15.0", implementation="gemm:jit",
                                      calls=sum(expected.values()), shapes=dict(expected)),
            "wrong AVX2 call inventory")
    return rows, stats


def label(target, direct, repair):
    if direct == target:
        return "kept" if repair == target else "lost"
    if repair == target:
        return "restored"
    return "stuck" if direct == repair else "redirected"


def report(rows):
    flows = {k: dict.fromkeys(LABELS, 0) for k in ("words", "tokens", "reference")}
    lower = higher = equal = 0
    for row in rows:
        base, direct, patch = [row["streams"][row["route"][k]] for k in ("recode", "dnnl", "repair")]
        for key in ("words", "tokens"):
            flows[key][label(base[key], direct[key], patch[key])] += 1
        ref = row["reference"]
        flows["reference"][label(ref, direct["words"], patch["words"])] += 1
        d, p = distance(ref, direct["words"]), distance(ref, patch["words"])
        lower += p < d
        higher += p > d
        equal += p == d
    return dict(**flows, edit_costs=dict(lower=lower, higher=higher, equal=equal),
                speakers=speaker.report(rows))


def uid_numbers(ids):
    # ASCII IDs always begin with a nonzero byte. The integer encoding is reversible.
    return literal(int.from_bytes(s.encode("ascii"), "big") for s in ids)


def source(rows, stats, metrics):
    core, names = asr_certificate(rows, stats)
    previous = [r["uid"] for r in load(ASR / "evidence")[0]]
    extra = (HERE / "Transfer.lean").read_text().removeprefix("import Std")
    lines = [core, extra, "namespace WhisperTransfer.Capture", "open ASR ASR.Capture",
             "set_option maxRecDepth 16384", "set_option maxHeartbeats 20000000",
             f"def previous : List Nat := {uid_numbers(previous)}",
             f"def planned : List Nat := {uid_numbers(PLAN['held_out'])}",
             f"def actual : List Nat := {uid_numbers([r['uid'] for r in rows])}",
             f"def paired := (run{names.index('dnnl')}.zip run{names.index('repair')})",
             "def cohort := run0.zip paired",
             "def costs := paired.map fun (a,b) => compare (errors a.reference a.output)"
             " (errors b.reference b.output)"]
    lines.append(speaker.source(rows, metrics["speakers"]))
    goals = ["(type_of% ASR.Capture.checked)", "(type_of% speakerSensitivity)", "(actual = planned ∧ actual.Nodup ∧ "
             "actual.length = cohort.length ∧ actual.length = 160 ∧ "
             "actual.all (fun i => decide (i ∉ previous)) = true)"]
    proofs = ["ASR.Capture.checked", "speakerSensitivity", "by decide +kernel"]
    for key, target, field in (("words", "output", "output"), ("tokens", "tokens", "tokens"),
                               ("reference", "reference", "output")):
        n = ", ".join(str(metrics[key][name]) for name in LABELS)
        lines.append(f"def {key} := cohort.map fun (u,d,p) => (u.{target}, d.{field}, p.{field})")
        goals.append(f"Accounted {key} ⟨{n}⟩")
        proofs.append("account _ _ (by decide +kernel)")
    if stats["identical_captures"]["raw_repair=repair"] == len(rows):
        goals.append(f"run{names.index('repair')} = run{names.index('raw_repair')}")
        proofs.append("rfl")
    changes = metrics["edit_costs"]
    goals += [f"(costs.count .gt = {changes['lower']} ∧ costs.count .lt = {changes['higher']}"
              f" ∧ costs.count .eq = {changes['equal']})"]
    proofs += ["by decide +kernel"]
    lines += ["theorem checked : " + " ∧\n    ".join(goals) + " :=",
              "  ⟨" + ",\n   ".join(proofs) + "⟩", "#print axioms checked",
              "end WhisperTransfer.Capture", ""]
    return "\n".join(lines)


def prove(directory, out, nanoda):
    rows, stats = check_data(directory)
    metrics = report(rows)
    receipt = dict(table_sha256=digest(directory / "utterances.jsonl"),
                   metadata_sha256=digest(directory / "result.json"), metrics=metrics)
    result = check(MODULE, THEOREM, source(rows, stats, metrics), out, receipt,
                   directory / "verified.json", nanoda)
    print(THEOREM, stats["utterances"], "utterances,", stats["reference_words"], "words")
    for key, s in stats["systems"].items():
        print(f"{key:11} {s['minimum_edits']:4} edits  {s['wer_percent']:9.5f}% WER")
    for key, item in metrics.items():
        print(key, item)
    if nanoda:
        print("Nanoda", result["independent"]["declarations"], "declarations")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--evidence", type=Path, default=HERE / "holdout")
    p.add_argument("--out", type=Path, default=WORK / "transfer-replay")
    p.add_argument("--nanoda", action="store_true")
    quick = p.add_mutually_exclusive_group()
    quick.add_argument("--jiwer-only", action="store_true", help="metric cross-check without Lean")
    quick.add_argument("--uid", help="inspect one utterance without Lean or transcript strings")
    quick.add_argument("--summary", action="store_true", help="quick count replay without Lean")
    a = p.parse_args()
    if a.nanoda and (a.uid or a.summary or a.jiwer_only):
        p.error("--nanoda requires a full proof replay")
    if a.uid:
        rows, stats = check_data(a.evidence.resolve())
        show(rows, stats, a.uid)
        row = next(t for t in rows if t["uid"] == a.uid)
        full, direct, patch = [row["streams"][row["route"][k]] for k in ("recode", "dnnl", "repair")]
        for k in ("words", "tokens"):
            print(k, label(full[k], direct[k], patch[k]))
        print("reference", label(row["reference"], direct["words"], patch["words"]))
    elif a.summary:
        rows, stats = check_data(a.evidence.resolve())
        for k, s in stats["systems"].items():
            print(k, s["minimum_edits"], "edits,", s["wer_percent"], "% WER")
        for k, counts in report(rows).items():
            print(k, counts)
    elif a.jiwer_only:
        score_with_jiwer(*check_data(a.evidence.resolve()))
        print("all four systems matched JiWER")
    else:
        prove(a.evidence.resolve(), a.out.resolve(), a.nanoda)
