"""Replay the first 16 ARC test questions per split on the ORT CPU provider."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import filecmp
from hashlib import sha256 as digest
import json
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / "arc"))
import evaluate as protocol

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer

import arc_proof
from arc_scores import certify, compare, summarize
from audit import check
from qworker import VOCAB
from verify import check_cpu, launch, sha256

MODELS = {
    "qwen25": ("qwen05", "{key}.onnx", "qwen.json"),
    "qwen3": ("Qwen3-0.6B-ONNX", "{key}/model.onnx", "qwen3.json"),
}
STANDARD = ("stock", "perm", "recode")
CONTROL = ("raw", "sparse")
ADJACENT = ("adjacent", "except", "both")
LIMIT = 16


@dataclass(frozen=True)
class Job:
    key: str
    native: bool
    optimized: bool

    @property
    def name(self):
        return ("optimized-" if self.optimized else "") + ("native-" if self.native else "") + self.key


def jobs(args):
    for native in (False, True):
        if (native and args.guest_only) or (not native and args.native_only):
            continue
        for key in STANDARD + (CONTROL if args.custom else ()):
            yield Job(key, native, False)
        if args.adjacent and not native:
            for key in ADJACENT:
                yield Job(key, native, False)
        if args.optimized:
            for key in STANDARD:
                yield Job(key, native, True)


def prepare(args, pins):
    prefix, variant, source = MODELS[args.family]
    model = json.loads((HERE / source).read_text(encoding="utf-8"))
    graphs = {}
    for key in STANDARD + (CONTROL if args.custom else ()):
        path = (args.cache / prefix / "onnx/model_int8.onnx" if key == "stock" else
                args.output / variant.format(key=key))
        check(sha256(path) == model["graphs"][key], f"wrong {key} graph")
        graphs[key] = path
    name = f"{prefix}/tokenizer.json"
    tokenizer = args.cache / name
    check(sha256(tokenizer) == model["assets"][name], "unexpected tokenizer")
    protocol.download(args.cache, offline=args.offline)
    t = Tokenizer.from_file(str(tokenizer))
    codes = protocol.labels(t)
    check(codes == pins["answer_ids"], "unexpected answer tokens")
    prompts, questions, hashes = [], [], digest()
    names = {Path(file).parent.name: pq.read_table(args.cache / file, columns=["id"])["id"].to_pylist()
             for file in protocol.SPLITS}
    for split, row, n, gold, ids in protocol.examples(args.cache, t, codes, LIMIT):
        raw = np.asarray([len(ids), *ids], dtype="<i4")
        hashes.update(raw)
        prompts.append(ids)
        questions.append(dict(split=split, row=row, id=names[split][row], choices=n, gold=gold,
                              length=len(ids), prompt_sha256=digest(raw).hexdigest()))
    check(len(questions) == 2 * LIMIT and [q["id"] for q in questions] == pins["ids"] and
          hashes.hexdigest() == pins["prompts_sha256"], "ARC prompt selection changed")
    info = dict(family=args.family, protocol="plain-v1", per_split=LIMIT, questions=questions,
                answer_ids=codes, prompts_sha256=hashes.hexdigest(), tokens=sum(map(len, prompts)),
                graphs={k: model["graphs"][k] for k in graphs}, tokenizer_sha256=model["assets"][name])
    return graphs, tokenizer, prompts, info


def checked(path, expected):
    check(path.stat().st_size == 2 * LIMIT * VOCAB * 4, f"wrong row count in {path}")
    actual = sha256(path)
    check(actual == expected, f"{path} full vocabulary digest {actual}, expected {expected}")


def collect(args, pins, batch, graphs, prompts, library, directory):
    guest = [args.qemu, "-cpu", "Haswell-v2"]
    expected = pins[args.family]
    with tempfile.TemporaryDirectory(prefix="arc-", dir=directory) as tmp:
        work = Path(tmp)
        if not args.replay and not args.native_only:
            check_cpu(work, guest, args.guest_only)
        inputs = work / "ids.json"
        protocol.write_json(inputs, prompts)

        def capture(job):
            final = directory / f"{job.name}.f32"
            if args.replay or (args.resume and final.exists()):
                checked(final, expected[job.name])
                return
            output = work / final.name
            cmd = [HERE / "arc_worker.py", graphs[job.key], inputs, output, args.family]
            if job.key in CONTROL:
                cmd.extend(["--library", library])
            if job.optimized:
                cmd.append("--optimized")
            launch([] if job.native else guest, cmd)
            checked(output, expected[job.name])
            output.replace(final)

        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            list(pool.map(capture, batch))
    return {j.name: np.memmap(directory / f"{j.name}.f32", mode="r", dtype="<f4",
                              shape=(2 * LIMIT, VOCAB)) for j in batch}


def local(graphs, info, directory):
    """Reproduce the Qwen2.5 generation controls and cross both edits."""
    from arc_factor import compose
    from qproj import local_graphs

    paths, proof = local_graphs(graphs["stock"], graphs["perm"], directory)
    pinned = json.loads((HERE / "qwen.json").read_text())["graphs"]
    pinned["both"] = "464b852d47ffd037210ad8bebc465405224a4756558ffa9193174845ac257a88"
    paths["both"] = directory / "both.onnx"
    compose(graphs["stock"], paths["adjacent"], directory / "same.onnx")
    check(filecmp.cmp(paths["adjacent"], directory / "same.onnx", shallow=False), "wrong local edit")
    compose(paths["except"], paths["adjacent"], paths["both"])
    for key in ADJACENT:
        check(sha256(paths[key]) == pinned[key], "unexpected adjacent control graph")
        info["graphs"][key] = pinned[key]
    info["adjacent_order"] = proof
    return graphs | paths


def compare_reference(where, job, info, result, directory, *, fresh):
    reference = json.loads((where / "summary.json").read_text())
    for key in ("protocol", "answer_ids", "tokenizer_sha256"):
        check(reference[key] == info[key], f"wrong reference {key}")
    check(reference["model_proto_sha256"] == info["graphs"][job.key] and
          reference["optimized"] == job.optimized and reference["threads"] == 4,
          "incompatible reference session")
    found = pq.read_table(where / "decisions.parquet").to_pylist()
    scores = np.fromfile(where / "choices.f32", dtype="<f4").reshape(len(found), 5)
    answers = np.fromfile(where / "predicted.i32", dtype="<i4").reshape(len(found))
    check(digest(scores).hexdigest() == reference["scores_sha256"] and
          digest(answers).hexdigest() == reference["predicted_sha256"], "bad reference files")
    subset = [(row, i) for i, row in enumerate(found) if row["row"] < LIMIT]
    local = np.fromfile(directory / f"{job.name}.choices.f32", dtype="<f4").reshape(-1, 5)
    for q, r, (ref, i) in zip(info["questions"], result["rows"], subset, strict=True):
        check(all(q[k] == ref[k] for k in ("split", "row", "choices", "gold", "length")) and
              ref["last_sha256"] == r["last_sha256"] and
              r["prediction"] == ref["prediction"] == answers[i] and
              local[r["sample_id"]].tobytes() == scores[i].tobytes(), "ARC reference mismatch")
    if fresh:
        check(reference["requests"] == len(subset) and
              reference["prompts_sha256"] == info["prompts_sha256"] and
              all(result[k] == reference[k] for k in
                  ("stats", "final_logits_sha256", "scores_sha256", "predicted_sha256")),
              "independent evaluation differs")
        check(filecmp.cmp(where / "full.f32", directory / f"{job.name}.f32", shallow=False),
              "independent vocabulary capture changed")
    return dict(reference_rows=len(found), checked=len(subset), final_logits_sha256=reference["final_logits_sha256"])


def references(args, batch, graphs, tokenizer, library, info, results, directory):
    comparisons = {}
    for job in batch:
        if not job.native:
            continue
        if args.protocol_check:
            with tempfile.TemporaryDirectory(prefix="arc-reference-") as tmp:
                where = Path(tmp)
                command = [sys.executable, protocol.__file__, "--model", graphs[job.key],
                           "--tokenizer", tokenizer, "--cache", args.cache, "--output", where,
                           "--offline", "--limit", str(LIMIT), "--threads", "4", "--capture"]
                if job.optimized:
                    command.append("--optimized")
                if job.key in CONTROL:
                    command.extend(["--plugin", library])
                subprocess.run(command, check=True)
                comparisons[job.name] = compare_reference(
                    where, job, info, results[job.name], directory, fresh=True)
        if args.reference and not job.optimized:
            where = args.reference / job.key
            if (where / "summary.json").is_file():
                comparisons["archive-" + job.name] = compare_reference(
                    where, job, info, results[job.name], directory, fresh=False)
    if args.reference:
        check("archive-native-stock" in comparisons, "no archived stock run")
    return comparisons


def run(args):
    pins = json.loads((HERE / "arc.json").read_text(encoding="utf-8"))
    batch = list(jobs(args))
    graphs, tokenizer, prompts, info = prepare(args, pins)
    directory = args.output / "mlas-arc"
    directory.mkdir(exist_ok=True)
    library = args.library or args.output / "kernel.so"
    if args.custom and (not args.replay or args.protocol_check):
        info["kernel_sha256"] = sha256(library)
    targets = ["qgreedy", "qorder"] if args.isolate or args.gain or args.adjacent else ["qgreedy"]
    if args.gain or args.direct:
        targets.append("Quantization.Pair.Zero")
    if args.adjacent:
        targets.append("Quantization.Choice")
    subprocess.run(["lake", "--wfail", "build", *targets], check=True, cwd=ROOT)
    with tempfile.TemporaryDirectory(prefix="arc-local-", dir=directory) as work:
        models = local(graphs, info, Path(work)) if args.adjacent else graphs
        if args.guards:
            from guard_run import single_site
            single_site(Path(work))
        full = collect(args, pins, batch, models, prompts, library, directory)
    questions = info["questions"]
    widths = np.array([q["choices"] for q in questions], dtype=np.uint8)
    widths.tofile(directory / "widths.u8")
    results = {k: summarize(directory, k, y, questions, info["answer_ids"], widths) for k, y in full.items()}
    certify(directory, results)
    representatives = {}
    for key, result in results.items():
        first = representatives.setdefault(result["final_logits_sha256"], key)
        if first != key:
            check(filecmp.cmp(directory / f"{first}.f32", directory / f"{key}.f32", shallow=False),
                  f"different vocabulary rows for {first} and {key}")
            result["byte_equal_to"] = first
    archive = references(args, batch, graphs, tokenizer, library, info, results, directory)
    report = dict(**info, replay=args.replay, results=results, references=archive,
                  comparisons=compare(questions, full, results))
    if args.isolate:
        from arc_prefix import isolate
        isolated = isolate(args, graphs, directory, prompts, questions, info["answer_ids"], full)
        encoded = json.dumps(isolated, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        check(digest(encoded).hexdigest() == pins["prefix"][args.family], "prefix experiment changed")
        report["isolation"] = isolated
    if args.gain:
        from arc_gain import gain
        found = gain(args, graphs, directory, prompts, questions, info["answer_ids"], full)
        encoded = json.dumps(found, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        check(digest(encoded).hexdigest() == pins["gain"][args.family], "gain experiment changed")
        report["gain"] = found
    if args.direct:
        import direct_run
        report["direct"] = direct_run.run(args, graphs, directory, prompts, questions, info["answer_ids"],
                                           full, library)
    if args.guards:
        import guard_run
        report["guards"] = guard_run.run(args, graphs, directory, prompts, questions, info["answer_ids"],
                                           full, results, library)
    arc_proof.verify(report)
    protocol.write_json(directory / "trace.json", report)
    print("PASS", len(questions), "questions on", len(results), "routes")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", required=True, choices=MODELS)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="prepared Qwen directory")
    parser.add_argument("--qemu", type=Path, default=Path("qemu-x86_64"))
    parser.add_argument("--jobs", type=int, choices=range(1, 11), default=1)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--optimized", action="store_true", help="also use ORT_ENABLE_ALL")
    parser.add_argument("--custom", action="store_true", help="add raw and sparse AVX2 controls")
    parser.add_argument("--isolate", action="store_true", help="isolate one projection on the first changed answer")
    parser.add_argument("--gain", action="store_true", help="isolate one pair correction on the first gained answer")
    parser.add_argument("--adjacent", action="store_true", help="test Qwen2.5's layer 3 swap and its complement")
    parser.add_argument("--direct", action="store_true",
                        help="test individual zero rows in the original Qwen2.5 layout, includes --adjacent")
    parser.add_argument("--guards", action="store_true",
                        help="test automatic whole-row and pair corrections, includes --adjacent")
    parser.add_argument("--library", type=Path, help="control library for --custom")
    parser.add_argument("--protocol-check", action="store_true", help="repeat native runs through evaluate.py")
    parser.add_argument("--reference", type=Path, help="compare existing evaluate.py runs in DIR/stock etc.")
    cpu = parser.add_mutually_exclusive_group()
    cpu.add_argument("--guest-only", action="store_true")
    cpu.add_argument("--native-only", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--replay", action="store_true", help="use existing pinned vocabulary captures")
    mode.add_argument("--resume", action="store_true", help="reuse complete captures after an interruption")
    args = parser.parse_args()
    if args.direct or args.guards:
        args.adjacent = True
    if args.guest_only and (args.protocol_check or args.reference):
        parser.error("native reference checks require native captures")
    if args.native_only and (args.isolate or args.gain or args.adjacent):
        parser.error("--isolate, --gain, --direct, --guards and --adjacent require the guest runs")
    if args.adjacent and args.family != "qwen25":
        parser.error("--adjacent, --direct and --guards require Qwen2.5")
    run(args)


if __name__ == "__main__":
    main()
