"""Measure integer LiteRT and eight independently compiled IREE CPU graphs per input."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from importlib.metadata import version
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
from time import monotonic

from corpus import CLASSES, SPLITS, TOTAL, archive, check, samples
from protocol import ALL, DEPLOYMENTS, HERE, LAYERS, ROW_BYTES, pack, unpack

sys.path.insert(0, str(HERE.parent))
from experiment import compare, equal, original
from lowering import compile_graph, run_graph
from network import (ASSETS, LABELS, LOGITS, MODEL, asset, extract, images, interpreter,
                     invoke, schema, suffix)


def model_files(cache, offline):
    data = asset(cache, MODEL, offline)
    labels = asset(cache, LABELS, offline).decode().splitlines()
    check(len(labels) == CLASSES + 1 and labels[0] == "background"
          and labels[1].startswith("tench,") and labels[1000].startswith("toilet tissue,"),
          "model label order changed")
    model = schema.ModelT.InitFromObj(schema.Model.GetRootAsModel(data, 0))
    lite = interpreter(data)
    return model, lite, extract(model, lite), labels


class Runner:
    """One single-threaded interpreter and IREE local-sync contexts per process."""

    def __init__(self, cache, output):
        from iree.runtime import load_vm_flatbuffer_file

        self.model, self.lite, self.layers, self.labels = model_files(cache, True)
        self.after_first = suffix(self.model, 1)
        self.tail = suffix(self.model, LAYERS)
        self.graphs = {
            name: load_vm_flatbuffer_file(str(output / name / "model.vmfb"), driver="local-sync")
            for mode in DEPLOYMENTS for name in (mode, mode + "-taps")
        }

    def run(self, example):
        photo = example.read()
        rgb = images(photo)["crop"]
        case = original(self.lite, self.tail, self.model, self.layers, self.labels, rgb)
        case.logits["source"] = case.taps[-1]
        for mode in DEPLOYMENTS:
            # Tap builds localize differences. Independently compiled deployment
            # builds have a single return and can fuse away observation points.
            outputs = self.graphs[mode + "-taps"].main(case.feed)
            compare(mode, [value.to_host() for value in outputs], case, self.after_first,
                    self.tail, self.labels)
            logits = self.graphs[mode].main(case.feed).to_host()
            scores = invoke(self.tail, LOGITS, logits)
            equal(logits, case.logits[mode], f"{mode}: tap vs deployment logits")
            equal(scores, case.scores[mode], f"{mode}: tap vs deployment scores")
            case.logits[mode], case.scores[mode] = logits, scores
        return pack(example.label, photo, rgb, case.results, case.logits, case.scores)


def init_worker(cache, output, runner_class):
    global runner
    runner = runner_class(cache, output)


def measure(example):
    return runner.run(example)


def compile_all(cache, output, examples):
    """Arm TOSA and the IREE command line serve as control runs on row zero of each split."""
    model, lite, layers, labels = model_files(cache, True)
    cases = []
    after_first, tail = suffix(model, 1), suffix(model, LAYERS)
    for split, items in examples.items():
        rgb = images(items[0].read())["crop"]
        cases.append((split, original(lite, tail, model, layers, labels, rgb)))
    programs = {}
    for mode in DEPLOYMENTS:
        for taps in (True, False):
            name = mode + "-taps" if taps else mode
            print(f"Compiling {name} and running Arm/IREE controls", flush=True)
            graph, runners = compile_graph(output / name, layers, mode, taps)
            programs[name] = sha256(graph).hexdigest()
            for split, case in cases:
                values = run_graph(graph, runners, case.feed, LAYERS if taps else 1)
                if taps:
                    compare(mode, values, case, after_first, tail, labels)
                else:
                    equal(values[0], case.logits[mode], f"{mode}/{split}: TOSA tap vs deployment")
    return programs, {split: case.results for split, case in cases}


def capture(cache, output, workers, examples, runner_class, compile_programs, modes):
    programs, controls = compile_programs(cache, output, examples)
    packages = ("ai-edge-litert", "numpy", "pillow", "tosa-tools", "iree-base-compiler",
                "iree-base-runtime")
    manifest = {
        "packages": {p: version(p) for p in packages},
        "coral_sha256": {name: ASSETS[name][1] for name in (MODEL, LABELS)},
        "tosa_sha256": programs,
        "splits": {},
    }
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn"),
                             initializer=init_worker, initargs=(cache, output, runner_class)) as pool:
        for split, items in examples.items():
            start = monotonic()
            h = sha256()
            with (output / f"{split}.rows").open("xb") as stream:
                for i, row in enumerate(pool.map(measure, items, chunksize=2), 1):
                    if i == 1:
                        data = unpack(row[:ROW_BYTES], modes)[3]
                        for mode in modes:
                            observed = data[mode]
                            actual = (observed[0].hex(), sha256(observed[1]).hexdigest(),
                                      sha256(observed[2]).hexdigest())
                            expected = tuple(controls[split][mode][key] for key in
                                             ("activations_sha256", "logits_sha256", "scores_sha256"))
                            check(actual == expected, f"Arm/IREE control mismatch: {split}/{mode}")
                    h.update(row)
                    stream.write(row)
                    if i % 250 == 0 or i == len(items):
                        print(f"{split}: {i}/{len(items)} images in {monotonic() - start:.1f}s",
                              flush=True)
            manifest["splits"][split] = {
                "archive_sha256": SPLITS[split][2],
                "count": len(items),
                "rows_sha256": h.hexdigest(),
            }
            (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n",
                                                   encoding="utf-8")


def main(runner_class=Runner, compile_programs=compile_all, modes=ALL, description=__doc__):
    parser = argparse.ArgumentParser(description=description)
    cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    parser.add_argument("--cache", type=Path, default=cache / "lean-quantization" / "coral")
    parser.add_argument("--offline", action="store_true", help="require cached, verified files")
    parser.add_argument("--split", choices=[*SPLITS, "all"], default="matched")
    parser.add_argument("--limit", type=int, default=TOTAL, help="smoke test a prefix per split")
    parser.add_argument("--workers", type=int, default=1, help="CPU processes (one thread each)")
    parser.add_argument("--export", type=Path, required=True, help="write to a new directory")
    args = parser.parse_args()
    if args.export.exists() or args.workers < 1 or not 1 <= args.limit <= TOTAL:
        parser.error("use a fresh --export directory, positive --workers and --limit 1..10000")
    model_files(args.cache, args.offline)
    examples = {}
    for split in SPLITS if args.split == "all" else [args.split]:
        print(f"Verifying ImageNetV2 {split}", flush=True)
        path = archive(args.cache, split, args.offline)
        examples[split] = samples(path, split)[:args.limit]
    args.export.mkdir(parents=True)
    capture(args.cache, args.export, min(args.workers, args.limit), examples,
            runner_class, compile_programs, modes)


if __name__ == "__main__":
    main()
