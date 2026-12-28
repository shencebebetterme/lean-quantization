"""Prepare a local ImageNetV2 challenge batch, run LiteRT or compare a device score dump."""

import argparse
from dataclasses import dataclass
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import sys

from audit import EVIDENCE, directory, load, score_rows, write
from corpus import CLASSES, SPLITS, archive, check, samples
from metrics import Changes, Paired, order
from protocol import ALL, CPU, HERE, STEM, WIDTH
from witnesses import COUNTS, lane_rows


PIXELS = 224 * 224 * 3
DEFAULT_CACHE = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
CACHE = DEFAULT_CACHE / "lean-quantization" / "coral"
TARGETS = {"reference": (ALL, "source"), "builtin": (CPU, "builtin"),
           **{name: (STEM, name) for name in STEM}}


@dataclass(frozen=True)
class Record:
    split: str
    index: int
    digest: str

    @property
    def label(self):
        return self.index % CLASSES + 1


def selected(split):
    """One unchanged control, then every one-byte switch. Put the first untied loss first."""
    folder = directory(STEM)
    doc = load(folder / f"{split}.json")
    scores = score_rows(folder / f"{split}.scores.xz", doc["scores_sha256"], STEM)
    lanes = lane_rows(folder / f"{split}.lanes.xz", doc["cases"]["lane_sha256"])
    control, loss, switches = None, None, []
    for i, (row, raw) in enumerate(zip(scores, lanes, strict=True)):
        n, _, _ = COUNTS.unpack_from(raw)
        if n == 0 and control is None:
            check(row["default"] == row["single"], "control drift")
            control = i
        if n != 1:
            continue
        label = i % CLASSES + 1
        before, after = order(row["default"], label), order(row["single"], label)
        if before.leaders[0] == after.leaders[0]:
            continue
        switches.append(i)
        if loss is None and label == before.leaders[0] and not before.ties[0] and not after.ties[0]:
            loss = i
    check(control is not None and loss is not None, "no suitable control or loss")
    check(len(switches) == doc["cases"]["top1_flips_by_changed_stem_bytes"]["1"],
          "inconsistent number of selected switches")
    return [control, loss, *(i for i in switches if i != loss)]


def records(split, limit):
    check(split in (*SPLITS, "all") and (limit is None or type(limit) is int and limit > 0),
          "invalid split or limit")
    panel = load(EVIDENCE / "panel.json")
    result = []
    for name in SPLITS if split == "all" else [split]:
        ids = selected(name)
        check(ids == [r[0] for r in panel[name]], "unexpected challenge cases")
        result.extend(Record(name, i, digest) for i, digest in panel[name][:limit])
    return result


def version_check(*packages):
    versions = load(HERE.parent / "results.json")["packages"]
    for name in packages:
        check(version(name) == versions[name], f"expected {name}=={versions[name]}")


def prepare(output, split, limit, cache, offline):
    from io import BytesIO
    from PIL import Image, ImageOps
    version_check("pillow")
    panel = records(split, limit)
    photos = {name: samples(archive(cache, name, offline), name)
              for name in dict.fromkeys(item.split for item in panel)}
    output.mkdir(mode=0o700, parents=True)
    with (output / "rgb.u8").open("xb") as stream:
        for item in panel:
            example = photos[item.split][item.index]
            check(example.label == item.label, "unexpected label")
            with Image.open(BytesIO(example.read())) as picture:
                rgb = ImageOps.fit(picture.convert("RGB"), (224, 224),
                                   method=Image.Resampling.BICUBIC).tobytes()
            check(len(rgb) == PIXELS and sha256(rgb).hexdigest() == item.digest, "RGB crop mismatch")
            stream.write(rgb)
    write(output / "batch.json", {
        "split": split, "limit": limit, "input_shape": [1, 224, 224, 3],
        "rows": [[item.split, item.index, item.label] for item in panel],
    })
    print(f"Wrote {len(panel)} RGB inputs to {output}. Keep the photographs local.")


def read_batch(batch):
    manifest = load(batch / "batch.json")
    panel = records(manifest["split"], manifest["limit"])
    check(manifest["input_shape"] == [1, 224, 224, 3] and
          manifest["rows"] == [[item.split, item.index, item.label] for item in panel],
          "wrong batch shape or input order")
    return panel


def inputs(batch, panel):
    with (batch / "rgb.u8").open("rb") as src:
        for item in panel:
            raw = src.read(PIXELS)
            check(len(raw) == PIXELS and sha256(raw).hexdigest() == item.digest,
                  f"{item.split} row {item.index}: wrong crop or input order")
            yield raw
        check(not src.read(1), "extra input bytes")


def references(panel, target):
    modes, mode = TARGETS[target]
    folder = directory(modes)
    result = {}
    for split in dict.fromkeys(item.split for item in panel):
        wanted = {item.index for item in panel if item.split == split}
        doc = load(folder / f"{split}.json")
        rows = score_rows(folder / f"{split}.scores.xz", doc["scores_sha256"], modes)
        for i, scores in enumerate(rows):
            if i in wanted:
                result[split, i] = scores[mode]
    return [result[item.split, item.index] for item in panel]


def execute(batch, scores, runtime, cache, offline):
    """Optional control using the unmodified LiteRT flatbuffer and its original uint8 I/O."""
    sys.path.insert(0, str(HERE.parent))
    import numpy as np
    from ai_edge_litert.interpreter import Interpreter, OpResolverType
    from network import MODEL, SCORES, asset, invoke

    version_check("ai-edge-litert", "numpy")
    resolvers = {"default": OpResolverType.AUTO, "reference": OpResolverType.BUILTIN_REF,
                 "builtin": OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES}
    lite = Interpreter(model_content=asset(cache, MODEL, offline), num_threads=1,
                       experimental_op_resolver_type=resolvers[runtime])
    lite.allocate_tensors()
    panel = read_batch(batch)
    with scores.open("xb") as stream:
        for raw in inputs(batch, panel):
            feed = np.frombuffer(raw, dtype=np.uint8).reshape(1, 224, 224, 3)
            output = invoke(lite, 0, feed)
            check(output.shape == (1, WIDTH) and output.dtype == np.uint8 and
                  lite.get_output_details()[0]["index"] == SCORES, "unexpected network output")
            stream.write(output.tobytes())


def compare(panel, expected, stream):
    top1, top5, errors = Paired(1), Paired(5), Changes()
    first, first_switch = None, None
    reference, measured = sha256(), sha256()
    for item, base in zip(panel, expected, strict=True):
        observed = stream.read(WIDTH)
        check(len(observed) == WIDTH, f"short score row {item.split}/{item.index}")
        reference.update(base)
        measured.update(observed)
        old, new = order(base, item.label), order(observed, item.label)
        top1.add(item.label, old, new, 0)
        top5.add(item.label, old, new, 1)
        errors.add(base, observed)
        if base != observed:
            code = next(i for i, (a, b) in enumerate(zip(base, observed, strict=True)) if a != b)
            diagnostic = {
                "split": item.split, "row": item.index, "label": item.label,
                "winner": [old.leaders[0], new.leaders[0]],
                "first_mismatch": {"index": code, "bytes": [base[code], observed[code]]},
            }
            if first is None:
                first = diagnostic
            if first_switch is None and old.leaders[0] != new.leaders[0]:
                first_switch = diagnostic
    check(not stream.read(1), "trailing score bytes")
    return {
        "selected_rows": len(panel), "distinct_inputs": len({item.digest for item in panel}),
        "codes": len(panel) * WIDTH, "errors": vars(errors),
        "reference_sha256": reference.hexdigest(), "measured_sha256": measured.hexdigest(),
        "first_difference": first, "first_winner_change": first_switch,
        "top1": top1.report(), "top5": top5.report(),
    }


def inspect(batch, scores, target):
    panel = read_batch(batch)
    for _ in inputs(batch, panel):
        pass
    with scores.open("rb") as stream:
        return {"target": target, **compare(panel, references(panel, target), stream)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    pack = actions.add_parser("pack", help="prepare the published challenge cases for a local run")
    pack.add_argument("--split", choices=[*SPLITS, "all"], default="all")
    pack.add_argument("--limit", type=int, help="take the first N cases in each split")
    pack.add_argument("--export", type=Path, required=True, help="new directory for local images")
    run = actions.add_parser("run", help="run the intact LiteRT CPU control")
    run.add_argument("--runtime", choices=["reference", "builtin", "default"], default="default")
    audit = actions.add_parser("check", help="require exact scores against a named target")
    audit.add_argument("--target", choices=list(TARGETS), default="default")
    audit.add_argument("--report-only", action="store_true", help="allow measured numerical differences")
    for cmd in (pack, run):
        cmd.add_argument("--cache", type=Path, default=CACHE)
        cmd.add_argument("--offline", action="store_true")
    for cmd in (audit, run):
        cmd.add_argument("--batch", type=Path, required=True)
        cmd.add_argument("--scores", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "pack":
        prepare(args.export, args.split, args.limit, args.cache, args.offline)
    elif args.action == "run":
        execute(args.batch, args.scores, args.runtime, args.cache, args.offline)
    else:
        report = inspect(args.batch, args.scores, args.target)
        print(json.dumps(report, indent=2, sort_keys=True))
        if report["errors"]["changed"] and not args.report_only:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
