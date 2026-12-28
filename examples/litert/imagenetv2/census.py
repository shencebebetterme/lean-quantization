"""Re-run the LiteRT/IREE cut to identify every differing first-layer accumulator."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import lzma
import multiprocessing
from pathlib import Path

import numpy as np

import capture
import catalog
import sparse
from audit import load, score_rows, write
from corpus import SPLITS, TOTAL, archive, check, samples
from device import CACHE, version_check
from experiment import equal
from network import INPUT, images, invoke
from protocol import STEM
from stem import Runner, compile_all
from witnesses import COUNTS, lane_rows


def start(cache, output):
    global runtime
    from iree.runtime import load_vm_flatbuffer_file
    runtime = Runner(cache, output)
    runtime.compiled["sparse"] = load_vm_flatbuffer_file(
        str(output / "sparse" / "model.vmfb"), driver="local-sync")


def measure(example):
    rt = runtime
    rgb = images(example.read())["crop"]
    scores = invoke(rt.full, 0, rgb)
    equal(invoke(rt.debug, 0, rgb), scores, "debug build changed intact delegate scores")
    feed = rt.debug.get_tensor(INPUT)
    measured = rt.debug.get_tensor(110)
    equal(feed, (rgb.astype(np.int16) - 128).astype(np.int8), "signed input")
    equal(invoke(rt.tail, 110, measured), scores, "cut changed the original output")
    for name in ("mixed", "integer"):
        equal(rt.compiled[name].main(feed).to_host(), measured, name)
    repaired = rt.compiled["sparse"].main(feed).to_host()
    equal(repaired, measured, "sparse stem")
    final = invoke(rt.tail, 110, repaired)
    equal(final, scores, "sparse end-to-end scores")
    single = rt.compiled["single"].main(feed).to_host()
    variant = invoke(rt.tail, 110, single)
    sites = bytearray()
    # Reconstruct each dot from the exact signed input and the original model
    # before consulting the predicted set of channel/accumulator pairs.
    for lane in np.flatnonzero(measured != single):
        _, y, x, c = np.unravel_index(lane, measured.shape)
        patch = feed[0, 2*y:2*y+3, 2*x:2*x+3].astype(np.int64) - rt.layer.iz
        weights = rt.layer.op.weights[c, :patch.shape[0], :patch.shape[1]].astype(np.int64)
        acc = int((patch * weights).sum() + rt.layer.op.bias[c])
        sites.extend(catalog.SITE.pack(lane, acc, measured.flat[lane], single.flat[lane]))
    return sha256(rgb).digest(), final.tobytes(), variant.tobytes(), sites, sha256(repaired).digest()


def replay_split(name, items, output, pool):
    source = load(catalog.ROOT / f"{name}.json")
    scores = score_rows(catalog.ROOT / f"{name}.scores.xz", source["scores_sha256"], STEM)
    lanes = lane_rows(catalog.ROOT / f"{name}.lanes.xz", source["cases"]["lane_sha256"])
    measurements = pool.map(measure, items, chunksize=4)
    crops, stems, final = sha256(), sha256(), sha256()
    path = output / f"{name}.sites.xz"
    with lzma.open(path, "xb", preset=5) as stream:
        for i, (row, data, old) in enumerate(zip(measurements, scores, lanes, strict=True), 1):
            crop, base, changed, cases, digest = row
            stems.update(digest)
            final.update(base)
            crops.update(crop)
            check(base == data["default"] and changed == data["single"], f"changed scores at {i-1}")
            check(len(cases) == COUNTS.unpack_from(old)[0] * catalog.SITE.size,
                  f"changed site count at {i-1}")
            stream.write(cases)
            if i % 1000 == 0:
                print(f"{name}: {i}/{TOTAL} inputs", flush=True)
    check(crops.hexdigest() == source["ordered_crop_hashes_sha256"], "different input order")
    check(final.hexdigest() == source["scores"]["modes"]["default"]["sha256"],
          "sparse cut drift in score bytes")
    return catalog.census(name, path), {
        "input_digest_of_row_digests": crops.hexdigest(),
        "stem_digest_of_row_digests": stems.hexdigest(),
        "score_bytes_sha256": final.hexdigest(),
        "stem_bytes": len(items) * 112 * 112 * 32,
        "score_bytes": len(items) * 1001,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--split", choices=[*SPLITS, "all"], default="all")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--export", type=Path, required=True, help="new local directory")
    args = parser.parse_args()
    if args.export.exists() or args.workers <= 0:
        parser.error("use a fresh output directory and positive worker count")
    version_check("numpy", "pillow", "iree-base-compiler", "iree-base-runtime", "ai-edge-litert",
                  "tosa-tools")
    capture.model_files(args.cache, args.offline)
    selected = SPLITS if args.split == "all" else [args.split]
    examples = {key: samples(archive(args.cache, key, args.offline), key) for key in selected}
    args.export.mkdir(mode=0o700, parents=True)
    programs, _ = compile_all(args.cache, args.export, examples)
    sparse.build(Runner(args.cache), args.export / "sparse")
    totals = {}
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn"),
                             initializer=start, initargs=(args.cache, args.export)) as pool:
        for name in selected:
            check(programs == load(catalog.ROOT / f"{name}.json")["tosa_sha256"], "graphs changed")
            report, totals[name] = replay_split(name, examples[name], args.export, pool)
            check(report == load(catalog.REPORT)["observed"][name], f"{name} census drift")
            check(totals[name] == load(catalog.ROOT / "sparse.json")[name],
                  f"{name} sparse activations or scores differ")
            print(name, report, flush=True)
            write(args.export / "sparse.json", totals)


if __name__ == "__main__":
    main()
