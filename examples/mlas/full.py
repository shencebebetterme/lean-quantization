"""Replay all 193 batches and keep same-CPU and cross-CPU comparisons separate."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

from verify import CONTROLS, HERE, check, fixtures, options, run, sha256, validate_arrays, validate_inputs

sys.path.insert(0, str(HERE.parent / "avx2"))
from assets import fetch, write_json
from workload import bytes_hash, centers, compare, forward, inputs, runner, save_predictions

BATCHES = 193
SHAPE = (BATCHES, 16, 64, 384)
NATIVE = "c6b805d3286e5b5428ca08df1c961c5c1a00018a09dac207a9a7d8e6c24b362e"
NATIVE_RAW = "31828ca6a633acad6435d89f0e505b01dde0e5e3a4cdc5f69d17b2c19ce9f48f"
GUEST = "c0179bca907794e6ed6ae5c4d13e048668ab62069b4140f1b90b856e3d8b351e"
GUEST_RAW = "734b2319aace4a811acab087794d8ee748aad273af27db5f0f3b0ab0c43c3b25"
TRAIN = "fdfcea92de8c29eece9a6d85b6740546e715c0b6c66eef5efbb6247cda9b9fbb"
BASE_PREDS = "7a5699ec95710decdd04c5d81e143ed25d5b98313442516051254fa56d53411c"
RAW_PREDS = "7bed9fd3edc69ea86f8b74a304943d2b87ed430dbdb753499ae4d42117b5981e"
CENTROIDS = "b279f246640595c8ea531054cf1813a8511eaad1216e595b4382b5b0a5a5c8bd"


def fixed_head(args, recode):
    if args.prototypes:
        head = np.load(args.prototypes, allow_pickle=False)
    elif args.guest_only:
        return None
    else:
        x, labels, _, _ = inputs(args.cache, "train")
        e, record = forward(runner(recode), x)
        check(record["hidden_sha256"] == TRAIN, "unexpected training output")
        head = centers(e, labels)
    check(head.shape == (77, 384) and head.dtype == np.float64 and bytes_hash(head) == CENTROIDS,
          "expected the fixed native 77-centroid head")
    return head


def measure(path, x, *, save_hidden=None):
    check(path.stat().st_size == np.prod(SHAPE) * 4, f"incomplete hidden stream {path}")
    batches = iter(np.memmap(path, dtype="<f4", mode="r", shape=SHAPE))
    e, stats = forward(lambda _: next(batches), x, save_hidden=save_hidden)
    del stats["inference_seconds"]  # This only timed the readback.
    return e, stats


def compare_hidden(left, right, mask):
    a, b = [np.memmap(p, dtype="<f4", mode="r", shape=SHAPE) for p in (left, right)]
    changed, valid, maximum = [], 0, 0.0
    for i, (x, y) in enumerate(zip(a, b, strict=True)):
        diff = x.view("<u4") != y.view("<u4")
        if diff.any():
            changed.append(i)
            used = mask[i * 16:i * 16 + 16]
            valid += np.count_nonzero(diff[:len(used)][used])
            maximum = max(maximum, float(np.max(np.abs(x - y))))
    return dict(different_batches=changed, differing_unmasked_cells=int(valid),
                max_abs_all_cells=maximum)


def evaluate(files, out, cache, head, *, exact_head=False):
    x, labels, names, _ = inputs(cache)
    validate_arrays(x, 3080)
    mask = x["attention_mask"].astype(bool)
    vectors, results = {}, {}
    out.mkdir(parents=True, exist_ok=True)
    if head is not None:
        np.save(out / "prototypes.npy", head)
    if exact_head:
        from run import check_head  # Same Lean checker as the AVX2 study.
        check(head is not None, "a frozen classifier is needed for the Lean check")
        mask.astype("u1").tofile(out / "mask.u8")
        head.astype("<f8").tofile(out / "centers.f64")
    for key, path in files.items():
        save = exact_head and key in ("original", "recode")
        with ((out / f"{key}.hidden.f32").open("wb") if save else nullcontext()) as stream:
            e, stats = measure(path, x, save_hidden=stream)
        vectors[key] = e
        results[key] = stats
        arrays = dict(e=e, labels=labels, batch_sha256=stats["batch_sha256"])
        if head is not None:
            pred = (e @ head.T).argmax(1)
            arrays["pred"] = pred
            stats.update(correct=int(np.sum(pred == labels)), prediction_sha256=bytes_hash(pred.astype("i1")))
            saturated = key in ("original", "raw", "native-raw")
            check(stats["prediction_sha256"] == (RAW_PREDS if saturated else BASE_PREDS),
                  f"unexpected classifier decisions for {key}")
            save_predictions(out, key, pred, labels)
            if save:
                pred.astype("u1").tofile(out / f"{key}.pred.bin")
                stats["head"] = check_head(out, key)
        np.savez(out / f"{key}.npz", **arrays)
        print(key, stats["hidden_sha256"], "correct", stats.get("correct"), flush=True)

    equal = [("native", "native-recode"), ("original", "raw"), ("recode", "split"),
             ("recode", "sparse"), ("recode", "halves"), ("recode", "residual")]
    pairs = [("recode", "original"), ("native-recode", "recode"), ("native-raw", "raw"),
             ("native", "original"), *equal]
    comparisons = {}
    for before, after in pairs:
        if before not in files or after not in files:
            continue
        diff = compare_hidden(files[before], files[after], mask)
        if head is not None:
            metrics, _ = compare(vectors[after], vectors[before], head, labels, names)
            diff.update(metrics)
        else:
            a, b = vectors[before], vectors[after]
            cosine = np.sum(a * b, axis=1)
            diff.update(changed_vectors=int(np.any(a != b, axis=1).sum()),
                        cosine_min=float(cosine.min()), cosine_mean=float(cosine.mean()))
        if (before, after) in equal:
            check(not diff["different_batches"], f"same-CPU mismatch for {before} and {after}")
        comparisons[f"{before} -> {after}"] = diff
        print(before, "->", after, "different batches", len(diff["different_batches"]),
              "flips", diff.get("flips"), flush=True)
    write_json(out / "evaluation.json", dict(results=results, comparisons=comparisons,
                                            centroids_sha256=CENTROIDS if head is not None else None))


def verify(args, work):
    guest, models = fixtures(args, work)
    fetch(args.cache, {"workload"}, offline=True)
    data = args.output / "test.npz"
    validate_inputs(data, 3080)
    if args.exact_head:
        check(not args.guest_only or args.prototypes, "--guest-only --exact-head needs --prototypes")
        subprocess.run(["lake", "--wfail", "build", "qpool"], cwd=HERE.parents[1], check=True)
    head = fixed_head(args, models["recode"])
    cases = {k: (guest, v, None, GUEST_RAW if k == "original" else GUEST)
             for k, v in models.items()}
    if not args.guest_only:
        cases["native"] = ([], models["original"], None, NATIVE)
        cases["native-recode"] = ([], models["recode"], None, NATIVE)
    if args.custom:
        lib = args.output / "kernel.so"
        for key in CONTROLS:
            cases[key] = (guest, args.output / f"{key}.onnx", lib, GUEST_RAW if key == "raw" else GUEST)
        if not args.guest_only:
            cases["native-raw"] = ([], args.output / "raw.onnx", lib, NATIVE_RAW)
    folder = args.streams or work
    folder.mkdir(exist_ok=True, parents=True)
    files = {k: folder / f"{k}.bin" for k in cases}

    def execute(key):
        prefix, model, lib, expected = cases[key]
        path = files[key]
        if path.exists():
            check(sha256(path) == expected, f"unexpected cached hidden states at {path}")
            print("Reusing verified stream", path, flush=True)
            return
        with tempfile.TemporaryDirectory(prefix="partial-", dir=folder) as tmp:
            partial = Path(tmp) / path.name
            run(prefix, model, data, partial, library=lib)
            check(sha256(partial) == expected, f"{key} hidden state mismatch")
            partial.rename(path)

    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        list(pool.map(execute, cases))
    evaluate(files, args.output / "mlas", args.cache, head, exact_head=args.exact_head)
    print("PASS  3,080 test rows, 193 batches per model", flush=True)


if __name__ == "__main__":
    parser = options(__doc__)
    parser.add_argument("--jobs", type=int, choices=range(1, 9), default=1,
                        help="concurrent processes, 3 intra-op threads each")
    parser.add_argument("--prototypes", type=Path, help="reuse pinned 77 × 384 float64 centroids")
    parser.add_argument("--streams", type=Path,
                        help="save padded .bin files here and reuse them after verifying their SHA-256")
    parser.add_argument("--exact-head", action="store_true",
                        help="save two guest hidden tensors and check 6,160 predictions with Lean")
    with tempfile.TemporaryDirectory(prefix="mlas-full-") as tmp:
        verify(parser.parse_args(), Path(tmp))
