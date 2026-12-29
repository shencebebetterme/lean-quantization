"""Retain runnable compiler and column examples from a four-project backend run."""
import argparse
import json
from pathlib import Path
import sys

from demo import QUANT, arrow_certificate, require


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def tables(_, folder):
    # demo.py puts the quantization scripts on sys.path.
    from make_example import make_model
    from measure_onnx import measure

    for name, a, b, expected, difference_count in [
        ("third", 0.125, 0.375, "measured_fit", 0),
        ("float", 0.1, 16, "measured_fit", 2),
        ("conflict", 0.1, 1, "no_single_rescale", 14),
        ("disagree", 2**25, 1, "runtime_disagreement", 64),
    ]:
        src = folder / f"{name}.onnx"
        src.write_bytes(make_model(a, b).SerializeToString())
        result = measure(src, folder / name)
        require(result["status"] == expected, f"unexpected {name} result")
        require(len(result["reference_vs_exact_ratio_inputs"]) == difference_count,
                f"unexpected {name} reference table")
        require(result["kernel_replay"] == (expected != "runtime_disagreement"),
                f"incorrect evidence for {name}")
        require((folder / name / "target.tosa").exists() == (expected == "measured_fit"),
                f"incorrect target publication for {name}")
        print(f"{name}: {a} / {b}, {expected}, {difference_count} vs exact ratio")


def dictionary(root, folder):
    sys.path.insert(0, str(root / "lean-apache-arrow/scripts"))
    from dictionary_demo import demonstrate, read
    from audit import check_array, check_candidate

    demonstrate(folder)
    source = read(folder / "labels.stream")
    steps = [(1, 8)]
    report = {"selection": check_array(source, steps, trace=True)}
    for path, rows in [("stale.stream", [4, 5, 6]), ("remapped.stream", []), ("decoded.parquet", [])]:
        target = read(folder / path)
        key = Path(path).stem
        result = check_candidate(source, steps, target, trace=True, diff_limit=3, save=folder/f"{key}.json")
        require(result["ok"] == (not rows) and result["lean"]["diff"]["rows"] == rows,
                f"unexpected decoded labels in {path}")
        result["certificate"] = arrow_certificate(root, folder / f"{key}.json", result["lean"]["diff"])
        report[key] = result
    save(folder / "report.json", report)


def rewrites(root, folder):
    project = root / "lean-stablehlo"
    sys.path.insert(0, str(project / "tools"))
    from fold_conv import checked_pair, propose
    from split_reduce import checked_candidate

    for name, src in [("convolution", "conv_stem"), ("reduction", "reduce_calibration")]:
        before = (project / f"examples/mlir/{src}.mlir").read_text(encoding="utf-8")
        if name == "convolution":
            status, report, after, proof = checked_pair(before, propose(before))
            require(status == 0 and report["ordered_pairs"] == 118013952 and
                    report["removed_transposes"] == 3, "unexpected convolution fold")
        else:
            report, after, proof = checked_candidate(before)
            require(report["concatenated_elements"] == 2**31 and report["partial_elements"] == 512,
                    "unexpected shard reduction")
            require(proof == (project / "examples/Calibration.lean").read_text(encoding="utf-8"),
                    "unexpected reduction certificate")
        require(report["kernel_replay"], f"{name} proof missing")
        case = folder / name
        case.mkdir()
        for filename, source in [("before.mlir", before), ("after.mlir", after), ("Checked.lean", proof)]:
            (case / filename).write_text(source, encoding="utf-8")
        save(case / "report.json", report)
        print(name, json.dumps(report))


def main():
    export = {"tables": tables, "dictionary": dictionary, "rewrites": rewrites}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=export)
    parser.add_argument("output", type=Path, help="new directory for this example")
    parser.add_argument("--workspace", type=Path, default=QUANT.parent)
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    export[args.case](args.workspace.resolve(), args.output.resolve())


if __name__ == "__main__":
    main()
