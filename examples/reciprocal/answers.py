#!/usr/bin/env python3
"""Re-extract every ARC decision from the full vocabulary dumps in Lean."""
import argparse
from pathlib import Path
import sys

from graphs import require, write

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "arc"))
import report
evaluate = report.evaluate


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--input", type=Path, required=True, help="folder containing KEY.arc directories")
    p.add_argument("--baseline", type=Path, required=True, help="capture from unmodified model_int8.onnx")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    evaluate.download(args.cache, offline=True)
    pin, base = report.pinned("qwen", "stock")
    tokpath = args.cache / "qwen05/tokenizer.json"
    require(report.digest(tokpath) == pin, "tokenizer")
    tok = report.Tokenizer.from_file(str(tokpath))
    codes = evaluate.labels(tok)
    qs = list(evaluate.examples(args.cache, tok, codes, None))
    args.output.mkdir(exist_ok=True, parents=True)
    runs, ids, scores = {}, {}, {}
    for key in ["baseline", "reciprocal", "constant", "dynamic"]:
        meta = report.load(HERE / "evidence" / f"{key}.model.json")
        if key == "baseline":
            files, path = base, args.baseline
            require(meta["model_sha256"] == base["model_int8.onnx"]["sha256"], "source")
        else:
            files = {f"{key}.onnx": dict(bytes=base["model_int8.onnx"]["bytes"], sha256=meta["model_sha256"])}
            path = args.input / f"{key}.arc"

        runs[key], ids[key], scores[key] = report.checked_capture(
            "qwen", key, path, qs, codes, False, pin, files)
        for field in ["threads", "vocab", "tokens", "system", "prompts_sha256"]:
            require(runs[key][field] == runs["baseline"][field], "different regime " + field)
        print("checked", key, runs[key]["stats"], flush=True)
        if key != "baseline":
            data = report.compare("baseline", key, qs, ids, scores)
            with (args.output / f"{key}.bin").open("xb") as f:
                f.write(b"".join(data))
    write(args.output / "answers.json", runs)


if __name__ == "__main__":
    main()
