"""Whisper tiny.en INT8 experiment. See README.md for the full protocol."""
from common import HERE, WORK, acquire
import argparse
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    for action in ("fetch", "prepare", "recode", "measure", "cross", "cell", "clip", "report", "compare"):
        cmd = actions.add_parser(action)
        if action != "fetch":
            cmd.add_argument("--out", default=WORK / "run", type=Path)
        if action != "compare":
            cmd.add_argument("--cache", default=WORK / "assets", type=Path)
            cmd.add_argument("--offline", action="store_true")
        if action == "cell":
            cmd.add_argument("--locate", metavar="UTTERANCE", help="locate a V cache edit-cost boundary")
        if action == "clip":
            cmd.add_argument("audio", type=Path, help="mono WAV/FLAC at 16 kHz, up to 30 seconds")
            cmd.add_argument("reference", type=Path, help="UTF-8 reference text")
            cmd.add_argument("--against", default="raw", choices=["raw", "dnnl", "signed", "split"])
            cmd.add_argument("--evidence", required=True, type=Path)
            cmd.add_argument("--show-text", action="store_true")
        if action == "prepare":
            cmd.add_argument("--onednn-prefix", type=Path)
        if action == "recode":
            cmd.add_argument("--nanoda", action="store_true")
        if action in ("measure", "cross"):
            cmd.add_argument("--per-speaker", type=int, default=8, choices=[1, 8],
                             help="use one or eight ID hashes per speaker")
    a = parser.parse_args()
    if a.action == "compare":
        from report import compare
        return compare(a.out.resolve(), HERE)
    cache = a.cache.resolve()
    acquire(cache, a.offline, speech_data=a.action in {"fetch", "measure", "cross", "cell", "report"},
            build_kit=a.action in {"fetch", "prepare"}, source_models=a.action != "clip")
    if a.action == "fetch":
        return
    out = a.out.resolve()
    if a.action == "prepare":
        from export import prepare
        prepare(cache, out, a.onednn_prefix)
    elif a.action == "recode":
        from export import recode
        recode(cache, out, a.nanoda)
    elif a.action == "clip":
        os.environ["ONEDNN_MAX_CPU_ISA"] = "AVX2"
        from clip import run
        run(cache, out, a)
    elif a.action == "cell":
        os.environ["ONEDNN_MAX_CPU_ISA"] = "AVX2"
        from cell import measure
        measure(cache, out, locate=a.locate)
    elif a.action == "cross":
        from cross import measure
        measure(cache, out, a.per_speaker)
    elif a.action == "measure":
        from measure import measure
        measure(cache, out, a.per_speaker)
    else:
        from report import report
        report(cache, out)


if __name__ == "__main__":
    main()
