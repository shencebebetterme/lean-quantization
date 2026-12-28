"""Selective Whisper projection recovery. Run after the original ASR graph preparation."""
from plan import HERE, catalogue, dump, manifest, read, require
from common import ROOT, WORK, acquire
import argparse
import os
from pathlib import Path
import subprocess
import sys


def launch(module, cache, graphs, work):
    subprocess.run(["lake", "--wfail", "build", "qgreedy"], check=True, cwd=ROOT)
    work.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, ONEDNN_VERBOSE="1", ONEDNN_MAX_CPU_ISA="AVX2")
    with (work / "onednn.log").open("wb") as stream:
        subprocess.run([sys.executable, HERE / module, cache, graphs, work],
                       check=True, env=env, stdout=stream)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["search", "lock", "holdout", "export"])
    p.add_argument("--nanoda", action="store_true", help="also replay lock/export proofs independently")
    p.add_argument("--cache", type=Path, default=WORK / "assets")
    p.add_argument("--graphs", type=Path, default=WORK / "run")
    p.add_argument("--out", type=Path, default=WORK / "repair")
    a = p.parse_args()
    cache, graphs, out = a.cache.resolve(), a.graphs.resolve(), a.out.resolve()
    if a.nanoda and a.stage not in {"lock", "export"}:
        p.error("--nanoda is available for lock and export")
    if a.stage == "export":
        from deploy import deploy
        from locked import frozen
        require(catalogue(graphs) == read(HERE / "plan.json")["catalogue"], "projection drift")
        expected = frozen()
        result = deploy(graphs, expected["ids"], out / "stock", a.nanoda)
        if not a.nanoda:
            for part in expected["parts"].values():
                if "proof" in part:
                    part["proof"].pop("independent", None)
        require(result == expected, "stock export differs from the locked patch")
        dump(out / "export.json", result)
        return
    acquire(cache, True, build_kit=False)
    require(manifest(cache, graphs) == read(HERE / "plan.json"), "wrong plan")
    if a.stage == "holdout":
        from heldout import report
        launch("heldout.py", cache, graphs, out / "holdout")
        report(graphs, out / "holdout")
    if a.stage == "search":
        from search import inventory
        launch("search.py", cache, graphs, out / "search")
        result = inventory(out / "search")
        print("selection", result)
        dump(out / "search/report.json", result)
    if a.stage == "lock":
        from cert import publish, prove
        from deploy import deploy
        decision = out / "decision"
        decision.mkdir()
        traces = publish(out / "search", decision)
        bundle = deploy(graphs, traces["summary"]["ids"], out / "stock", a.nanoda)
        dump(decision / "graphs.json", bundle)
        dump(decision / "verified.json", prove(decision, out / "minimum", a.nanoda))


if __name__ == "__main__":
    main()
