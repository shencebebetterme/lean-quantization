"""Export or recheck a folded Qwen3 artifact without running inference or loading any plugin."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import onnx
import onnxruntime as ort

from check import require
from fold import fold, restore_standard_ops, verify
from fold_proof import columns, snapshot
from q3route import PINS, SOURCE
from assets import ROOT, digest, fetch, write_json

DEPLOY = ROOT / "examples/deploy"


def resolve(path):
    """Resolve the original runtime extensions on the graph after checking its structure."""
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    runtime = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
    require(len(runtime.get_outputs()) == 57, "expected logits and all cache buffers")


def prepare(cache, out, offline, *, deployed=None, engine="ort"):
    pins = json.loads((DEPLOY / "assets.json").read_text())
    fetch(cache, {"qwen3"}, pins=pins, offline=offline)
    source = cache / SOURCE
    require(digest(source) == PINS["graphs"]["stock"], "wrong Qwen3 checkpoint")
    subprocess.run(["lake", "--wfail", "build", "qorder"], cwd=ROOT, check=True)
    # Use the deployment gate in a separate process to check the source and all four tables.
    candidate = out / "perm"
    plan = DEPLOY / "plans/qwen3.json"
    run = subprocess.run([sys.executable, DEPLOY / "check.py", "repair", source, "--require-all",
                          "--ort-extensions", "--candidate", candidate, "--method", "order",
                          "--plan", plan], check=True, stdout=subprocess.PIPE, text=True)
    audit = json.loads(run.stdout)
    (candidate / "report.json").rename(out / "layout.json")
    explicit = out / "explicit.onnx"
    (candidate / "model.onnx").rename(explicit)
    candidate.rmdir()
    require(audit["checked"] == 196 and audit["activation_groups"] == 112
            and audit["candidate"]["model.onnx"]["sha256"] == digest(explicit) == PINS["graphs"]["perm"],
            "unexpected signed layout")
    target = out / "folded.onnx"

    def ort_profile(model):
        # The profile needs ORT's default-domain SimplifiedLayerNormalization at opset 14.
        onnx.save(model, target)
        resolve(target)

    base = onnx.load(explicit)
    if deployed is None:
        require(engine == "ort", "export produces an ORT graph")
        folded = fold(base, check_model=ort_profile)
    else:
        path = out / "received.onnx"
        folded = snapshot(deployed, path)
        if engine == "dnnl":
            require(sum(n.op_type == "PairDnnl" for n in folded.graph.node) == 196, "wrong projection count")
            restore_standard_ops(folded, imports=len(base.opset_import))
        elif engine != "ort":
            raise ValueError("unknown graph type")

    graph = verify(base, folded)
    if deployed is not None:
        ort_profile(folded)
    del base, folded
    require(graph["layout_gathers"] == [112, 84] and graph["blocks"] == 28, "wrong set of gathers")
    graph.update(checkpoint_sha256=digest(source), explicit_sha256=digest(explicit),
                 folded_sha256=digest(target), plan_sha256=digest(plan))
    proof = columns(out, layers=28, hidden=1024, width=3072)
    tables = audit["proof"]["tables"]
    down, = (t for t in tables if t["k"] == 3072)
    require(down["table"] == graph["order_sha256"] == proof["columns"]["table_sha256"]
            and len(down["sites"]) == 28, "producer columns and down-projection rows differ")
    require(len(tables) == 4 and all(t["accepted"] and t["remaining"] == 0 for t in tables)
            and sum(t["n"]*t["k"] for t in tables) == 440401920, "bad row coverage")
    proof["rows"] = [dict(t, sites=len(t["sites"])) for t in tables]
    result = dict(onnx=onnx.__version__, onnxruntime=ort.__version__, graph=graph, proof=proof)
    if deployed is not None:
        result.update(accepted=True, engine=engine, candidate_sha256=digest(path))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--offline", action="store_true")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--output", type=Path, help="export a folded ORT graph to a new directory")
    group.add_argument("--candidate", type=Path, help="audit a self-contained deployment artifact")
    parser.add_argument("--engine", choices=("ort", "dnnl"), default="ort")
    parser.add_argument("--report", type=Path, help="write a candidate verification record to a new file")
    args = parser.parse_args()
    if args.output:
        if args.engine != "ort" or args.report:
            parser.error("--engine dnnl and --report require --candidate")
        path = args.output
        require(not path.exists() and not path.is_symlink(), "expected a new output directory")
        path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=path.parent) as work:
            tmp = Path(work)
            check = prepare(args.cache, tmp, args.offline)
            write_json(tmp / "fold.json", check)
            require(not path.exists() and not path.is_symlink(), "output appeared during verification")
            tmp.rename(path)
        print("Exported", check["graph"]["folded_sha256"])
        return
    with TemporaryDirectory(prefix="lf-q3-proof-") as work:
        check = prepare(args.cache, Path(work), args.offline, deployed=args.candidate, engine=args.engine)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        with args.report.open("x", encoding="utf-8") as dest:
            json.dump(check, dest, indent=2, sort_keys=True)
            dest.write("\n")
    print("Verified", args.engine, check["candidate_sha256"])


if __name__ == "__main__":
    main()
