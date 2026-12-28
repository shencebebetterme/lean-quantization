"""Reject damaged local graphs and a missing AVX2 primitive. Requires prepared base models."""
from plan import require
from common import WORK
from deploy import check_control, prove_bytes
from graphs import Model, check_log
from locked import frozen
from policy import CATALOGUE
from collections import Counter
import argparse
from pathlib import Path
import tempfile

import onnx


def reject(action, expected):
    try:
        action()
    except ValueError as exc:
        require(expected in str(exc), f"unexpected rejection: {exc}")
    else:
        raise ValueError(f"bad control accepted: {expected}")


def test(graphs, stock, work):
    ids = frozen()["ids"]
    sites = [s for i in ids for s in CATALOGUE[i]["sites"]]
    model = Model(graphs)
    source = (graphs / "encoder.signed.onnx").read_bytes()
    mixed = (stock / "encoder.onnx").read_bytes()
    require(mixed == model.render("encoder", ids, "ort"), "wrong stock export")

    def damaged(i):
        m = onnx.load_model_from_string(mixed)
        name = m.graph.node[CATALOGUE[i]["sites"][0]["index"]].input[1]
        w = next(v for v in m.graph.initializer if v.name == name)
        w.raw_data = bytes([w.raw_data[0] ^ 1]) + w.raw_data[1:]
        return m.SerializeToString(deterministic=True)

    reject(lambda: prove_bytes(source, damaged(2), sites, work / "byte", False), "wrong byte recoding")
    reject(lambda: prove_bytes(source, damaged(4), sites, work / "other", False), "outside selected")
    control = model.render("encoder", ids, "dnnl")
    check_control(mixed, control, sites, "dnnl")
    reject(lambda: check_control(mixed, control, sites, "raw"), "signed backend")
    reject(lambda: model.render("encoder", [3, 2], "ort"), "bad selection")
    log = work / "onednn.log"
    log.write_text("onednn_verbose,v1,info,cpu,isa:Intel AVX2\nonednn_verbose,v1,info,oneDNN v3.15.0 test\n")
    reject(lambda: check_log(log, Counter({"1500x384:384x384": 1})), "call inventory")
    print("wrong selected byte, unrelated edit, wrong backend, reversed IDs and missing call rejected")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--graphs", type=Path, default=WORK / "run")
    p.add_argument("--stock", type=Path, default=WORK / "repair/stock")
    a = p.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        test(a.graphs.resolve(), a.stock.resolve(), Path(tmp))
