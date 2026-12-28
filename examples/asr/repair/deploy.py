"""Emit the stock hybrid graph. Check its projection payload and both runtime controls."""
from plan import digest, require
from common import PARTS, ROOT
from graphs import CUSTOM, DOMAIN, MODEL_HASH, Model
from policy import CATALOGUE, payload
from hashlib import sha256
import subprocess
import sys

import onnx
import recognize as r

sys.path.insert(1, str(ROOT / "scripts"))
from linear import check_proof
from linear_recode import certificate, differences, graph_inputs, save_pair, skeleton


def prove_bytes(source, stock, sites, dest, nanoda):
    """Use the existing signed-to-unsigned kernel certificate on just these sites."""
    old, _ = graph_inputs(source)
    new, _ = graph_inputs(stock)
    indexes = sorted(s["index"] for s in sites)
    require(len(set(indexes)) == len(sites) and
            skeleton(old.model, indexes) == skeleton(new.model, indexes),
            "graph edits outside selected B and B zero points")
    (dest / "pairs").mkdir(parents=True)
    records = []
    for s in sites:
        i = s["index"]
        x, y = old.layer(i, None), new.layer(i, None)
        require(x.op == y.op == "MatMulInteger" and x.activation == y.activation == "u8" and
                (x.weight, y.weight) == ("s8", "u8") and x.details == y.details and
                (x.k, x.n) == (y.k, y.n) == (s["k"], s["n"]) and
                old.tensor(x.details["bz"])[1] == new.tensor(y.details["bz"])[1] == (x.n,) and
                differences(x, y) is None, f"wrong byte recoding at node {i}")
        records.append(save_pair(dest, x, y))
    independent = [] if nanoda else None
    proof = check_proof(dest, certificate(records), "Recode", independent)
    stats = dict(root="LinearRecode.checked", proof_sha256=proof, sites=indexes,
                 weights=sum(r["k"]*r["n"] for r in records),
                 zeros=sum(r["zeros"] for r in records))
    if nanoda:
        stats["independent"], = independent
    return stats


def check_control(stock, control, sites, engine):
    """Undo only backend routing. Require the resulting protobuf to equal the stock model."""
    selected = {s["index"] for s in sites}
    dut, ref = (onnx.load_model_from_string(blob) for blob in (control, stock))
    extra = dut.opset_import[-1]
    require(extra.domain == DOMAIN and extra.version == 1, "unexpected custom opset")
    del dut.opset_import[-1]
    for i, node in enumerate(ref.graph.node):
        if node.op_type == "MatMulInteger" and i not in selected:
            op = dut.graph.node[i]
            require((op.domain, op.op_type) == (DOMAIN, CUSTOM[engine]), "wrong signed backend")
            op.ClearField("domain")
            if node.HasField("domain"):
                op.domain = node.domain
            op.op_type = node.op_type
    require(dut == ref, "control changed more than its signed backend")


def deploy(graphs, ids, out, nanoda):
    subprocess.run(["lake", "--wfail", "build", "Quantization.Linear"], check=True, cwd=ROOT)
    model = Model(graphs)
    out.mkdir(parents=True)
    stats = {}
    count = 0
    for part in PARTS:
        sites = [s for i in ids for s in CATALOGUE[i]["sites"] if s["part"] == part]
        source = (graphs / f"{part}.signed.onnx").read_bytes()
        stock = model.render(part, ids, "ort") if sites else source
        info = dict(signed=MODEL_HASH[f"{part}.signed.onnx"])
        if sites:
            proof = prove_bytes(source, stock, sites, out / f"weights-{part}", nanoda)
            count += proof["weights"] + proof["zeros"]
            info["proof"] = proof
        path = out / f"{part}.onnx"
        path.write_bytes(stock)
        r.session(path, cached=part == PARTS[-1])
        info["stock"] = digest(path)
        for engine in ("raw", "dnnl"):
            blob = (model.render(part, ids, engine) if sites else
                    (graphs / f"{part}.{engine}.onnx").read_bytes())
            check_control(stock, blob, sites, engine)
            info[engine] = sha256(blob).hexdigest()
        stats[part] = info
    require(count == payload(ids), "replayed payload disagrees with the minimum")
    print("verified stock and two routed graphs for", count, "changed INT8 coefficients")
    return dict(ids=ids, payload=count, parts=stats)
