"""Register oneDNN for all Qwen3 projections and verify the serialized operands."""

from hashlib import sha256
import json

import onnx

from check import require
from fold import DOMAIN
from assets import ROOT, digest

MLAS = ROOT / "examples/mlas"
PINS = json.loads((MLAS / "qwen3.json").read_text())
SOURCE = "Qwen3-0.6B-ONNX/onnx/model_int8.onnx"
SHAPES = {(1024, 1024): 56, (1024, 3072): 56, (1024, 2048): 28,
          (2048, 1024): 28, (3072, 1024): 28}


def route_dnnl(source, target):
    from deploy import bounds
    model = onnx.load(source)
    model.opset_import.append(onnx.helper.make_opsetid(DOMAIN, 1))
    nodes = [n for n in model.graph.node if n.op_type == "MatMulInteger"]
    for n in nodes:
        require(not n.HasField("domain"), "unexpected MatMulInteger domain")
        n.op_type, n.domain = "PairDnnl", DOMAIN
    result = bounds(model, expected=SHAPES)
    onnx.save(model, target)
    # Undo only the operation registrations, preserving every weight and activation edge.
    del model.opset_import[-1]
    for n in nodes:
        n.op_type = "MatMulInteger"
        n.ClearField("domain")
    require(sha256(model.SerializeToString()).hexdigest() == digest(source), "extra plugin edits")
    return dict(**result, model_sha256=digest(target))


def diagnostic(source, target):
    """Recreate only the pinned direct AVX2 control and swap its kernel registration."""
    require(digest(source) == PINS["graphs"]["stock"], "diagnostic needs the original Qwen3 checkpoint")
    model = onnx.load(source)
    model.opset_import.append(onnx.helper.make_opsetid(DOMAIN, 1))
    nodes = [n for n in model.graph.node if n.op_type == "MatMulInteger"]
    require(len(nodes) == 196, "unexpected diagnostic projection count")
    for n in nodes:
        n.op_type, n.domain = "PairRaw", DOMAIN
    direct = sha256(model.SerializeToString(deterministic=True)).hexdigest()
    require(direct == PINS["graphs"]["raw"], "diagnostic differs from the ARC direct control")
    for n in nodes:
        n.op_type = "PairDnnl"
    onnx.save(model, target)
    return dict(projections=len(nodes), direct_sha256=direct, model_sha256=digest(target))
