"""Register oneDNN for all Qwen3 projections and verify the serialized operands."""

from hashlib import sha256
import json

import onnx

from check import require
from deploy import bounds
from fold import DOMAIN
from assets import ROOT, digest

MLAS = ROOT / "examples/mlas"
PINS = json.loads((MLAS / "qwen3.json").read_text())
SOURCE = "Qwen3-0.6B-ONNX/onnx/model_int8.onnx"
SHAPES = {(1024, 1024): 56, (1024, 3072): 56, (1024, 2048): 28,
          (2048, 1024): 28, (3072, 1024): 28}


def route_dnnl(source, target):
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
