"""Compare each quantized projection before and after ORT graph optimization."""

from collections import Counter
from hashlib import sha256
import json

from onnx import helper, load, numpy_helper

from audit import check
from qproj import TARGET
from qworker import QWEN25, QWEN3

OPS = {"MatMulInteger", "com.microsoft.MatMulIntegerToFloat", "com.microsoft.DynamicQuantizeMatMul"}


def label(n):
    return f"{n.domain}.{n.op_type}" if n.domain else n.op_type


def packed(t):
    a = numpy_helper.to_array(t)
    return dict(shape=list(a.shape), dtype=a.dtype.str, sha256=sha256(a).hexdigest())


def extract(path, layout):
    g = load(path).graph
    init = {t.name: t for t in g.initializer}
    prod = {key: n for n in g.node for key in n.output if key}
    names = {n.name: n for n in g.node if n.name}
    kinds, records, scales = {}, {}, {}
    for n in g.node:
        if label(n) not in OPS:
            continue
        kinds[n.name] = label(n)
        gather = None
        if n.op_type == "DynamicQuantizeMatMul":
            source, weight, bscale, bzero, bias = n.input
            check(not bias, "unexpected bias on a dynamically quantized projection")
        else:
            if n.op_type == "MatMulInteger":
                codes, weight, azero, bzero = n.input
                # Two unfused projections share one scale product after optimization.
                output = names[n.name + "_output_scale_mul"]
                cast, combine = [prod[key] for key in output.input]
                check(output.op_type == combine.op_type == "Mul" and cast.op_type == "Cast" and
                      cast.input[0] == n.output[0], f"wrong scaling chain in {n.name}")
                ascale, bscale = combine.input
                scales[n.name] = combine.output[0]
            else:
                codes, weight, ascale, bscale, azero, bzero, *_ = n.input
            if prod[codes].op_type == "Gather":
                p = prod[codes]
                check({a.name: helper.get_attribute_value(a) for a in p.attribute} == {"axis": -1},
                      "channel Gather on wrong axis")
                codes, order = p.input
                gather = packed(init[order])
            dynamic = prod[codes]
            check(dynamic.op_type == "DynamicQuantizeLinear" and
                  list(dynamic.output) == [codes, ascale, azero], f"wrong quantization in {n.name}")
            source, = dynamic.input
        records[n.name] = dict(activation=source, gather=gather, weight=packed(init[weight]),
                               scale=packed(init[bscale]), zero=packed(init[bzero]))
    check(len(kinds) == layout.projections and TARGET in kinds, f"wrong projection set in {path}")
    if len(scales) != layout.projections:
        layer = {QWEN25: 14, QWEN3: 16}[layout]
        expected = {f"/model/layers.{layer}/mlp/{kind}_proj/MatMul_quant" for kind in ("gate", "up")}
        check(scales.keys() == expected and len(set(scales.values())) == 1,
              f"the two unfused layer {layer} projections should share a scale product")
    return records, kinds, Counter(map(label, g.node))


def compare(original, optimized, layout=QWEN25):
    before, _, old = extract(original, layout)
    after, ops, new = extract(optimized, layout)
    check(before == after, f"projection input, order or constants changed in {optimized}")
    check(old["MatMulInteger"] == layout.projections and new["MatMulInteger"] == 2, "unexpected fusion count")
    encoded = json.dumps(before, sort_keys=True, separators=(",", ":")).encode()
    return dict(source_nodes=old.total(), nodes=new.total(), operators=dict(new),
                projection_operators=dict(Counter(ops.values())), projection_kernels=ops,
                projection_inputs_sha256=sha256(encoded).hexdigest(), focus=after[TARGET])
