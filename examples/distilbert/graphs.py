"""Export two ORT quantizations, a standard U8 rewrite and controlled CPU interventions."""
from copy import deepcopy
from contextlib import chdir
import json

import numpy as np
import onnx
from onnx import helper, numpy_helper as nh
from onnxruntime.quantization import QuantType, quantize_dynamic
from onnxruntime.quantization.shape_inference import quant_pre_process

from sst2 import MODEL, digest, validate, write_json
from assets import build
from guard import scan
from lower import CUSTOM, rewrite

HEAD = "/classifier/Gemm_MatMul_quant"
PRE = "/pre_classifier/Gemm_MatMul_quant"
WIDTH = 2
TILE = 16
K = 768
CONFIG = dict(per_channel=True, op_types_to_quantize=["MatMul"],
              extra_options={"MatMulConstBOnly": True})


def head(model):
    (node,) = (n for n in model.graph.node if n.name == HEAD)
    validate(node.op_type == "MatMulInteger" and len(node.input) == 4, "wrong binary head")
    return node


def constants(graph, node):
    for arg in (1, 3):
        (p,) = (p for p in graph.initializer if p.name == node.input[arg])
        validate(sum(v == p.name for n in graph.node for v in n.input) == 1, "shared head tensor")
        yield p


def tile(model):
    """Give the two-column classifier 14 inert columns for the AVX2 experiment."""
    out = deepcopy(model)
    graph, node = out.graph, head(out)
    for p, shape in zip(constants(graph, node), [(K, WIDTH), (WIDTH,)], strict=True):
        a = nh.to_array(p)
        validate(a.shape == shape and a.dtype == np.int8, "unexpected classifier tensor")
        padded = np.zeros((*shape[:-1], TILE), dtype=np.int8)
        padded[..., :WIDTH] = a
        p.CopyFrom(nh.from_array(padded, p.name))
    index = list(graph.node).index(node)
    old = node.output[0]
    node.output[0] = old + "_tile"
    bounds = [old + s for s in ("_lo", "_hi", "_axis")]
    for name, value in zip(bounds, (0, WIDTH, 1), strict=True):
        graph.initializer.append(nh.from_array(np.array([value], dtype=np.int64), name))
    graph.node.insert(index + 1, helper.make_node("Slice", [node.output[0], *bounds], [old]))
    onnx.checker.check_model(out)
    return out


def unpad(model):
    """Remove the temporary tile on the standard ONNX recode path."""
    out = deepcopy(model)
    graph, node = out.graph, head(out)
    (crop,) = (n for n in graph.node if n.op_type == "Slice" and n.input[0] == node.output[0])
    node.output[0] = crop.output[0]
    extra = set(crop.input[1:])
    graph.node.remove(crop)
    for i in reversed(range(len(graph.initializer))):
        if graph.initializer[i].name in extra:
            del graph.initializer[i]
    for p in constants(graph, node):
        a = nh.to_array(p)
        neutral = {np.dtype("i1"): 0, np.dtype("u1"): 128}[a.dtype]
        validate(a.shape[-1] == TILE and np.all(a[..., WIDTH:] == neutral), "non-neutral padding")
        p.CopyFrom(nh.from_array(a[..., :WIDTH], p.name))
    onnx.checker.check_model(out)
    return out


def audit(source, padded, reduced):
    # The common guard expects a multiple of 16 columns. Remove the known
    # zero contribution to pair and column totals when reporting source counts.
    recovered = unpad(padded)
    # ORT stores short zero-point vectors in int32_data. The helper writes raw_data.
    for a, b in zip(constants(recovered.graph, head(recovered)),
                    constants(source.graph, head(source)), strict=True):
        validate(a.name == b.name and a.data_type == b.data_type and
                 np.array_equal(nh.to_array(a), nh.to_array(b)), "tile lost a classifier value")
        a.CopyFrom(b)
    validate(recovered == source, "temporary tile changed model")
    report = scan(padded)
    layers = report["layers"]
    validate(report["checked"] == 38 and report["groups"] == 26 and
             report["runtime_rhs_outside_scope"] == 0 and layers[-1]["name"] == HEAD,
             "expected all 38 constant projections including the binary classifier")
    for record in (report, layers[-1]):
        record["pairs"] -= K * (TILE - WIDTH) // 2
    report["columns"] -= TILE - WIDTH
    layers[-1]["n"] = WIDTH
    layers[-1]["output"] = head(source).output[0]
    del report["witness"]  # Keep weight bytes in the local proof only.
    # Recompute every real pair on the original graph as a separate check.
    init = {p.name: nh.to_array(p) for p in source.graph.initializer}
    low, high = 0, 0
    for layer in layers:
        node = source.graph.node[layer["index"]]
        w = init[node.input[1]]
        z = init[node.input[3]]
        validate(w.shape == (layer["k"], layer["n"]) and z.shape == (layer["n"],)
                 and not np.any(z), "per-channel weight profile changed")
        low, high = min(low, int(w.min())), max(high, int(w.max()))
        summed = w[0::2].astype(np.int16) + w[1::2]
        validate(int((np.abs(summed) > 128).sum()) == layer["unsafe"], "guard mismatch")
    report["weight_range"] = [low, high]
    validate((not reduced) or report["unsafe"] == 0, "unexpected reduced-range risk")
    return report


def head_ablation(padded, raw_head):
    """Switch the last two learned projections together, holding all other operators fixed."""
    model = rewrite(padded, engine="split")
    for node in model.graph.node:
        if node.op_type == CUSTOM["split"] and ((node.name in (HEAD, PRE)) == raw_head):
            node.op_type = CUSTOM["raw"]
    return model


def prepare(cache, out, prefix, compiler):
    build(cache, out, prefix, compiler)
    pre = out / "preprocessed.onnx"
    # Symbolic rank information is required by the shared pass. Leave attention,
    # norms and the rest of the floating graph unfused.
    with chdir(out):
        quant_pre_process(cache / MODEL, pre, skip_optimization=True, auto_merge=True)
    info = dict(source_sha256=digest(cache / MODEL), preprocessed_sha256=digest(pre),
                quantization=dict(weight_type="QInt8", **CONFIG), models={}, audits={})

    def save(name, model):
        path = out / f"{name}.onnx"
        path.write_bytes(model.SerializeToString(deterministic=True))
        info["models"][name] = dict(bytes=path.stat().st_size, sha256=digest(path))

    for key, reduced in (("full", False), ("reduced", True)):
        path = out / f"{key}.onnx"
        quantize_dynamic(pre, path, weight_type=QuantType.QInt8, reduce_range=reduced, **CONFIG)
        source = onnx.load(path)
        save(key, source)
        padded = tile(source)
        info["audits"][key] = audit(source, padded, reduced)
        save(key + "-raw", rewrite(padded, engine="raw"))
        if reduced:
            continue
        # The standard export has exactly the same shapes and structure as full.onnx.
        save("recode", unpad(rewrite(padded, "recode")))
        save("split", rewrite(padded, engine="split"))
        save("head-raw", head_ablation(padded, raw_head=True))
        save("encoder-raw", head_ablation(padded, raw_head=False))
        if prefix is not None:
            save("dnnl", rewrite(padded, engine="dnnl"))
    info["build"] = json.loads((out / "build.json").read_text(encoding="utf-8"))
    write_json(out / "models.json", info)
    return info


def checked(cache, out):
    info = json.loads((out / "models.json").read_text(encoding="utf-8"))
    validate(info["source_sha256"] == digest(cache / MODEL), "source mismatch")
    validate(info["build"]["plugin_sha256"] == digest(out / "kernel.so"), "plugin mismatch")
    for key, spec in info["models"].items():
        validate(key.replace("-", "").isalnum() and digest(out / f"{key}.onnx") == spec["sha256"],
                 "graph mismatch")
    return info
