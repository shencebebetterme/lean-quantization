"""Three ONNX encodings of the last step of a symmetric weight quantizer."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np
import onnx
from onnx import helper as h
import onnxruntime as ort

ROUTES = ("QuantizeLinear", "Divide", "Reciprocal")
PROVIDERS = ("off", "all", "skip", "ov")
ONE = np.float32(1)
VERSION = 21


def require(test, reason):
    if not test:
        raise ValueError(reason)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def graph(route, scale=None, rank=1):
    """Use scalar float32 s. Inputs must be finite and x/s in [-128,127]."""
    require(route in ROUTES, "unknown route")
    inputs = [h.make_tensor_value_info("x", onnx.TensorProto.FLOAT, [None]*rank)]
    init = []
    nodes = []
    if scale is None:
        inputs.append(h.make_tensor_value_info("s", onnx.TensorProto.FLOAT, []))
    else:
        init.append(onnx.numpy_helper.from_array(np.array(scale, "<f4"), "s"))
    if route == "QuantizeLinear":
        init.append(onnx.numpy_helper.from_array(np.array(0, "i1"), "z"))
        nodes.append(h.make_node(route, ["x", "s", "z"], ["y"]))
    else:
        if route == "Reciprocal":
            init.append(onnx.numpy_helper.from_array(np.array(ONE), "one"))
            nodes.append(h.make_node("Div", ["one", "s"], ["inv"]))
            nodes.append(h.make_node("Mul", ["x", "inv"], ["q"]))
        else:
            nodes.append(h.make_node("Div", ["x", "s"], ["q"]))
        nodes.append(h.make_node("Round", ["q"], ["round"]))
        nodes.append(h.make_node("Cast", ["round"], ["y"], to=onnx.TensorProto.INT8))
    out = [h.make_tensor_value_info("y", onnx.TensorProto.INT8, [None]*rank)]
    m = h.make_model(h.make_graph(nodes, route, inputs, out, init),
                     opset_imports=[h.make_opsetid("", VERSION)], ir_version=9)
    onnx.checker.check_model(m, full_check=True)
    return m


def oracle(x, s):
    require(x.dtype == np.float32 and np.isscalar(s) and s > 0, "expected positive scalar scale and fp32 input")
    a, b = x / np.float32(s), x * (ONE / np.float32(s))
    qa, qb = np.rint(a), np.rint(b)
    require(all(t.min() >= -128 and t.max() <= 127 for t in (qa, qb)), "Cast would need clipping")
    return a, b, qa.astype("i1"), qb.astype("i1")


class Engine:
    def __init__(self, name):
        require(name in PROVIDERS, name)
        self.name = name
        if name == "ov":
            import openvino as ov
            self.core = ov.Core()
            self.version = ov.__version__
        else:
            self.version = ort.__version__
        self.plans = Counter()
        self.hash = hashlib.sha256()
        self.last = None

    def compile(self, model):
        blob = model.SerializeToString()
        self.hash.update(blob)
        if self.name == "ov":
            import openvino as ov
            ir = self.core.read_model(blob, ov.Tensor(type=ov.Type.u8, shape=[0]))
            target = self.core.compile_model(ir, "CPU", {"INFERENCE_NUM_THREADS": 1, "INFERENCE_PRECISION_HINT": "f32"})
            ops = [n.get_type_name() for n in ir.get_ordered_ops()]
            stages = []
            for op in target.get_runtime_model().get_ordered_ops():
                info = op.get_rt_info()
                stages.append(info["layerType"].value + "/" + info["primitiveType"].value)
            self.last = " ".join(ops) + " -> " + " ".join(stages)

            def run(inputs):
                return target(inputs)[0].copy()
        else:
            opt = ort.SessionOptions()
            opt.intra_op_num_threads = opt.inter_op_num_threads = 1
            opt.log_severity_level = 3
            opt.graph_optimization_level = (ort.GraphOptimizationLevel.ORT_DISABLE_ALL if self.name == "off"
                                            else ort.GraphOptimizationLevel.ORT_ENABLE_ALL)
            skip = {"DivMulFusion"} if self.name == "skip" else set()
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp)/"saved.onnx"
                opt.optimized_model_filepath = str(path)
                sess = ort.InferenceSession(blob, opt, providers=["CPUExecutionProvider"], disabled_optimizers=skip)
                self.last = " ".join(n.op_type for n in onnx.load(path).graph.node)

            def run(inputs):
                return sess.run(None, inputs)[0]
        self.plans[self.last] += 1
        self.hash.update(self.last.encode())
        return run

    def finish(self):
        return dict(compiler=self.version, plans=self.plans, graph_plan_sha256=self.hash.hexdigest())


def write(out, obj):
    with out.open("x", encoding="utf-8") as f:
        print(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False), file=f)
