#!/usr/bin/env python3
"""Run the same graphs in OpenVINO. Audit the integer width actually selected by CPU."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import onnx
import openvino as ov

import repro
import survey

CONFIG = {"INFERENCE_NUM_THREADS": 1, "INFERENCE_PRECISION_HINT": "f32"}


def compile_cpu(core, m):
    ir = core.read_model(m.SerializeToString(), ov.Tensor(type=ov.Type.u8, shape=[0]))
    compiled = core.compile_model(ir, "CPU", CONFIG)
    plan = []
    for op in compiled.get_runtime_model().get_ordered_ops():
        info = op.get_rt_info()
        plan.append([info["layerType"].value, info["primitiveType"].value])
    return compiled, plan


def invoke(compiled, feeds):
    result = compiled(feeds)
    return [result[i].copy() for i in range(len(result))]


def boundary(core):
    """Probe one actual i64 lowering, including inputs outside signed 32 bits."""
    m = repro.model(np.int64)
    x = np.array([1, 5, 2**31 - 1, -2**31, 2**34, 1, 1, 2**49, -2**48], np.int64)
    d = np.array([1, 2, 1, 1, 1, 2**34 + 1, 2**34 - 1, -1, 1], np.int64)
    compiled, plan = compile_cpu(core, m)
    y, = invoke(compiled, {"x": x, "d": d})
    expected = survey.tdiv(np.ones_like(x), d) * x
    narrowed = survey.tdiv(np.ones_like(x, dtype=np.int32), d.astype(np.int32)) * x.astype(np.int32)
    survey.require(y.dtype == np.int64, "wrong public dtype")
    return dict(x=x.tolist(), d=d.tolist(), expected=expected.tolist(), observed=y.tolist(), plan=plan,
                agrees_with_i32=bool(np.array_equal(y, narrowed)), changes=int((y != expected).sum()))


def run():
    core = ov.Core()
    trace = hashlib.sha256()
    counters = {k: Counter(graphs=0, changed=0) for k in survey.CASES}
    plans = {}
    for opset in survey.OPSETS:
        for rev in (False, True):
            for kind, model, (feeds, before, _) in survey.cases(opset, rev):
                compiled, plan = compile_cpu(core, model)
                values = invoke(compiled, feeds)
                trace.update(model.SerializeToString())
                trace.update(json.dumps([plan, [v.shape for v in values]]).encode())
                for v in values:
                    trace.update(survey.raw(v))
                if kind == "integer":
                    mismatch = values[0] != before[0]
                    counters[kind].update(pairs=int(mismatch.size), errors=int(mismatch.sum()))
                    if opset == 14 and not rev:
                        plans[str(feeds["x"].dtype)] = plan
                counters[kind].update(graphs=1, changed=int(not survey.equal(values, before)))
        print("Checked opset", opset, flush=True)
    return dict(openvino=ov.__version__, onnx=onnx.__version__, numpy=np.__version__, settings=CONFIG,
                trace_sha256=trace.hexdigest(), counts=counters, int_opset14=plans, width_probe=boundary(core))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    record = run()
    text = json.dumps(record, sort_keys=True, allow_nan=False, indent=2)
    if args.output:
        with args.output.open("x") as f:
            print(text, file=f)
    print(text)
