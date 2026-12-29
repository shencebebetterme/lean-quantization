"""Run per-axis QDQ before and after Transpose in ONNX Reference and two ORT CPU modes."""

import argparse
import json
from pathlib import Path

import numpy as np
import onnx
from onnx.reference import ReferenceEvaluator
import onnxruntime as ort

from axis_record import (FORMAT, RUNNERS, RUNS, SIDES, fields, graph, load, output_shape,
                         require, validate, validate_plan, vector)


def examples():
    # The two equal-size axes let the omitted destination axis pass shape checks.
    source = dict(axis=1, steps=[2, 4, 8], zeros=[5, -3, -8])
    plan = dict(shape=[1, 3, 3, 2], perm=[0, 2, 3, 1], source=source, target=dict(source, axis=-1))
    first = dict(plan=plan, calibration=[8 * i for i in range(1, 19)],
                 probe=[1, 3, 5, -5, -3, 7, 2, -6, 10, -10, 14, -14, 4, -4, 12, -12, 16384, -32768])
    other = dict(axis=-1, steps=[1, 8, 16], zeros=[-128, 0, 127])
    second = dict(plan=dict(shape=[1, 2, 4, 3], perm=[0, 3, 1, 2],
                            source=other, target=dict(other, axis=None)),
                  calibration=[16 * i for i in range(-12, 12)],
                  probe=[-32768, 32767, -4096, 0, 4, 8, 1, 12, -24, 255, 20, -40,
                         -1, -4, -8, 127, -12, 24, 128, -20, 40, 256, -28, -56])
    fault = dict(first, plan=dict(plan, target=dict(source, axis=None)))
    return {"nchw": first, "nhwc": second, "omitted": fault}


def engines(text):
    model = onnx.parser.parse_model(text)
    onnx.checker.check_model(model, full_check=True)
    yield RUNNERS[0], ReferenceEvaluator(model)
    for name in RUNNERS[1:]:
        cfg = ort.SessionOptions()
        cfg.intra_op_num_threads = cfg.inter_op_num_threads = 1
        cfg.graph_optimization_level = getattr(ort.GraphOptimizationLevel, name)
        session = ort.InferenceSession(model.SerializeToString(), cfg, providers=["CPUExecutionProvider"])
        require(session.get_providers() == ["CPUExecutionProvider"], "unexpected execution provider")
        yield name, session


def measure(engine, inputs, plan):
    x = np.array(inputs, dtype=np.float32).reshape(plan["shape"]) / np.float32(16)
    q, y = engine.run(["Q", "Y"], {"X": x})
    require(q.dtype == np.int8 and y.dtype == np.float32, "unexpected output dtype")
    require(q.shape == y.shape == tuple(output_shape(plan)), "unexpected output shape")
    units = y.astype(np.float64) * 16
    require(np.isfinite(units).all() and (units == np.trunc(units)).all() and
            (np.abs(units) <= 65280).all(), "off-grid dequantized output")
    return dict(q=q.ravel().tolist(), dq=units.astype(np.int64).ravel().tolist())


def capture(case):
    fields(case, ("plan", *RUNS))
    plan = case["plan"]
    size = validate_plan(plan)
    for run in RUNS:
        vector(case[run], size, -32768, 32767)
    versions = dict(numpy=np.__version__, onnx=onnx.__version__, onnxruntime=ort.__version__)
    graphs = {side: graph(plan, side) for side in SIDES}
    data = dict(format=FORMAT, versions=versions, plan=plan, graphs=graphs)
    for run in RUNS:
        data[run] = dict(input=case[run], source={}, target={})
    for side in SIDES:
        for name, engine in engines(graphs[side]):
            for run in RUNS:
                data[run][side][name] = measure(engine, case[run], plan)
    validate(data)
    return data


def encode(data):
    return (json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, help="new or empty directory")
    parser.add_argument("--case", type=Path, help="one JSON plan and two input vectors instead of the demo")
    args = parser.parse_args()
    try:
        if args.out.exists():
            require(args.out.is_dir() and not any(args.out.iterdir()), "expected empty output directory")
        cases = {"custom": load(args.case)[1]} if args.case is not None else examples()
        records = {name: encode(capture(case)) for name, case in cases.items()}
        args.out.mkdir(exist_ok=True, parents=True)
        for name, raw in records.items():
            with (args.out / f"{name}.json").open("xb") as f:
                f.write(raw)
    except (OSError, ValueError, RecursionError) as error:
        parser.error(str(error))
    print(json.dumps(dict(records=list(records), executions=12 * len(records))))


if __name__ == "__main__":
    main()
