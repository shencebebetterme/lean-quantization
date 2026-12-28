"""Capture two decoder steps, then compare each static projection on fixed inputs."""

from collections import Counter
import csv
from hashlib import sha256
from io import StringIO
from pathlib import Path
import sys

import numpy as np
import onnx
import onnxruntime as ort
from tokenizers import Tokenizer

from check import DECODE_SHA, DOWN_SHA, PREFILL_SHA, TARGETS, measure, require, summarize
from reference import Projection, oracle, peak_weight

HERE = Path(__file__).resolve().parent
SHAPES = {(896, 896): 48, (896, 128): 48, (896, 4864): 48, (4864, 896): 24}
DOWN = "/model/layers.3/mlp/down_proj/MatMul_quant"


def capture(cache, offline, report):
    sys.path.insert(0, str(HERE.parent / "qwen"))
    from decode import MODEL, feed, questions
    from assets import fetch

    manifest = fetch(cache, {"qwen05"}, offline=offline)
    report.update(model_sha256=manifest[MODEL], tokenizer_sha256=manifest["qwen05/tokenizer.json"],
                  onnxruntime=ort.__version__)
    graph = onnx.load(cache / MODEL)
    tensors = {t.name: t for t in graph.graph.initializer}
    nodes = [n for n in graph.graph.node if n.op_type == "MatMulInteger" and n.input[1] in tensors]
    require(Counter(tuple(tensors[n.input[1]].dims) for n in nodes) == SHAPES,
            "unexpected set of Qwen projections")
    names = ["logits"] + [f"present.{i}.{s}" for i in range(24) for s in ("key", "value")]
    require([v.name for v in graph.graph.output] == names, "unexpected KV output order")
    extra = {}
    for n in nodes:
        extra[n.input[0]] = extra[n.input[2]] = onnx.TensorProto.UINT8
        extra[n.output[0]] = onnx.TensorProto.INT32
    graph.graph.output.extend(onnx.helper.make_tensor_value_info(k, v, None)
                              for k, v in extra.items())
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    session = ort.InferenceSession(graph.SerializeToString(), opts, providers=["CPUExecutionProvider"])
    tokenizer = Tokenizer.from_file(str(cache / "qwen05/tokenizer.json"))
    _, _, ids = next(questions(cache, tokenizer))
    require(len(ids) == 26, "expected the 26-token capital question")
    states = None
    captures = {}
    for phase, next_token in (("prefill", 785), ("decode", 6722)):
        logits, *outputs = session.run(None, feed(ids, states))
        new, exposed = outputs[:48], outputs[48:]
        token = int(logits[0, -1].argmax())
        require(logits.shape == (1, len(ids), 151936) and np.isfinite(logits).all()
                and token == next_token, f"unexpected {phase} logits")
        length = len(ids) if states is None else 26 + len(ids)
        kv = sha256()
        for j, state in enumerate(new):
            require(state.shape == (1, 2, length, 64) and state.dtype == np.float32
                    and np.isfinite(state).all(), "bad key/value cache")
            if states is not None:
                np.testing.assert_array_equal(state[:, :, :-1, :], states[j])
            kv.update(state.tobytes())
        report["phases"][phase] = dict(
            rows=len(ids), input_ids_sha256=sha256(np.asarray(ids, dtype="<i8")).hexdigest(),
            greedy_token=token, logits_sha256=sha256(logits.tobytes()).hexdigest(),
            present_length=length, present_sha256=kv.hexdigest())
        captures[phase] = dict(zip(extra, exposed, strict=True))
        ids, states = [token], new
    indices = {node.name: i for i, node in enumerate(graph.graph.node)}
    return [(indices[node.name], node) for node in nodes], tensors, captures


def table(rows, modes):
    out = StringIO()
    writer = csv.writer(out, delimiter="\t", lineterminator="\n")
    writer.writerow(["phase", "node", "m", "k", "n", "a_zero", "unsafe", "clipped",
                     "max_abs_pair_error", *modes, "input_sha256", "exact_sha256"])
    for phase, r in rows:
        writer.writerow([phase, r["node"], *r["mkn"], r["a_zero"], r["unsafe"],
                         r["modeled_clipped_words"], r["max_abs_pair_error"],
                         *(r["direct_changes"][mode] for mode in modes),
                         r["input_sha256"], r["exact_sha256"]])
    return out.getvalue().encode()


def run_qwen(args):
    report = {"phases": {}, "backends": {}}
    nodes, tensors, captures = capture(args.qwen, args.offline, report)
    observations, witnesses = [], []
    peak = rejected = columns = 0
    for phase, values in captures.items():
        data = report["phases"][phase]
        rows = []
        for i, (graph_index, node) in enumerate(nodes):
            a, b, z, bz = node.input
            case = Projection.read(dict(
                node=node.name, a=values[a], b=onnx.numpy_helper.to_array(tensors[b]),
                a_zero=values[z], b_zero=onnx.numpy_helper.to_array(tensors[bz]),
                expected=values[node.output[0]]))
            require(len(case.a) == data["rows"], "unexpected source shape")
            if phase == "prefill":
                peak = max(peak, peak_weight(case.b))
                columns += case.b.shape[1]
                norm = np.abs(case.b.astype(np.int16)).sum(axis=0)
                rejected += int(np.count_nonzero(255 * norm > 2**24))
            ref = oracle(case)
            target = None
            probe = None
            if ref.saturated and "first_clipped" not in data:
                probe = dict(index=i, graph_index=graph_index, node=node.name)
                data["first_clipped"] = probe
                if args.trace:
                    target = PREFILL_SHA if phase == "prefill" else DECODE_SHA
                    expected = TARGETS[target]
                    require((expected.row, expected.column) ==
                            tuple(np.argwhere(ref.paired != ref.exact)[0]), "wrong first changed dot")
            if phase == "prefill" and node.name == DOWN:
                require(graph_index == 630 and case.z == 253 and ref.unsafe == 1,
                        "unexpected intervention site")
                changed = np.argwhere(ref.paired != ref.exact)
                np.testing.assert_array_equal(changed, [[r, 62] for r in range(1, 26)])
                require(ref.exact[25, 62] == 6 and ref.paired[25, 62] == 1140,
                        "unexpected effect on the last prompt row")
                probe = dict(index=i, graph_index=graph_index, node=node.name,
                             row_sha256=sha256(case.a[25].tobytes()).hexdigest(),
                             column_sha256=sha256(case.b[:, 62].tobytes()).hexdigest())
                data["down_projection"] = probe
                if args.trace:
                    target = DOWN_SHA
            row, captured = measure(args, len(observations), case, ref, report["backends"], target)
            if captured:
                probe["live_lanes"] = {mode: obs[1] for mode, obs in captured.items()}
                if args.lean:
                    other = "native" if "native" in captured else "vnni"
                    label = "down" if target == DOWN_SHA else phase
                    witnesses.append((label, case, captured["avx2"], captured[other]))
            rows.append(row)
            observations.append((phase, row))
            if (i+1) % 28 == 0:
                print(f"{phase} checked {i+1} of {len(nodes)} projections", flush=True)
        require("first_clipped" in data, "no saturation on the pinned inputs")
        data["totals"] = summarize(rows, args.isa)
    report["bounds"] = dict(columns=columns, peak_sign_mass=peak, peak_magnitude=255*peak,
                            rejected_by_l1=rejected, rejected_by_sign=0)
    tsv = table(observations, args.isa)
    report["projections_tsv_sha256"] = sha256(tsv).hexdigest()
    if args.report:
        args.report.with_suffix(".projections.tsv").write_bytes(tsv)
    if args.lean:
        from qwen_proof import prove
        report["proof"] = prove(witnesses, args.artifacts)
    return report
