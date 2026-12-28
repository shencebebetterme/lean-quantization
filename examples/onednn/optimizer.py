"""Isolate an optimizer-sensitive attention score in stock Qwen2.5 CPU inference."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
import onnx
from onnx import TensorProto as T, helper as h, numpy_helper as nh
import onnxruntime as ort

from certificate import ROOT
from check import require
from portable import MODEL, TEST, compare_optimized, feed, fetch, prompts, session, write_json
from threshold import prove


ATTN = "/model/layers.0/self_attn/"
SCORE = ATTN + "MatMul_output_0"
SCALE = "MatMulScaleFusion"
NORM = "SimplifiedLayerNormFusion"
PASSES = {"FusedMatMul": SCALE, "SimplifiedLayerNormalization": NORM}
SHAPE = (1, 14, 36, 36)
CELL = (0, 5, 151)
LOC = (0, 2, 5, 1)
VOCAB = 151936


def same(a, b):
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


def bits(x):
    return f"0x{np.float32(x).view(np.uint32).item():08x}"


def changes(a, b):
    require(a.dtype == b.dtype and a.shape == b.shape, "tensor shape or type changed")
    return int(np.count_nonzero(a.view(f"u{a.itemsize}") != b.view(f"u{b.itemsize}")))


class Decisions:
    """Keep every last-position row for qgreedy, and compare full session outputs."""

    def __init__(self):
        self.final = []
        self.tokens = []

    def capture(self, values):
        logits, *past = values
        require(len(past) == 48 and logits.shape == (1, 36, VOCAB), "incomplete Qwen output")
        require(all(v.shape == (1, 2, 36, 64) for v in past), "bad cache layout")
        require(all(v.dtype == np.float32 and np.isfinite(v).all() for v in values), "bad outputs")
        scores = logits[0, -1].copy()
        token = int(scores.argmax())
        self.final.append(scores)
        self.tokens.append(token)
        kv = sha256()
        for x in past:
            kv.update(x)
        top = np.argsort(-scores, kind="stable")[:5]
        return dict(token=token, top5=top.tolist(), logits=scores[top].tolist(),
                    logits_sha256=sha256(logits).hexdigest(), kv_sha256=kv.hexdigest())

    def check(self, tmp):
        rows, winners = tmp / "rows.f32", tmp / "winners.i32"
        a, b = np.array(self.final, dtype="<f4"), np.array(self.tokens, dtype="<i4")
        a.tofile(rows)
        b.tofile(winners)
        run = subprocess.run([ROOT / ".lake/build/bin/qgreedy", "--rows", rows, winners],
                             check=True, capture_output=True, text=True)
        verdict = json.loads(run.stdout)
        require(verdict["accepted"] and verdict["vocab"] == VOCAB and verdict["rows"] == len(b)
                and verdict["blocks"] == (len(b)+127)//128, "greedy decision check failed")
        return dict(verdict, logits_sha256=sha256(a).hexdigest(), tokens_sha256=sha256(b).hexdigest())


def compile_model(src, disabled, batch, snapshot):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads, opts.inter_op_num_threads = 4, 1
    opts.log_severity_level = 3
    opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    if snapshot:
        opts.optimized_model_filepath = str(snapshot)
    runtime = ort.InferenceSession(str(src), opts, providers=["CPUExecutionProvider"],
                                   disabled_optimizers=set(disabled))
    return runtime.run(None, batch)


def alternatives(node, producers, constants, other, graph):
    """Trace the pass-disabled subgraph back to the fused operator's inputs."""
    result, seen = [], set()

    def visit(name):
        if name in node.input or name in seen:
            return
        seen.add(name)
        if name in other:
            if name in constants:
                require(constants[name] == other[name], "different initializer under the same name")
            else:
                graph.initializer.append(other[name])
                constants[name] = other[name]
            return
        op = producers[name]
        for source in op.input:
            visit(source)
        result.append(op)

    visit(node.output[0])
    expected = (["Mul", "Transpose", "Mul", "MatMul"] if node.op_type == "FusedMatMul"
                else ["Pow", "ReduceMean", "Add", "Sqrt", "Div", "Mul"])
    require([op.op_type for op in result] == expected, "pass-disabled operator chain changed")
    return result


def instrument(main, alternate):
    """Each Where independently selects a real compiler result or a local intervention."""
    graph = main.graph
    constants = {t.name: t for t in graph.initializer}
    other = {t.name: t for t in alternate.graph.initializer}
    producers = {key: n for n in alternate.graph.node for key in n.output}
    nodes, sites = [], []
    for n in graph.node:
        if n.op_type not in PASSES:
            nodes.append(n)
            continue
        out, = n.output
        alternative = alternatives(n, producers, constants, other, graph)
        name = f"use_fused_{len(sites)}"
        graph.input.append(h.make_tensor_value_info(name, T.BOOL, SHAPE if out == SCORE else []))
        n.output[0] = out + "_fused"
        alternative[-1].output[0] = out + "_explicit"
        nodes.extend([n, *alternative, h.make_node("Where", [name, n.output[0],
                                                             alternative[-1].output[0]], [out])])
        sites.append((out, PASSES[n.op_type]))
        if out == SCORE:
            coeff = {a.name: h.get_attribute_value(a) for a in n.attribute}
            beta = [bits(nh.to_array(constants[op.input[1]])) for op in alternative[:3]
                    if op.op_type == "Mul"]
            require(coeff["transB"] == 1 and bits(coeff["alpha"]) == "0x3dffffff"
                    and beta == ["0x3eb504f3"] * 2, "unexpected score scaling")
            query, key = n.input
    require(Counter(p for _, p in sites) == {SCALE: 24, NORM: 48} and sites[0][0] == SCORE,
            "expected the 72 Qwen normalization and attention sites")
    del graph.node[:]
    graph.node.extend(nodes)

    # Expose an independently materialized ONNX integer path alongside the original fused o_proj.
    op, = (n for n in graph.node if n.name == ATTN + "o_proj/MatMul_quant")
    require(op.op_type == "DynamicQuantizeMatMul" and not op.input[4], "changed o_proj")
    context, weight, scale, zero = op.input[:4]
    result, = op.output
    op.output[0] = "fused_projection"
    for name, kind, shape in [("write_mask", T.BOOL, [1, 36, 896]),
                              ("byte", T.UINT8, []), ("use_integer", T.BOOL, [])]:
        graph.input.append(h.make_tensor_value_info(name, kind, shape))
    extra = [
        h.make_node("DynamicQuantizeLinear", [context], ["codes", "az_scale", "az"]),
        h.make_node("Where", ["write_mask", "byte", "codes"], ["used"]),
        h.make_node("MatMulInteger", ["used", weight, "az", zero], ["accum"]),
        h.make_node("Cast", ["accum"], ["converted"], to=T.FLOAT),
        h.make_node("Mul", ["az_scale", scale], ["joint_scale"]),
        h.make_node("Mul", ["converted", "joint_scale"], ["explicit_projection"]),
        h.make_node("Where", ["use_integer", "explicit_projection", "fused_projection"], [result]),
    ]
    pos = next(i for i, n in enumerate(graph.node) if n.name == op.name)
    for n in reversed(extra):
        graph.node.insert(pos+1, n)
    value = next(n.input[1] for n in graph.node if n.name == ATTN + "MatMul_1")
    taps = {"query": query, "key": key, "value": value, "score": SCORE,
            "prob": ATTN + "Softmax_output_0", "context": context, "projection": result,
            **{name: name for name in ("codes", "used", "az", "az_scale", "accum",
                                       "fused_projection", "explicit_projection")}}
    for x in taps.values():
        kind = {"codes": T.UINT8, "used": T.UINT8, "az": T.UINT8, "accum": T.INT32}.get(x, T.FLOAT)
        graph.output.append(h.make_tensor_value_info(x, kind, None))
    w, bs, bz = [nh.to_array(constants[x]) for x in (weight, scale, zero)]
    require(w.dtype == np.int8 and w.shape == (896, 896) and bz.item() == 0
            and bits(bs) == "0x3b912245", "wrong o_proj operands")
    return sites, taps, w, bs


class Probe:
    def __init__(self, path, data, batch, decisions):
        self.sites, self.taps, self.w, self.bs = data
        self.batch, self.decisions = batch, decisions
        self.runtime = session(path, 4)

    def run(self, *, disabled=(), site=None, key=None, explicit=False, write=None, audit=False):
        flags = {f"use_fused_{i}": np.asarray(i != site and p not in disabled)
                 for i, (_, p) in enumerate(self.sites)}
        mask = np.full(SHAPE, flags["use_fused_0"], bool)
        if key is not None:
            mask[0, 2, 5, key] = False
        flags["use_fused_0"] = mask
        write_mask = np.zeros((1, 36, 896), bool)
        write_mask[CELL] = write is not None
        outputs = self.runtime.run(None, dict(self.batch, **flags, write_mask=write_mask,
                                             byte=np.asarray(write or 0, dtype=np.uint8),
                                             use_integer=np.asarray(explicit)))
        result = self.decisions.capture(outputs[:49])
        taps = dict(zip(self.taps, outputs[49:], strict=True))
        if audit:
            a = taps["used"].astype(np.int64) - int(taps["az"])
            acc = a @ self.w.astype(np.int64)
            require(np.array_equal(acc, taps["accum"]), "o_proj differs from exact i64 dot")
            prod = acc.astype(np.float32) * (taps["az_scale"] * self.bs)
            require(same(prod, taps["explicit_projection"]), "rescaled projection changed")
            if write is None:
                require(same(prod, taps["fused_projection"]), "original fused projection changed")
        return result, taps, outputs[:49]


def identical(a, b):
    require(all(same(x, y) for x, y in zip(a, b, strict=True)), "logits or cache diverged")


def build(src, tmp, batch, decisions):
    controls = {"all": (), "no_norm": (NORM,), "no_scale": (SCALE,), "neither": (NORM, SCALE)}
    paths = {name: tmp / (name + ".onnx") for name in ("all", "neither")}
    actual = {k: compile_model(src, v, batch, paths.get(k)) for k, v in controls.items()}
    report = {k: decisions.capture(v) for k, v in actual.items()}
    report["disabled"] = decisions.capture(session(src, 4).run(None, batch))
    for opt in ("QuickGeluFusion", "MatMulIntegerToFloatFusion", "DynamicQuantizeMatMulFusion"):
        out = compile_model(src, [opt], batch, None)
        identical(actual["all"], out)
        report["no_" + opt] = decisions.capture(out)

    audit = [compare_optimized(src, p) for p in paths.values()]
    require(audit[0]["projection_inputs_sha256"] == audit[1]["projection_inputs_sha256"],
            "projection inputs differ")
    main, alternate = (onnx.load(p) for p in paths.values())
    data = instrument(main, alternate)
    path = tmp / "probe.onnx"
    onnx.save(main, path)
    del main, alternate
    probe = Probe(path, data, batch, decisions)
    for k, passes in controls.items():
        _, _, outputs = probe.run(disabled=passes)
        identical(outputs, actual[k])
    return probe, report, audit[0]["projection_inputs_sha256"]


def describe(base, taps, result):
    fields = ("score", "prob", "context", "codes", "used", "accum", "projection")
    require(all(same(base[k], taps[k]) for k in ("query", "key", "value", "az", "az_scale")),
            "upstream operands or quantization parameters changed")
    require(not np.any(taps["prob"][0, 2, 5, 6:]), "unmasked future keys")
    return dict(result, score_words=[bits(v) for v in taps["score"][0, 2, 5, :6]],
                probability_words=[bits(v) for v in taps["prob"][0, 2, 5, :6]],
                context_word=bits(taps["context"][CELL]), code=int(taps["codes"][CELL]),
                used=int(taps["used"][CELL]),
                changes={k: changes(base[k], taps[k]) for k in fields})


def intervene(probe):
    reference, base, old = probe.run(audit=True)
    target, whole, new = probe.run(site=0, audit=True)
    require((reference["token"], target["token"]) == (95456, 9454), "different CPU trajectory")
    require(bits(base["az_scale"]) == "0x3af8da8f" and int(base["az"]) == 94, "DQL changed")
    require(np.argwhere(base["codes"] != whole["codes"]).tolist() == [list(CELL)]
            and (base["codes"][CELL], whole["codes"][CELL]) == (101, 100), "expected one U8 crossing")
    delta = base["accum"][0, 5] - whole["accum"][0, 5]
    require(np.array_equal(delta, probe.w[151]) and np.count_nonzero(delta) == 764,
            "expected the weight row as the integer output difference")
    report = dict(baseline=describe(base, base, reference), whole=describe(base, whole, target))
    cases = {f"key_{i}": dict(key=i) for i in range(6)}
    cases.update(materialized=dict(explicit=True), materialized_key_1=dict(key=1, explicit=True),
                 force_100=dict(explicit=True, write=100), restore_101=dict(key=1, explicit=True, write=101),
                 restore_whole=dict(site=0, explicit=True, write=101))
    for name, kwargs in cases.items():
        result, taps, full = probe.run(**kwargs, audit=True)
        report[name] = describe(base, taps, result)
        if name.startswith("key_"):
            i = kwargs["key"]
            expected = base["score"].copy()
            expected[0, 2, 5, i] = whole["score"][0, 2, 5, i]
            require(same(taps["score"], expected), "unexpected attention replacement")
        if name == "key_1":
            isolated = taps
            require(report[name]["changes"]["score"] == 1 and
                    int(bits(taps["score"][LOC]), 16) == int(bits(base["score"][LOC]), 16)+1,
                    "expected adjacent finite scores")
        changed = name in ("key_1", "key_3", "key_4", "materialized_key_1", "force_100")
        expected = whole if changed else base
        require(same(taps["used"], expected["codes"]) and same(taps["projection"], expected["projection"]),
                "unexpected quantization or projection result")
        identical(full, new if changed else old)
    # Re-run the entire five-bit table, including the repeated single-key controls.
    # Keys 0..4 have two observed values. Both paths agree on the diagonal, key 5.
    require(same(base["score"][0, 2, 5, 5], whole["score"][0, 2, 5, 5]), "diagonal changed")
    table = []
    for mask in range(32):
        keys = [i for i in range(5) if mask & (1 << i)]
        result, taps, full = probe.run(key=keys, audit=True)
        entry = describe(base, taps, result)
        scores = base["score"].copy()
        scores[0, 2, 5, keys] = whole["score"][0, 2, 5, keys]
        require(same(taps["score"], scores) and entry["changes"]["score"] == len(keys),
                "score selection mismatch")
        expected = {101: base, 100: whole}[entry["code"]]
        require(same(taps["codes"], expected["codes"]) and
                same(taps["projection"], expected["projection"]), "unexpected projection")
        identical(full, new if expected is whole else old)
        table.append(dict(mask=mask, **entry))
    return report, (base, isolated, whole), table


def run(cache, tmp, offline, lean, artifacts):
    inputs = fetch(cache, {"qwen05"}, extra=[TEST], offline=offline)
    i, row, ids = prompts(cache, 2)[1]
    require((i, row, len(ids)) == (1, 2840, 36), "unexpected BANKING77 prompt")
    decisions = Decisions()
    probe, controls, audit = build(cache / MODEL, tmp, feed(ids), decisions)
    print("All four compiler controls reproduced, checking 72 individual sites", flush=True)
    sites = []
    for j, (name, fusion) in enumerate(probe.sites):
        result = probe.run(site=j)[0]
        sites.append(dict(output=name, fusion=fusion, **result))
    interventions, rows, table = intervene(probe)
    for k in ("token", "logits_sha256", "kv_sha256"):
        require(sites[0][k] == interventions["whole"][k] and
                controls["all"][k] == interventions["baseline"][k], "control mismatch")
    base = rows[0]
    report = dict(onnxruntime=ort.__version__, onnx=onnx.__version__, threads=4,
                  input_sha256=inputs, projection_inputs_sha256=audit,
                  prompt=dict(index=i, banking77_test_row=row, tokens=len(ids),
                              ids_sha256=sha256(np.array(ids, dtype="<i8")).hexdigest()),
                  position=dict(score=list(LOC), context=list(CELL)), controls=controls,
                  scale_word=bits(base["az_scale"]), zero_point=int(base["az"]),
                  value_words=[bits(v) for v in base["value"][0, 2, :6, 23]],
                  sites=sites, interventions=interventions, combinations=table,
                  site_histogram=dict(Counter(s["token"] for s in sites)))
    if lean:
        subprocess.run(["lake", "--wfail", "build", "qgreedy", "Quantization.Pair.Head",
                        "Quantization.Rounding"], cwd=ROOT, check=True)
        report["greedy"] = decisions.check(tmp)
        report["proof"] = prove(rows, probe.w, table, artifacts)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--lean", action="store_true")
    parser.add_argument("--artifacts", type=Path, help="save the generated Lean proof in a new directory")
    args = parser.parse_args()
    if args.artifacts:
        if not args.lean:
            parser.error("--artifacts needs --lean")
        args.artifacts.mkdir(parents=True, exist_ok=False)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="lf-attention-") as tmp:
        report = run(args.cache, Path(tmp), args.offline, args.lean, args.artifacts)
    write_json(args.report, report)
    print("First-token histogram across 72 sites", report["site_histogram"])


if __name__ == "__main__":
    main()
