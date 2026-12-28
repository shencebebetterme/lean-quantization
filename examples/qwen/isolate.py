"""Isolate individual observed saturations via a standard-ONNX diagnostic graph."""
from copy import deepcopy
from hashlib import sha256
import json

import numpy as np
import onnx
from onnx import helper, numpy_helper as nh, TensorProto as T

from decode import MODEL, feed, validate, session
from assets import write_json
from lower import projections


def intervention_graph(original, exact):
    w, groups = projections(original)
    probe = deepcopy(exact)
    g = probe.graph
    changes = {}
    sites = []
    for (a, az, k), indexes in groups.items():
        for index in indexes:
            src = original.graph.node[index]
            b = w[src.input[1]]
            pairs, cols = np.nonzero(abs(b[::2].astype("i2") + b[1::2]) > 128)
            if not len(pairs):
                continue
            affected = np.arange(len(sites), len(sites)+len(pairs), dtype="i8")
            evens = 2*pairs
            for p, n in zip(evens.tolist(), cols.tolist()):
                sites.append(dict(index=index, node=src.name, activation=a, zero=az, k=p, n=n,
                                  weights=b[p:p+2, n].tolist()))
            existing = deepcopy(g.node[index])
            key = f"__trace_{index}_"
            edges = [existing]
            name = existing.output[0]
            existing.output[0] = key+"wide"

            def const(tag, data):
                g.initializer.append(nh.from_array(np.asarray(data), key+tag))
                return key+tag

            def emit(op, inputs, **attrs):
                value = key+str(len(edges))
                edges.append(helper.make_node(op, inputs, [value], **attrs))
                return value

            def multiply(tag, rows):
                x = emit("Gather", [a, const(tag, rows.astype("i8"))], axis=-1)
                return emit("Mul", [emit("Cast", [x], to=T.INT32),
                                    const(tag+"w", b[rows, cols].astype("i4"))])

            summed = emit("Add", [multiply("even", evens), multiply("odd", evens+1)])
            clipped = emit("Clip", [summed, const("lo", np.int32(-32768)), const("hi", np.int32(32767))])
            mask = emit("Gather", ["__enabled", const("subset", affected)], axis=-1)
            delta = emit("Where", [mask, emit("Sub", [clipped, summed]), const("zero", np.int32(0))])
            # Collapse multiple sites hitting the same output, using an integer incidence matrix.
            mapping = np.zeros((len(cols), b.shape[1]), dtype="i4")
            mapping[np.arange(len(cols)), cols] = 1
            update = emit("MatMul", [delta, const("incidence", mapping)])
            edges.append(helper.make_node("Add", [existing.output[0], update], [name]))
            changes[index] = edges
    nodes = [op for i, op in enumerate(g.node) for op in changes.get(i, [op])]
    del g.node[:]
    g.node.extend(nodes)
    g.input.append(helper.make_tensor_value_info("__enabled", T.BOOL, [1, "sequence_length", len(sites)]))
    onnx.checker.check_model(probe)
    return probe, sites


def step(s, inputs, control):
    logits, *present = s.run(None, dict(inputs, __enabled=control[None, ...]))
    best = int(logits[0, -1].argmax())
    return logits, best, present


def trace_prefix(s, ids, width, enabled, reference, steps=6):
    """Cache state at each known prefix. Check *all* logit bytes of both controls."""
    history = []
    past = None
    for pos in range(steps):
        inputs = feed(ids, past)
        history.append(inputs)
        control = np.full((len(ids), width), enabled, dtype=bool)
        logits, best, past = step(s, inputs, control)
        validate(best == reference["tokens"][pos] and
                 sha256(logits.tobytes()).hexdigest() == reference["trace"][pos]["logits_sha256"],
                 f"control mismatch at step {pos}")
        ids = [best]
    return history


def collect(original, exact, sites, history, threads):
    """A reachable event is one whose raw sum actually exceeds a signed 16-bit bound."""
    extra = sorted({v[k] for v in sites for k in ("activation", "zero")})
    probe = deepcopy(exact)
    for name in extra:
        probe.graph.output.append(helper.make_tensor_value_info(name, T.UINT8, None))
    runner = session(probe.SerializeToString(), threads)
    weights, _ = projections(original)
    result = []
    for pos, inputs in enumerate(history):
        values = dict(zip(extra, runner.run(extra, inputs), strict=True))
        for i, site in enumerate(sites):
            a = values[site["activation"]][0]
            az = int(values[site["zero"]])
            k, n = site["k"], site["n"]
            b = weights[original.graph.node[site["index"]].input[1]]
            raw = a[:, k:k+2].astype("i4") @ b[k:k+2, n].astype("i4")
            delta = np.clip(raw, -32768, 32767)-raw

            for t in np.flatnonzero(delta).tolist():
                before = int((a[t].astype("i4") - az) @ b[:, n].astype("i4"))
                result.append(dict(site=i, step=pos, token=t, index=site["index"], k=k, n=n,
                                   activation=a[t, k:k+2].tolist(), weights=site["weights"], zero=az,
                                   before=before, after=before+int(delta[t]), raw=int(raw[t]),
                                   delta=int(delta[t])))
    return result


def trial(s, history, selectors, width, target):
    """Follow the original token prefix until the first changed argmax."""
    past = None
    for pos, inputs in enumerate(history):
        if past is None and pos not in selectors:
            continue
        ids = inputs["input_ids"][0].tolist()
        mask = np.zeros((len(ids), width), bool)
        for t, site in selectors.get(pos, []):
            mask[t, site] = True
        logits, best, past = step(s, inputs if past is None else feed(ids, past), mask)
        if best != target[pos] or pos == len(history)-1:
            return dict(step=pos, token=best, expected=target[pos], divergence=best != target[pos],
                        gap=float(logits[0, -1, best])-float(logits[0, -1, target[pos]]),
                        last_logits_sha256=sha256(logits[0, -1].tobytes()).hexdigest())
    raise ValueError("no event in tested prefix")


def single(s, history, events, width, target, workers):
    from concurrent.futures import ThreadPoolExecutor

    def evaluate(e):
        action = {e["step"]: [(e["token"], e["site"])]}
        return dict(**e, result=trial(s, history, action, width, target))

    with ThreadPoolExecutor(workers) as pool:
        return list(pool.map(evaluate, events))

def ablate(out):
    """Two directions per test. Site #167 is the sole vulnerable pair at node 630."""
    for group in ("only", "fix"):
        base, replacement = ("raw", "PairSparse") if group == "fix" else ("sparse", "PairRaw")
        for scope in ("167", "490"):
            model = onnx.load(out/f"{base}.onnx")
            g = model.graph
            if scope == "167":
                node = g.node[630]
                validate("/layers.3/mlp/down_proj/" in node.name, "wrong down projection")
                b = nh.to_array(next(t for t in g.initializer if t.name == node.input[1]))
                hot = np.argwhere(abs(b[::2].astype("i2")+b[1::2]) > 128)
                validate(hot.tolist() == [[1123, 62]], "not a single risky pair")
                node.op_type = replacement
            else:
                node = g.node[2963]
                validate("/layers.21/self_attn/o_proj/" in node.name, "wrong channel probe")
                original = node.output[0]
                node.output[0] = "__original"
                second = helper.make_node(replacement, list(node.input), ["__other"], domain=node.domain)
                g.initializer.append(nh.from_array(np.arange(896) == 490, "__channel"))
                g.node.insert(2964, second)
                g.node.insert(2965, helper.make_node("Where", ["__channel", "__other", "__original"],
                                                     [original]))
            onnx.checker.check_model(model)
            onnx.save(model, out/f"{group}{scope}.onnx")
            del model

def capture_zero(original, exact, inputs, out, threads):
    """Bind the two prefill rows and the common 4864-byte column to the numerical witness."""
    node = original.graph.node[630]
    a, b, az, bz = node.input
    probe = deepcopy(exact)
    for name in (a, az):
        probe.graph.output.append(helper.make_tensor_value_info(name, T.UINT8, None))
    probe.graph.output.append(helper.make_tensor_value_info(node.output[0], T.INT32, None))
    session_ = session(probe.SerializeToString(), threads)
    act, zero, expected = session_.run([a, az, node.output[0]], inputs)
    w = {t.name: nh.to_array(t) for t in original.graph.initializer if t.name in (b, bz)}
    validate((int(zero), int(w[bz])) == (253, 0), "unexpected zero points")
    captures = {"column62": w[b][:, 62], "row16": act[0, 16], "row25": act[0, 25]}
    validate(expected[0, [16, 25], 62].tolist() == [2, 6], "wrong i32 witness")
    summary = {}
    for key, data in captures.items():
        validate(data.nbytes == 4864, "wrong witness width")
        data.tofile(out/f"{key}.bin")
        summary[key] = sha256(data.tobytes()).hexdigest()
    write_json(out/"witness.json", summary)
    return summary


def diagnose(cache, out, threads, workers):
    from decode import Tokenizer, questions

    tokenizer = Tokenizer.from_file(str(cache/"qwen05/tokenizer.json"))
    ids = next(questions(cache, tokenizer))[2]
    raw = json.loads((out/"raw.generations.json").read_text())["rows"][0]
    target = json.loads((out/"recode.generations.json").read_text())["rows"][0]
    model = onnx.load(cache/MODEL)
    exact = onnx.load(out/"recode.onnx")
    probe, sites = intervention_graph(model, exact)

    validate(len(sites) == 715 and sites[167]["index"] == 630, "wrong event profile")
    onnx.save(probe, out/"diagnostic.onnx")
    write_json(out/"sites.json", sites)
    del probe
    s = session(out/"diagnostic.onnx", threads)
    history = trace_prefix(s, ids, len(sites), False, target)
    trace_prefix(s, ids, len(sites), True, raw)
    print("Both controls match all six steps.", flush=True)
    events = collect(model, exact, sites, history, threads)
    write_json(out/"independent-events.json", events)
    print("Single-event trials", len(events), flush=True)
    print(capture_zero(model, exact, history[0], out, threads), flush=True)
    del exact, model
    records = single(s, history, events, len(sites), target["tokens"], workers)
    print("Trials changing a token", sum(item["result"]["divergence"] for item in records), flush=True)
    write_json(out/"isolation.json", records)
