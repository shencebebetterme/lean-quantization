"""Intervene on the persistent encoder-attention memory only, after a common prefill."""
from common import (ROOT, START, corpus, decoder, digest, fingerprint, masks, plan,
                    validate, write_json)
from collections import Counter
import json
import subprocess

import numpy as np
import onnx

from export import checked
from measure import capture, divergence
import recognize as r

TREATMENTS = dict(keys=r.CROSS[::2], values=r.CROSS[1::2], both=r.CROSS)


def projections(model, operation):
    """Trace the data path of every [1,6,1500,64] tensor, excluding reshape dimensions."""
    nodes = {v: n for n in model.graph.node for v in n.output}
    constants = {v.name for v in model.graph.initializer}

    def node(v, op):
        n = nodes[v]
        validate(n.op_type == op, f"expected {op} for {v}")
        return n

    result = {}
    for name in r.CROSS:
        _, layer, _, kind = name.split(".")
        permute = node(name.replace("past_key_values.", "present."), "Transpose")
        validate(list(permute.attribute[0].ints) == [0, 2, 1, 3], "unexpected head order")
        data = node(permute.input[0], "Reshape").input[0]
        bias = None
        if kind == "value":
            add = node(data, "Add")
            bias, data = add.input
            validate(bias in constants, "expected fixed value bias")
        scaled = node(data, "Mul")
        op = node(node(scaled.input[0], "Cast").input[0], operation)
        scale = node(scaled.input[1], "Mul")
        activation = node(op.input[0], "DynamicQuantizeLinear")
        validate(op.name == f"/model/decoder/layers.{layer}/encoder_attn/{kind[0]}_proj/MatMul_quant"
                 and op.input[1] in constants and op.input[3] in constants and scale.input[1] in constants
                 and list(activation.input) == ["encoder_hidden_states"] and
                 list(activation.output) == [op.input[0], scale.input[0], op.input[2]],
                 "cache is not a direct projection of encoder states")
        result[name] = (op, scale.input[1], bias)
    return result


def intervene(snapshot, donor, names):
    validate(set(names) <= set(r.CROSS), "attempted to patch the autoregressive self cache")
    return {k: donor[k] if k in names else v for k, v in snapshot.items()}


def compare(base, donor):
    counts = {}
    for k in r.CROSS:
        a, b = base[k], donor[k]
        validate(a.shape == b.shape == (1, 6, 1500, 64) and a.dtype == b.dtype == np.float32 and
                 np.isfinite(a).all() and np.isfinite(b).all(), "invalid projected memory")
        counts[k] = int(np.count_nonzero(a.view("<u4") != b.view("<u4")))
    return counts


def measure(cache, out, per_speaker):
    checked(cache, out)
    subprocess.run(["lake", "--wfail", "build", "qgreedy"], check=True, cwd=ROOT)
    for key, op in [("raw", "PairRaw"), ("recode", "MatMulInteger")]:
        projections(onnx.load(out / f"decoder.{key}.onnx"), op)
    tok, normalize = decoder(cache)
    mask = masks(cache)
    ids = plan(cache, per_speaker)
    enc, prompt, step = r.sessions(cache, out, "recode")
    raw = r.session(out / "decoder.raw.onnx", out / "kernel.so")
    report = out / "cross.json"
    report.unlink(missing_ok=True)
    changed = Counter()
    observed = []
    table = out / "cross.jsonl"
    with table.open("w", encoding="utf-8") as f:
        for i, (uid, text, size, x) in enumerate(corpus(cache, ids), 1):
            hidden = r.features_to_hidden(enc, x)
            row, state = r.decode_stage(prompt, START, hidden=hidden)
            _, donor = r.decode_stage(raw, START, hidden=hidden)
            counts = compare(state, donor)
            changed.update(counts)
            before = r.cache_digest(state, r.SELF + r.CROSS)
            traces = {}
            for key, selected in [("recode", ()), *TREATMENTS.items()]:
                start = intervene(state, donor, selected)
                traces[key] = r.complete(row, start, step, mask, tok, normalize)
                validate(traces[key].tokens[0] == traces["recode"].tokens[0],
                         "prompt decision changed")
            validate(r.cache_digest(state, r.SELF + r.CROSS) == before, "mutated prefill state")
            rec = dict(uid=uid, samples=size, features=fingerprint(x), reference=normalize(text).split(),
                       observed={k: capture(v, hidden) for k, v in traces.items()}, changed=counts,
                       versus_recode={k: divergence(traces[k], traces["recode"]) for k in TREATMENTS})
            observed.append(uid)
            f.write(json.dumps(rec, sort_keys=True, allow_nan=False) + "\n")
            f.flush()
            if i == 1 or i % 10 == 0:
                print(f"cross-attention {i}/{len(ids)}", flush=True)
    validate(observed == ids, "incomplete intervention")
    result = dict(per_speaker=per_speaker, n=len(ids), runs_sha256=digest(table),
                  graphs_sha256=digest(out / "graphs.json"), compared_cells=1500*384*len(ids)*8,
                  changed_by_projection=dict(changed))
    write_json(report, result)
