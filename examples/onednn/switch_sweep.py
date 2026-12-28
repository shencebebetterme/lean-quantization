"""One Boolean per int32 result chooses between two actual CPU computations."""

from hashlib import sha256
from pathlib import Path
import struct

import numpy as np
import onnx
from onnx import TensorProto as T, helper as h, numpy_helper as nh

from q3arc import ARC, PINS, SOURCE, VOCAB, digest, evaluate, questions, require, write_json
from q3dots import DIRECT, FOLDED, SAMPLES

PREFIX = "_lf_probe_"
RECORD = struct.Struct("<4H2i16s")


def nodes(model):
    return [node for node in model.graph.node if node.op_type == "PairDnnl"]


def build(source, target):
    """Keep the signed oneDNN calls and put an exact U8 recode beside each."""
    graph = onnx.load(source)
    weights = {w.name: w for w in graph.graph.initializer}
    zero = PREFIX + "zero"
    graph.graph.initializer.append(nh.from_array(np.uint8(128), zero))
    inserts, taps = [], {}
    for i, node in enumerate(graph.graph.node):
        if node.op_type != "PairDnnl":
            continue
        a, weight, z, bz = node.input
        w = nh.to_array(weights[weight])
        shifted = w.view("<u1") ^ np.uint8(128)
        require(w.dtype == np.int8 and nh.to_array(weights[bz]).item() == 0
                and np.array_equal(shifted.astype("<i2")-128, w), "bad signed-to-unsigned recode")
        key = PREFIX + str(len(inserts))
        dst, = node.output
        raw, exact, mask = key + "_pair", key + "_exact", key + "_mask"
        graph.graph.initializer.append(nh.from_array(shifted, key + "_w"))
        graph.graph.input.append(h.make_tensor_value_info(mask, T.BOOL, [1, None, w.shape[1]]))
        node.output[0] = raw
        recode = h.make_node("MatMulInteger", [a, key + "_w", z, zero], [exact], name=key + "_u8")
        select = h.make_node("Where", [mask, raw, exact], [dst], name=key + "_select")
        inserts.append((i, recode, select))
        taps.update({a: T.UINT8, z: T.UINT8, raw: T.INT32, exact: T.INT32, dst: T.INT32})
    require(len(inserts) == 196, "unexpected Qwen3 graph")
    for i, recode, select in reversed(inserts):
        graph.graph.node.insert(i+1, select)
        graph.graph.node.insert(i+1, recode)
    graph.graph.output.extend(h.make_tensor_value_info(name, dtype, None) for name, dtype in taps.items())
    onnx.save(graph, target)


def matrices(model):
    graph = onnx.load(model)
    constants = {w.name: w for w in graph.graph.initializer}
    sites = []
    for i, node in enumerate(nodes(graph)):
        src, w, zp, _ = node.input
        key = PREFIX + str(i)
        taps = [src, zp, key + "_pair", key + "_exact", node.output[0]]
        sites.append((node.name, key + "_mask", taps, nh.to_array(constants[w])))
    return sites


def inputs(runtime, tokens):
    n = len(tokens)
    feed = dict(input_ids=np.asarray([tokens], np.int64), attention_mask=np.ones((1, n), np.int64),
                position_ids=np.arange(n, dtype=np.int64)[None, :])
    for arg in runtime.get_inputs():
        if arg.name.startswith("past_key_values."):
            _, heads, _, width = arg.shape
            feed[arg.name] = np.empty((1, heads, 0, width), np.float32)
    return feed


def cell(name, i, r, j, a, z, b, raw, exact):
    """Count clipped word sums at this output, including any cancellation."""
    x = a[0, r].astype("<i8")
    w = b[:, j].astype("<i8")
    terms = (x*w).reshape(-1, 2).sum(axis=1)
    clipped = np.clip(terms, -32768, 32767)
    where = np.flatnonzero(terms != clipped)
    require(len(where) and int((x-z) @ w) == exact and int(clipped.sum()-z*w.sum()) == raw,
            "unexpected oneDNN cell")
    k = int(2*where[0])
    return dict(site=i, node=name, row=r, column=j, clips=len(where), observed=raw, exact=exact,
                m=a.shape[1], k=len(w), n=b.shape[1], z=z, start=k,
                a=x[k:k+2].tolist(), b=w[k:k+2].tolist(), raw=int(terms[k//2]), clipped=int(clipped[k//2]))


def run_row(runtime, inputs, names, codes, file):
    values = dict(zip(["logits", *names], runtime.run(["logits", *names], inputs), strict=True))
    row = values.pop("logits")[0, -1]
    require(row.shape == (VOCAB,) and row.dtype == np.float32 and np.isfinite(row).all(), "bad final logits")
    file.write(row.tobytes())
    scores = row[codes[:4]]
    return values, int(scores.argmax()), scores.tobytes(), sha256(row).hexdigest()


def sweep(runtime, sites, feed, codes, record, row, direct, out, dots):
    """Test each cell where the two alternatives disagree on this unmodified trajectory."""
    for _, mask, _, b in sites:
        feed[mask] = np.full((1, len(row), b.shape[1]), direct, dtype=bool)
    names = list(dict.fromkeys(x for _, _, outputs, _ in sites for x in outputs))
    with (out / "full.f32").open("wb") as file, (out / "trials.bin").open("wb") as trials:
        ref, base, scores, baseline = run_row(runtime, feed, names, codes, file)
        offset = 4 + 20*int(direct)
        require(baseline == dots["final_logits_sha256"] and base == record[2+int(direct)]
                and scores == record[offset:offset+16], "intervention baseline differs from real model")
        candidates = []
        for i, (name, _, taps, b) in enumerate(sites):
            a, z, pair, exact, selected = (ref[key] for key in taps)
            require(np.array_equal(selected, pair if direct else exact), "wrong initial selection")
            for r, j in np.argwhere(pair[0] != exact[0]):
                candidates.append(cell(name, i, int(r), int(j), a, z.item(), b,
                                       int(pair[0, r, j]), int(exact[0, r, j])))
        if direct:
            require(len(candidates) == dots["changed"], "missed a changed cell")
        witness = None
        answers = [base]
        for ordinal, e in enumerate(candidates):
            i, r, j = e["site"], e["row"], e["column"]
            _, mask, taps, w = sites[i]
            before = feed[mask]
            before[0, r, j] = not direct
            actual, ans, result, final = run_row(runtime, feed, taps, codes, file)
            before[0, r, j] = direct
            # The alternatives and their inputs must remain bit-identical at the switch.
            require(all(np.array_equal(actual[k], ref[k]) for k in taps[:-1]), "upstream changed")
            selected = actual[taps[-1]]
            require(np.count_nonzero(selected != ref[taps[-1]]) == 1
                    and selected[0, r, j] == (e["exact"] if direct else e["observed"]),
                    "expected exactly one changed int32 at the intervention site")
            trials.write(RECORD.pack(i, r, j, e["clips"], e["exact"], e["observed"], result))
            answers.append(ans)
            if ans != base and e["clips"] == 1 and witness is None:
                activation, weight = ref[taps[0]][0, r].tobytes(), w[:, j].tobytes()
                witness = dict(**e, index=ordinal, answer=ans, scores=result.hex(), logits_sha256=final,
                               activation_sha256=sha256(activation).hexdigest(),
                               weight_sha256=sha256(weight).hexdigest())
                (out / "a.u8").write_bytes(activation)
                (out / "b.i8").write_bytes(weight)
            if (ordinal + 1) % 50 == 0:
                print(out.name, ordinal+1, "/", len(candidates), flush=True)
    require(all(np.all(feed[key] == direct) for _, key, _, _ in sites), "mask failed to reset")
    write_json(out / "result.json", dict(baseline=baseline, direct=direct, answer=base, observed=answers,
                                        length=len(row), witness=witness, count=len(candidates)))


def worker(cache, graphs, output, dots, sample):
    require(sample in SAMPLES and digest(cache / SOURCE) == PINS["graphs"]["stock"], "bad sample or model")
    tokenizer = (cache / SOURCE).parents[1] / "tokenizer.json"
    qs, _, meta = questions(cache, tokenizer, None)
    split, index, width, gold, ids = qs[sample]
    require((split, index, width, gold) == ("ARC-Easy", sample-1172, 4, 1), "wrong answer protocol")
    record = (ARC / "evidence/q3.bin").read_bytes()[44*sample:44*(sample+1)]
    sites = matrices(output / "direct.onnx")
    runtime = evaluate.session(output / "switch.onnx", 4, graphs / "kernel.so", False)
    feed = inputs(runtime, ids)
    for direct, source in ((False, FOLDED), (True, DIRECT)):
        dest = output / f"{sample}-{int(direct)}"
        dest.mkdir()
        sweep(runtime, sites, feed, meta["answer_ids"], record, ids, direct, dest,
              dots["runs"][source][str(sample)])


if __name__ == "__main__":
    import argparse
    import json
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("cache", "graphs", "output", "dots"):
        p.add_argument("--" + arg, type=Path, required=True)
    p.add_argument("--sample", type=int, choices=SAMPLES, required=True)
    args = p.parse_args()
    worker(args.cache, args.graphs, args.output, json.loads(args.dots.read_text()), args.sample)
