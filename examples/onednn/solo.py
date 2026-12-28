"""OneDNN controls for the Qwen2.5 ARC centered-zero interventions in examples/mlas."""

import argparse
from collections import Counter
from hashlib import sha256
import json
import lzma
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import onnx
from onnx import TensorProto as T, helper, numpy_helper as nh
import onnxruntime as ort

from arc_capture import dispatch, projection, words
from certificate import kernel_check
from check import require
from deploy import MODEL, SHAPES, bounds, dispatch as native_dispatch, fetch, orders, rewrite
from fold import DOMAIN
from q3arc import HERE, ROOT, VOCAB, digest, questions, report, vocabulary, write_json
from q3dots import dot_theorems
from solo_capture import COLUMN, K, N, START, direct_weight, target
from solo_replay import CONTROLS, MODES, SAMPLES
import solo_replay as compact

GUEST = "256f768aa8aa871f81e5fd69d3255ce40b6b6174da906330a8cdc4f7eabc958a"


def route(model, path):
    nodes = [n for n in model.graph.node if n.op_type == "MatMulInteger"]
    require(len(nodes) == 168 and all(not n.domain for n in nodes), "expected original integer projections")
    model.opset_import.append(helper.make_opsetid(DOMAIN, 1))
    for n in nodes:
        n.domain, n.op_type = DOMAIN, "PairDnnl"
    onnx.save(model, path)


def tapped(model, out):
    """Recreate the MLAS graph byte for byte before changing only the matmul registration."""
    i, node, _ = target(model)
    a, _, z, _ = node.input
    y, = node.output
    node.output[0] = "solo.raw"
    graph = model.graph
    graph.node.insert(i+1, helper.make_node("Add", ["solo.raw", "solo.correction"], [y], name="solo.add"))

    def tensor(name, dtype=T.INT32, width=N):
        return helper.make_tensor_value_info(name, dtype, [1, "sequence_length", width])

    graph.input.append(tensor("solo.correction"))
    graph.output.extend([tensor("solo.raw"), tensor(y), tensor(a, T.UINT8, K),
                         helper.make_tensor_value_info(z, T.UINT8, [])])
    require(sha256(model.SerializeToString()).hexdigest() == GUEST, "unexpected guest control")
    route(model, out / "solo.onnx")


def adjacent(model, out):
    i, node, w = target(model)
    require(sum(w.name in n.input for n in model.graph.node) == 1, "shared down projection weight")
    a = node.input[0]
    order = np.arange(K, dtype="<i8")
    order[START+1:START+3] = order[START+1:START+3][::-1]
    b = nh.to_array(w).copy()
    w.CopyFrom(nh.from_array(b[order], w.name))
    node.input[0] = "local.input"
    model.graph.initializer.append(nh.from_array(order, "local.order"))
    model.graph.node.insert(i, helper.make_node("Gather", [a, "local.order"], ["local.input"],
                                                 axis=-1, name="local.gather"))
    route(model, out / "adjacent.onnx")


def swap_proof(out):
    """Send the actual Gather and both serialized weight matrices to qorder."""
    original = direct_weight(out / "solo.onnx")
    model = onnx.load(out / "adjacent.onnx")
    i, node, w = target(model)
    gather = model.graph.node[i-1]
    require(gather.op_type == "Gather" and node.input[0] == gather.output[0]
            and {attr.name: helper.get_attribute_value(attr) for attr in gather.attribute} == {"axis": -1},
            "missing local Gather")
    idx, = [v for v in model.graph.initializer if v.name == gather.input[1]]
    order = nh.to_array(idx)
    require(order.dtype == np.int64 and order.shape == (K,) and np.flatnonzero(order != np.arange(K)).tolist()
            == [START+1, START+2], "different swap")
    a, b, p = [out / key for key in ("original.s8", "adjacent.s8", "adjacent.order")]
    original.tofile(a)
    nh.to_array(w).tofile(b)
    p.write_text(f"{K} {N}\n" + " ".join(map(str, order)) + "\n", encoding="ascii")
    proof = json.loads(subprocess.check_output([ROOT / ".lake/build/bin/qorder", a, b, p]))
    require(proof == dict(accepted=True, k=K, n=N, initial=1, remaining=0, moved=2, lower_bound=2),
            "local exchange was not a minimal exact repair")
    return dict(**proof, source_sha256=digest(a), candidate_sha256=digest(b), table_sha256=digest(p))


def prepare(cache, out):
    src = cache / MODEL
    route(onnx.load(src), out / "direct.onnx")
    tapped(onnx.load(src), out)
    adjacent(onnx.load(src), out)
    model = onnx.load(src)
    fixed = rewrite(model, engine="dnnl", orders=orders(model), share_orders=True)
    onnx.save(fixed, out / "perm.onnx")
    del fixed
    onnx.save(rewrite(model, "recode"), out / "recode.onnx")
    del model
    for key in (*CONTROLS, "solo", "recode"):
        onnx.checker.check_model(str(out / f"{key}.onnx"))


def launch(out, plugin):
    for mode in MODES:
        env = {k: v for k, v in os.environ.items() if not k.startswith(("DNNL_", "ONEDNN_"))}
        env["ONEDNN_VERBOSE"] = "1"
        if mode == "avx2":
            env["ONEDNN_MAX_CPU_ISA"] = "AVX2"
        with (out / f"{mode}.log").open("w") as log:
            print("Probing", mode, flush=True)
            subprocess.run([sys.executable, HERE / "solo_capture.py", mode, out, plugin],
                           env=env, stdout=log, check=True)


def selected(cache):
    fetch(cache, {"qwen05"}, offline=True)
    qs, _, info = questions(cache, cache / "qwen05/tokenizer.json", 16)
    require(len(qs) == 32 and [len(qs[i][-1]) for i in SAMPLES] == [91, 62, 39, 45, 26]
            and all(qs[i][2] == 4 for i in SAMPLES), "ARC protocol changed")
    return {i: qs[i] for i in SAMPLES}, info


def check_mode(out, mode, qs, codes):
    raw = report.load(out / f"{mode}.json")
    cases = raw["cases"]
    rows = compact.schedule(mode, cases)
    require([[int(i), k] for i, k in rows] == raw["rows"], "unexpected trial order")
    prompts = [qs[int(i)] for i, _ in rows]
    lengths = [len(qs[int(i)][-1]) for i, k in rows if k in CONTROLS]
    for i in SAMPLES:
        lengths.extend([len(qs[i][-1])]*(2+2*len(cases[str(i)]["zeros"])))
    require(raw["lengths"] == lengths, "wrong number of repeated trials")
    log = out / f"{mode}.log"
    if mode == "avx2":
        with log.open() as stream:
            executed = dispatch(stream, lengths, SHAPES)
    else:
        executed = native_dispatch(log.read_text(), mode, calls_by_rows=Counter(lengths))
    path = out / mode
    path.mkdir(exist_ok=True)
    data = words(out / f"{mode}.f32", len(rows), VOCAB)
    require(sha256(data).hexdigest() == raw["final_logits_sha256"] and np.all(np.isfinite(data.view("<f4"))),
            "bad vocabulary capture")
    data.tofile(path / "full.f32")
    choices = data[:, codes].copy()
    choices[:, 4] = 0xff7fffff
    choices.tofile(path / "choices.f32")
    choices.view("<f4").argmax(axis=1).astype("<i4").tofile(path / "predicted.i32")
    args = dict(final_logits_sha256=raw["final_logits_sha256"], answer_ids=codes, vocab=VOCAB)
    _, extract = report.full_check(path, args, prompts)
    greedy, tokens = vocabulary(path, data)
    packed = b"".join(compact.RECORD.pack(score[:4].tobytes(), int(t), sha256(x).digest())
                      for score, t, x in zip(choices, tokens, data, strict=True))
    result = dict(cases=cases, dispatch=executed, records_sha256=sha256(packed).hexdigest(), vocabulary=greedy,
                  extraction=extract, final_logits_sha256=raw["final_logits_sha256"])
    return result, packed, dict(zip(rows, data, strict=True))


def bind_integers(out, cases, measured, b):
    """Match the guest bytes and test each replacement against its actual opposite-ISA counterpart."""
    witnesses, comparisons = {}, {}
    for key, q in cases.items():
        z, length = q["zero"], q["rows"]
        zeros = sorted(r for group in q["groups"] for r in group)
        x, y = {}, {}
        for mode in MODES:
            run = measured[mode]["cases"][key]
            with np.load(out / f"{mode}-{key}.npz") as dump:
                a, raw = dump["activation"], dump["projection"]
            require(a.shape == (1, length, K) and raw.shape == (1, length, N)
                    and a.dtype == np.uint8 and raw.dtype == np.int32 and run["z"] == z
                    and run["zeros"] == zeros == np.flatnonzero((a[0] == z).all(axis=1)).tolist()
                    and run["activation_sha256"] == sha256(a).hexdigest()
                    and run["projection_sha256"] == sha256(raw).hexdigest()
                    and run["weight_sha256"] == sha256(b[:, COLUMN].tobytes()).hexdigest(),
                    "invalid projection dump")
            x[mode], y[mode] = a[0], raw[0]
        ref = np.einsum("ik,jk->ij", x["native"].astype("<i4")-z, np.ascontiguousarray(b.T, "<i4"),
                        dtype="<i4", optimize=False)
        stats, _ = projection(x["avx2"], z, b, y["avx2"])
        require(stats == measured["avx2"]["cases"][key]["projection"] and np.array_equal(y["native"], ref),
                "inconsistent dense dot products")
        avx, vnni = y["avx2"], y["native"]
        serialized = bytearray(x["avx2"].tobytes()+avx.tobytes())
        for r in zeros:
            require(np.array_equal(x["avx2"][r], x["native"][r]) and not np.any(vnni[r])
                    and avx[r, COLUMN] == 134*z-32768 and np.count_nonzero(avx[r]) == 1,
                    "centered-zero rows do not differ at exactly the target")
            for mode, other in (("avx2", "native"), ("native", "avx2")):
                changed = y[mode].copy()
                changed[r, COLUMN] += measured[mode]["cases"][key]["correction"]
                require(np.array_equal(changed[r], y[other][r]), "correction differs from opposite JIT result")
                if mode == "avx2":
                    serialized.extend(changed.tobytes())
        payload = lzma.decompress((compact.MLAS / f"{key}-integers.xz").read_bytes())
        require(serialized == payload, "oneDNN differs from archived MLAS activation or integer outputs")
        comparisons[key] = dict(guest_bytes=len(payload), guest_sha256=sha256(payload).hexdigest(),
                                activation_differences=int(np.count_nonzero(x["avx2"] != x["native"])),
                                projection_differences=int(np.count_nonzero(avx != vnni)), rows=len(zeros))
        if z not in witnesses:
            e = dict(k=K, start=START, z=z, a=[z, z], b=b[START:START+2, COLUMN].tolist(),
                     exact=int(vnni[zeros[0], COLUMN]), observed=int(avx[zeros[0], COLUMN]),
                     raw=-134*z, clipped=-32768)
            witnesses[z] = e, x["avx2"][zeros[0]].tobytes(), b[:, COLUMN].tobytes()
    require(sorted(witnesses) == [252, 253], "missing a zero point")
    return comparisons, witnesses


def certificate(cases, results, witnesses):
    """Check both full dots and all baseline/intervention pairs with one exported proof."""
    records = []
    for mode in MODES:
        for i in SAMPLES:
            key = str(i)
            run = results[key][mode]
            records.extend(compact.record(cases[key]["gold"], run["-1"], run[str(r)])
                           for r in sorted(int(k) for k in run if k.isdigit()))
    choices, summary = report.prove.emit(records, block=16)
    parts, roots = dot_theorems(witnesses)
    parts.extend(["end OneDNN.Arc", (HERE / "ChoiceScope.lean").read_text(), choices])
    lines = "\n".join(parts).splitlines()
    program = "\n".join(sorted({s for s in lines if s.startswith("import ")})
                        + [s for s in lines if not s.startswith("import ")]) + "\n"
    roots.extend(["OneDNN.Intervention.exceptional", "OneDNN.Intervention.position_sensitive", "ArcTrial.result"])
    proof = kernel_check(program, roots, None, "two Qwen2.5 zero rows and all answer changes")
    return dict(choices=summary, proof=proof)


def verify(out, plugin, qs, protocol):
    ref = compact.archive()
    cases = ref["cases"]
    prompts = report.load(out / "prompts.json")
    for i, (split, row, _, gold, ids) in qs.items():
        case = cases[str(i)]
        require((split, row, gold) == (case["split"], case["row"], case["gold"])
                and prompts[str(i)] == ids and case["prompt_sha256"] == sha256(np.asarray([len(ids), *ids], "<i4")).hexdigest(),
                "changed ARC inputs")
    graphs = {k: digest(out / f"{k}.onnx") for k in (*CONTROLS, "recode", "solo")}
    graphs.update(guest=GUEST, plugin_sha256=digest(plugin))
    require(graphs["perm"] == report.load(plugin.parent / "graph.json")["model_sha256"]["explicit"],
            "the full-permutation control differs from the deployment graph")
    info = dict(protocol=protocol, onnx=onnx.__version__, onnxruntime=ort.__version__, graph=graphs,
                mlas_sha256=compact.SOURCE, swap=swap_proof(out), perm=bounds(onnx.load(out / "perm.onnx")))
    runs, table, outputs = {}, bytearray(), {}
    for mode in MODES:
        runs[mode], chunk, outputs[mode] = check_mode(out, mode, qs, protocol["answer_ids"])
        table.extend(chunk)
    for i in cases:
        for mode in MODES:
            require(np.array_equal(outputs[mode][i, "-1"], outputs[mode][i, "direct"]),
                    "taps changed the logits")
        exact = outputs["native"][i, "recode"]
        controls = [outputs["native"][i, k] for k in CONTROLS] + [outputs["avx2"][i, "perm"]]
        require(all(np.array_equal(y, exact) for y in controls), "the full-vocabulary controls disagree")
    compare, witnesses = bind_integers(out, cases, runs, direct_weight(out / "solo.onnx"))
    info.update(runs=runs, integers=compare)
    info["results"] = compact.analyze(info, table)
    info.update(certificate(cases, compact.unpack(table, runs), witnesses))
    (out / "solo.bin").write_bytes(table)
    write_json(out / "solo.json", info)
    print(json.dumps(compact.replay(out), indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("cache", "graphs", "output"):
        p.add_argument("--"+name, type=Path, required=True)
    args = p.parse_args()
    plugin = args.graphs / "kernel.so"
    require(plugin.is_file(), "prepare the Qwen2.5 deployment plugin first")
    qs, protocol = selected(args.cache)
    out = args.output
    out.mkdir(parents=True)
    write_json(out / "prompts.json", {str(i): row[-1] for i, row in qs.items()})
    subprocess.run(["lake", "--wfail", "build", "qorder", "qgreedy", "Quantization.Choice",
                    "Quantization.Pair.Column"], cwd=ROOT, check=True)
    prepare(args.cache, out)
    launch(out, plugin)
    verify(out, plugin, qs, protocol)


if __name__ == "__main__":
    main()
