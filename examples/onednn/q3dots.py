"""Explain oneDNN i32 outputs on the two Qwen3 questions in examples/arc/Example.lean."""

import argparse
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import onnx
from onnx import TensorProto as T, helper, numpy_helper as nh

from arc_capture import DIRECT, dispatch, projection, words
from certificate import HERE, kernel_check
from check import require
from fold import plan
from q3arc import ARC, SHAPES, VOCAB, artifacts, evaluate, questions, write_json

EXPLICIT, FOLDED = "dnnl-explicit", "dnnl-folded"
ROUTES = (DIRECT, EXPLICIT, FOLDED)
SAMPLES = (3102, 3103)


def instrument(model):
    """Expose source bytes, runtime zero points and the pre-cast int32 results."""
    nodes = [n for n in model.graph.node if n.op_type == "PairDnnl"]
    constants = {t.name: t for t in model.graph.initializer}
    taps = {}
    matrices = []
    for node in nodes:
        src, w, zp, zero = node.input
        value, = node.output
        require(nh.to_array(constants[zero]).item() == 0, "nonzero weight offset")
        matrices.append((node.name, src, zp, value, nh.to_array(constants[w])))
        taps.update({src: T.UINT8, zp: T.UINT8, value: T.INT32})
    require(Counter(b.shape for *_, b in matrices) == SHAPES, "wrong matrix profile")
    model.graph.output.extend(helper.make_tensor_value_info(n, t, None) for n, t in taps.items())
    return matrices, ["logits", *taps]


def answers(logits, codes, record, side):
    require(logits.shape == (VOCAB,) and logits.dtype == np.float32 and np.isfinite(logits).all(),
            "invalid vocabulary row")
    scores = logits[codes].copy()
    scores[record[0]+1:] = np.finfo("<f4").min
    answer = int(np.argmax(scores))
    require(answer == record[2+side] and scores.tobytes() == record[4+20*side:24+20*side],
            "instrumentation changed an ARC answer or score")
    return dict(final_logits_sha256=sha256(logits).hexdigest(), answer=answer,
                unrestricted=int(np.argmax(logits)))


def audit(route, sample, feed, runtime, names, matrices, reference, producers, order, witnesses):
    result = dict(zip(names, runtime.run(names, feed), strict=True))
    taps = sha256()
    totals = Counter(cells=0, changed=0, clipped=0, potential=0, sites=0)
    first = None
    peak = 0
    for i, (name, src, zp, dst, w) in enumerate(matrices):
        a, = result[src]
        z = result[zp].item()
        observed, = result[dst]
        stats, event = projection(a, z, w, observed)
        peak = max(peak, stats.pop("peak"))
        stats["sites"] = int(stats["changed"] > 0)
        totals.update(stats)
        if first is None and event:
            first = dict(event, node=name)
            witnesses[sample] = (first, a[event["row"]].tobytes(), w[:, event["column"]].tobytes())
        # Only these producer outputs have a different logical order before folding.
        if route == EXPLICIT and dst in producers:
            observed = np.take(observed, order, axis=1)
        raw = a.tobytes() + bytes([z]) + observed.tobytes()
        taps.update(raw)
        if route == EXPLICIT:
            reference[sample, i] = (name, raw)
        if route == FOLDED:
            require(reference.pop((sample, i)) == (name, raw), "folded intermediate mismatch")
    require((route == DIRECT) == bool(first), "expected clipping only for the direct route")
    observed = dict(**totals, peak=peak, first=first, taps_sha256=taps.hexdigest())
    return observed, result["logits"][0, -1]


def dot_theorems(witnesses):
    """Recompute the full first changed dot and its clipped pair per question in Lean."""
    parts = [(HERE / "Replay.lean").read_text(), """
namespace OneDNN.Arc
set_option maxRecDepth 32768
set_option maxHeartbeats 12000000
"""]
    roots = []
    for sample in sorted(witnesses):
        e, a, b = witnesses[sample]
        x, y = e["a"]
        u, v = e["b"]
        k, p, z = e["k"], e["start"], e["z"]
        require(len(a) == len(b) == k and p % 2 == 0 and p+1 < k, "wrong witness length")
        parts.append(f"""
def a{sample} : Nat := {hex(int.from_bytes(a, "little"))}
def b{sample} : Nat := {hex(int.from_bytes(b, "little"))}

theorem observed{sample} :
    let t := scan {z} {k//2} a{sample} b{sample}
    let x := a{sample} / 256^{p}
    let w := b{sample} / 256^{p}
    t.centered = {e["exact"]} ∧ t.clipped - {z} * t.column = {e["observed"]} ∧
    u x = {x} ∧ u (x/256) = {y} ∧ s w = {u} ∧ s (w/256) = {v} ∧
    (scan 0 1 x w).raw = {e["raw"]} ∧ (scan 0 1 x w).clipped = {e["clipped"]} := by
  decide +kernel
""")
        roots.append(f"OneDNN.Arc.observed{sample}")
    return parts, roots


def certificate(witnesses):
    parts, roots = dot_theorems(witnesses)
    parts.append("end OneDNN.Arc")
    return kernel_check("\n".join(parts), roots, None, "two Qwen3 ARC projection witnesses")


def worker(args):
    reference, witnesses, output = {}, {}, {}
    with TemporaryDirectory(dir=args.output) as tmp:
        work = Path(tmp)
        paths, tokenizer, plugin = artifacts(args.cache, args.graphs, work, create=True)
        qs, _, meta = questions(args.cache, tokenizer, None)
        corpus = (ARC / "evidence/q3.bin").read_bytes()
        for route in ROUTES:
            model = onnx.load(paths[route])
            if route == EXPLICIT:
                blocks = plan(model.graph)
                producers = {x for b in blocks for x in (b.gate, b.up)}
                table = next(t for t in model.graph.initializer if t.name == blocks[0].table)
                order = nh.to_array(table)
            elif route == DIRECT:
                producers, order = set(), None
            matrices, names = instrument(model)
            path = work / "taps.onnx"
            onnx.save(model, path)
            del model
            runtime = evaluate.session(path, 4, plugin, False)
            cache = evaluate.inputs(runtime)
            output[route] = {}
            for sample in SAMPLES:
                split, ordinal, _, gold, ids = qs[sample]
                require((split, ordinal, gold) == ("ARC-Easy", sample-1172, 1), "unexpected ARC ordering")
                x = dict(cache, input_ids=np.array([ids], np.int64),
                         attention_mask=np.ones((1, len(ids)), np.int64),
                         position_ids=np.arange(len(ids), dtype=np.int64)[None, :])
                row, logits = audit(route, sample, x, runtime, names, matrices,
                                    reference, producers, order, witnesses)
                record = corpus[44*sample:44*(sample+1)]
                row.update(answers(logits, meta["answer_ids"], record, int(route == DIRECT)))
                if args.captures:
                    captured = words(args.captures / route / "full.f32", len(qs), VOCAB)
                    require(logits.tobytes() == captured[sample].tobytes(), "instrumentation changed logits")
                output[route][sample] = dict(row, length=len(ids), split=split, ordinal=ordinal)
            del runtime, matrices
    require(not reference and output[EXPLICIT] == output[FOLDED], "inconsistent folded outputs")
    proof = certificate(witnesses)
    write_json(args.output / "dots.json", dict(runs=output, proof=proof, compared_full_rows=bool(args.captures)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("cache", "graphs", "output"):
        parser.add_argument("--" + key, required=True, type=Path)
    parser.add_argument("--captures", type=Path, help="also compare all final words to a complete q3arc.py run")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        worker(args)
        return
    args.output.mkdir(parents=True, exist_ok=False)
    log = args.output / "onednn.log"
    env = {k: v for k, v in os.environ.items() if not k.startswith(("DNNL_", "ONEDNN_"))}
    env.update(ONEDNN_VERBOSE="1", ONEDNN_MAX_CPU_ISA="AVX2")
    with log.open("w") as stream:
        subprocess.run([sys.executable, __file__, *sys.argv[1:], "--worker"], env=env, stdout=stream, check=True)
    data = json.loads((args.output / "dots.json").read_text())
    lengths = [data["runs"][route][str(sample)]["length"] for route in ROUTES for sample in SAMPLES]
    with log.open() as stream:
        data["dispatch"] = dispatch(stream, lengths, SHAPES)
    write_json(args.output / "q3dots.json", data)
    print("Verified", data["dispatch"]["calls"], "oneDNN projections")


if __name__ == "__main__":
    main()
