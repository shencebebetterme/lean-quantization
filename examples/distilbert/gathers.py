#!/usr/bin/env python3
"""Certify every affected column after deleting zero rows from a residual product."""
import argparse
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import subprocess

from run import WORK, build_lean
from sst2 import HERE, ROOT, acquire, digest, inputs, schedules, validate, write_json
from compact import PREFIX, export, hazard, unpack
from graphs import checked
from inference import session
from proof import check_module

import numpy as np
import onnx
from onnx import numpy_helper as nh


@dataclass
class Case:
    index: int
    channel: int
    activation: str
    zero: str
    weights: np.ndarray
    primary: np.ndarray
    unsafe: tuple
    guarded: tuple
    position: int
    occurrences: int = 0
    unmasked: int = 0
    witness: tuple | None = None


def diagnostic(out):
    """Restore ascending K order in each tile, leaving zero padding only at the end.

    The matrices, shapes and graph structure stay fixed. Never deploy this negative control.
    """
    body, _ = export(out / "full.onnx", "compact")
    validate(body == (out / "repair/compact.onnx").read_bytes(), "unexpected compact graph")
    source = onnx.load(out / "full.onnx")
    graph = onnx.load_model_from_string(body)
    tensors = {p.name: p for p in graph.graph.initializer}
    weights = {p.name: nh.to_array(p) for p in source.graph.initializer}
    cases = []
    for i, node in enumerate(source.graph.node):
        if node.op_type != "MatMulInteger":
            continue
        a, w, z, _ = node.input
        base = nh.to_array(tensors[w])
        k, n = base.shape
        prefix = f"{PREFIX}{i}_"
        old = nh.to_array(tensors[prefix+"d"])
        idx = nh.to_array(tensors[prefix+"idx"])
        groups, _, c = old.shape
        # Index zero has a zero residual. Sort it last. This reorders
        # each index and its entire row of weights together.
        order = np.argsort(np.where(idx == 0, k, idx), axis=1, kind="stable")
        rows = np.take_along_axis(idx, order, axis=1)
        naive = np.take_along_axis(old, order[:, :, None], axis=1)
        side = unpack(k, n, idx, old)
        validate(np.array_equal(weights[w], base.astype("i2") + side), "wrong first-stage repair")
        validate(np.array_equal(naive, side.reshape(k, groups, c).transpose(1, 0, 2)[
                 np.arange(groups)[:, None], rows]), "wrong row permutation")
        for group, pair, col in np.argwhere(hazard(naive)):
            channel = int(group*c + col)
            validate(k == 768, "unexpected hazard width")
            cases.append(Case(i, channel, a, z, weights[w][:, channel].copy(), base[:, channel].copy(),
                              (rows[group].copy(), naive[group, :, col].copy()),
                              (idx[group].copy(), old[group, :, col].copy()), 2*int(pair)))
        tensors[prefix + "d"].CopyFrom(nh.from_array(naive, prefix + "d"))
        tensors[prefix + "idx"].CopyFrom(nh.from_array(rows, prefix + "idx"))
    validate(len(cases) == len({(t.index, t.channel) for t in cases}) == 32,
             "unexpected count or repeated hazard in a column")
    onnx.checker.check_model(graph, full_check=True)
    return graph.SerializeToString(deterministic=True), cases


def survey(cache, out, cases):
    """Replay the exact trajectory. Count potential events, with no feedback into later layers."""
    x, _ = inputs(cache)
    graph = onnx.load(out / "recode.onnx")
    baseline = session(out / "recode.onnx", 4)
    types = {v.name: v for v in onnx.shape_inference.infer_shapes(graph).graph.value_info}
    names = sorted({k for t in cases for k in (t.activation, t.zero)})
    graph.graph.output.extend(types[name] for name in names)
    onnx.checker.check_model(graph)
    run = session(graph.SerializeToString(), 4)
    for ids in schedules()["ordered"]:
        feed = {k: v[ids] for k, v in x.items()}
        values = run.run(["logits", *names], feed)
        validate(values[0].tobytes() == baseline.run(None, feed)[0].tobytes(),
                 "instrumentation changed the score bits")
        data = dict(zip(names, values[1:], strict=True))
        for t in cases:
            a = data[t.activation]
            z = int(data[t.zero])
            idx, coefficients = t.unsafe
            j = t.position
            left, right = idx[j:j+2]
            b, c = coefficients[j:j+2].astype("i4")
            pair = a[..., left].astype("i4")*b + a[..., right].astype("i4")*c
            clipped = (pair < -32768) | (pair > 32767)
            unmasked = clipped & (feed["attention_mask"] != 0)
            t.occurrences += int(clipped.sum())
            t.unmasked += int(unmasked.sum())
            if t.witness is None and np.any(unmasked):
                row, pos = np.argwhere(unmasked)[0]
                t.witness = (a[row, pos].copy(), z, dict(id=int(ids[row]), token=int(pos)))


def literal(x):
    return f"0x{int.from_bytes(x.tobytes(), 'little'):x}"


def declaration(j, t):
    row, zero, observed = t.witness or (np.full(768, 255, "u1"), 0, None)
    bad, faulty = t.unsafe
    idx, side = t.guarded
    position = t.position
    left, right = bad[position:position+2]
    raw = int(row[bad[position:position+2]].astype("i4") @ faulty[position:position+2].astype("i4"))
    correct = int((row.astype("i4") - zero) @ t.weights.astype("i4"))
    actual = correct + int(np.clip(raw, -32768, 32767)) - raw
    validate(correct != actual, "expected a real mismatch")
    name = f"site{t.index}column{t.channel}"
    report = dict(index=t.index, column=t.channel, adjacent=[int(left), int(right)],
                  potential=t.occurrences, nonpadding=t.unmasked, observed=observed,
                  endpoint=observed is None, activation_sha256=sha256(row.tobytes()).hexdigest(),
                  zero=zero, exact=correct, unguarded=actual, theorem=name)
    statement = f"""    src{j}.map Item.base = base{j} ∧
    Addressable 768 bad{j} ∧ Addressable 768 good{j} ∧
    Certified src{j} good{j} ∧
    (live (bad{j}.flatMap Item.terms)).Perm (live (src{j}.map Item.kept)) ∧
    ¬ Layout src{j} bad{j} ∧
    exact row{j} {zero} src{j} = ({correct}) ∧
    result row{j} {zero} src{j} bad{j} = ({actual}) ∧
    ({correct} : Int) ≠ ({actual})"""
    code = f"""
def src{j} := column 384 id {literal(t.weights)}
def base{j} := column 384 id {literal(t.primary)}
def bad{j} := column {len(bad)//2} (digit {literal(bad)}) {literal(faulty)}
def good{j} := column {len(idx)//2} (digit {literal(idx)}) {literal(side)}
def row{j} := fromBytes {literal(row)}

theorem {name} :
{statement} :=
  ⟨by decide +kernel, by decide +kernel, by decide +kernel,
   certify (by decide +kernel) (by decide +kernel), by decide +kernel,
   by decide +kernel, by decide +kernel, by decide +kernel, by decide +kernel⟩
"""
    return report, code, statement


def render(cases):
    from linear import conjunction
    statements = []
    records = []
    lines = [(HERE / "Compact.lean").read_text(encoding="utf-8"),
             "namespace SST2.Compact.Gather", "open Quantization.Linear.Radix",
             "set_option maxRecDepth 16384", "set_option maxHeartbeats 30000000"]
    for j, t in enumerate(cases):
        report, code, statement = declaration(j, t)
        name = report["theorem"]
        statements.append((f"({statement})", name))
        records.append(report)
        lines.append(code)
    lines.extend([conjunction(statements), "#print axioms checked", "end SST2.Compact.Gather", ""])
    return records, "\n".join(lines).encode()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=WORK / "cache")
    parser.add_argument("--out", type=Path, default=WORK / "run")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--nanoda", action="store_true")
    args = parser.parse_args()
    cache, out = args.cache.resolve(), args.out.resolve()
    acquire(cache, offline=args.offline)
    checked(cache, out)
    build_lean()
    subprocess.run(["lake", "--wfail", "build", "Quantization.Pair.Repair"], cwd=ROOT, check=True)
    body, cases = diagnostic(out)
    survey(cache, out, cases)
    hits = sum(t.unmasked > 0 for t in cases)
    print(f"{len(cases)} unsafe columns, {hits} with an observed non-padding witness", flush=True)
    dest = out / "gathers"
    records, payload = render(cases)
    proof = check_module(dest, "GatherCapture", "SST2.Compact.Gather.checked",
                         payload, nanoda=args.nanoda)
    report = dict(columns=len(cases), observed=hits, potential=sum(t.occurrences for t in cases),
                  nonpadding=sum(t.unmasked for t in cases), witnesses=records, proof=proof,
                  compact_sha256=digest(out / "repair/compact.onnx"),
                  diagnostic_sha256=sha256(body).hexdigest(), reference_sha256=digest(out / "recode.onnx"))
    write_json(dest / "capture.json", report)
    print("Checked", proof, flush=True)


if __name__ == "__main__":
    main()
