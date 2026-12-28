"""Generate the Lean binding to a captured query, six keys and one projection row."""

from operator import index

import numpy as np

from certificate import HERE, kernel_check


def words(array):
    xs = np.asarray(array)
    if xs.dtype != np.float32 or not np.isfinite(xs).all():
        raise ValueError("expected finite binary32 values")
    if xs.ndim == 0:
        return f"0x{index(xs.view(np.uint32)):08x}"
    return "[" + ", ".join(words(x) for x in xs) + "]"


def integers(array):
    return str([index(x) for x in array])


def blocks(array):
    # Smaller chunks keep the kernel's concrete list reductions inexpensive.
    return str([[index(x) for x in group] for group in array.reshape(28, 32)])


def program(rows, w, table):
    def encoded(key):
        # Reparse serialized float encodings as integers before inserting them into Lean.
        raw = np.array([entry[key] for entry in table])
        return words(np.array([int(x, 16) for x in raw.flat], np.uint32).view("f4").reshape(raw.shape))

    base, isolated, separate = rows
    q, k = base["query"][0, 2, 5], base["key"][0, 2, :6]
    v = base["value"][0, 2, :6, 23]
    scores = [x["score"][0, 2, 5, :6] for x in rows]
    probs = [x["prob"][0, 2, 5, :6] for x in rows]
    contexts = [x["context"][0, 5, 151] for x in rows]
    codes = [index(x["codes"][0, 5, 151]) for x in rows]
    a, b = [x["accum"][0, 5] for x in (base, isolated)]
    if not np.array_equal(separate["accum"], isolated["accum"]):
        raise ValueError("integer accumulators do not agree")
    return (HERE / "Threshold.lean").read_text() + f"""
namespace OneDNN.Threshold
open Quantization.Head
set_option maxRecDepth 16384
set_option maxHeartbeats 12000000

def query := {words(q)}
def keys := {words(k)}

theorem operands :
    query.length = 64 ∧ keys.length = 6 ∧
    keys.all (fun k => k.length == 64) = true ∧
    (query ++ keys.flatten).all (fun x => decide (finite32 x)) = true := by decide +kernel

theorem attention :
    keys.map (fun k => scores (query.map decode32) (k.map decode32)) =
      (baseline.map decode32).zip (separate.map decode32) := by decide +kernel

theorem captured :
    [baseline, isolated, separate] = {words(scores)} ∧
    observed = {words(probs)} ∧ values = {words(v)} ∧
    contexts = {words(contexts)} ∧ scale = decode32 {words(base["az_scale"])} ∧
    {index(base["az"])} = 94 ∧
    (contexts.map decode32).map code = {codes} := by decide +kernel

theorem sweep :
    grid = ({encoded("score_words")} : List (List Nat)).map (List.map decode32) ∧
    grid.map (softmax 29) = ({encoded("probability_words")} : List (List Nat)).map (List.map decode32) ∧
    grid.map (softmax 30) = ({encoded("probability_words")} : List (List Nat)).map (List.map decode32) ∧
    recorded = {encoded("context_word")} ∧
    (recorded.map decode32).map code = {integers([e["code"] for e in table])} := by decide +kernel

def before : List (List Int) := {blocks(a)}
def after : List (List Int) := {blocks(b)}
def row : List (List Int) := {blocks(w[151])}

theorem propagated :
    [before, after, row].all (fun xs => xs.length == 28 && xs.all (·.length == 32)) = true ∧
    List.zipWith (List.zipWith (· - ·)) before after = row ∧
    (row.map (fun xs => xs.countP (· != 0))).sum = 764 := by decide +kernel

end OneDNN.Threshold
"""


def prove(rows, w, table, artifacts):
    names = ("rounded_bound", "scale_product", "one_step", "probabilities", "context", "crossing",
             "chain", "combinations", "projection", "operands", "attention", "captured", "sweep", "propagated")
    return kernel_check(program(rows, w, table), ["OneDNN.Threshold." + name for name in names], artifacts,
                        "six attention scores, the U8 crossing and 896 output deltas")
