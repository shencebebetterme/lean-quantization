# Replaying shared-order obstructions without the model

[简体中文](GRAPH.zh-CN.md) · [Full weight checks](WITNESS.md) · [Movement problem](ORDER.md)

A site forbids a pair of rows if their signed weights sum outside
[−128, 128] in any output column. The files below contain **site and
row indices only**. Lean and Nanoda certify **all three minima
on these sparse graphs**, independently of any model download.
The same values are lower bounds for all matrices containing the
listed conflicts.

| Model and indivisible unit | Listed forbidden edges | Moved entries | Nonidentity tables | Changed sites |
|---|---:|---:|---:|---:|
| [Qwen2.5-0.5B-Instruct, activation](orders/graph-qwen-activation.json) | 386 | 354 | 2 | 76 |
| [Qwen3-0.6B, activation](orders/graph-qwen3-activation.json) | 1,768 | 639 | 4 | 97 |
| [Qwen3-0.6B, projection](orders/graph-qwen3-individual.json) | 730 | 637 | 3 | 162 |
| [Helium-1-preview-2B, activation](orders/graph-helium-activation.json) | 8,208 | 382 | 3 | 72 |
| [Granite-3.0-2B-Instruct, activation](orders/graph-granite-activation.json) | 0 | 0 | 0 | 0 |

Additional forbidden edges can increase the true
minimum or make the problem infeasible. Certifying the published
numbers as minima on a particular export also requires verifying
the conflicts and the attaining schedules on its weights.

## Reproduce

Use the pinned Lean toolchain, lean4export, Nanoda and Python 3.13.
The following run disables Python site packages. No ONNX runtime,
numerical library or matching solver is required.

```sh
A=examples/assignment
python3 -S "$A/graph_witness.py" --theory
for c in qwen-activation qwen3-activation qwen3-individual helium-activation granite-activation
do
  python3 -S "$A/graph_witness.py" "$A/orders/cover-$c.json" "$A/orders/graph-$c.json"
done
```

To check Helium against the actual weights, install the [model
dependencies](../../requirements-model.txt) and keep the matching
external tensor data beside the [pinned model](ORDER.md#independent-checks).

```sh
H=/path/to/helium-1-preview-2b-ONNX/onnx/model_int8.onnx
C="$A/orders/cover-helium-activation.json"
python3 "$A/graph_witness.py" "$C" "$A/orders/graph-helium-activation.json" --model "$H"
python3 "$A/check_graph.py" -v
```

Use `--model FILE --save` with a new edge path to generate a certificate.
`--keep NEW_DIRECTORY` retains the Lean sources and proof exports. Each
edge block has one K and sorted unique triples [site, i, j], with i < j.
Site indices are zero-based within the matching width in the cover
archive. The graph file includes a digest of that archive.

## A linear-size representation in the column dimension

[OrderGraph.lean](../../Quantization/Pair/OrderGraph.lean) gives every
vertex its own column. In column i put 127 in row i, 2 at each
forbidden neighbor of i and 0 elsewhere. For distinct rows i and j,
only columns i and j can exceed 128. A forbidden pair reaches 129.
Thus every simple graph on an even number K of vertices occurs as the forbidden-pair
graph of a K × K signed matrix using three values. `Graph.exact_iff`
proves that replacing a real matrix by its graph representative
preserves all exact permutations under the integer hardware contract
for K ≤ 16,384 and every U8 zero point. The graph representation
itself has no upper bound on K.

## Exact widths with two and three weights

[OrderGraphSize.lean](../../Quantization/Pair/OrderGraphSize.lean)
studies the complete bipartite forbidden graph on two sets of m ≥ 3
rows. If every column has at most two distinct values, even allowing
different values across columns, its **minimum width is m²**.

* Conflicting endpoints in one column must have the same value.
  Otherwise another row on each side would have to repeat its own
  side's value to preserve within-side safety. Two values safe with
  themselves are also safe together.
* A self-conflicting value can occur at most once on each side.
  Two distinct such values would leave no legal value for a third
  row on the same side. Each column therefore witnesses at most
  one cross edge. `Graph.quadratic` injects the m² edges into columns.
* `Graph.tight` assigns one column per edge with 127 on the endpoints
  and 0 elsewhere.

Allow three weights and the **minimum width drops to m**. This is
optimal even with unrestricted signed bytes. For the upper bound
`Graph.linear` puts 127 on the left diagonal, 0 elsewhere on the left
and 2 throughout the right side. The converse `Graph.minimum` uses
the following argument.

1. If there were fewer than m columns, every row would have to conflict
   with at least two opposite rows in some single column.
2. Such a row is a strict maximum or strict minimum there. In the
   positive case its two neighbors are safe together, so their sum
   is at most 128. Both conflict with the original row, forcing its
   value above 64. Every other row on its own side is smaller. Every
   opposite row is safe with at least one neighbor and is smaller too.
   The negative case is symmetric with threshold −64.
3. Only two rows per column can be strict extrema. Fewer than m
   columns cannot accommodate all 2m rows.

The dimension result concerns the integer graph representation, without
assumptions on learned weight distributions or practical compression.

## A checkable upper bound on the graph itself

[OrderGraphEdges.lean](../../Quantization/Pair/OrderGraphEdges.lean)
collects every edge from the lower-bound obligations, including the
site-by-site routing records. [OrderGraphReplay.lean](../../Quantization/Pair/OrderGraphReplay.lean)
uses those edges to define the represented instance. `Graph.sparse_iff`
proves that its unordered conflicts are **exactly** the listed pairs.
Repeated edges and reverse orientations have no effect.

The proof checks that each table is a permutation and computes its
cost. For each forbidden pair, the two inverse slots under the site's
assigned table must have different quotients on division by two.
This criterion avoids materializing the representative matrices.
The resulting `OrderReplay.sparse` proves the three exact optima,
including the feasible orders and their site assignment. On both
small regression examples, swapping the table owners preserves the
three totals but introduces a forbidden pair. Lean checks that the
swapped plans are rejected.

## Proof boundary

[graph_witness.py](graph_witness.py) generates a canonical witness for
each listed edge using the diagonal value 127 and the neighbor value 2.
`Graph.binds_iff` relates this witness to an actual forbidden pair.
The generated `OrderReplay.graph` transfers all three lower bounds to
arbitrary real sites. Its upper-bound clause assumes an actual schedule
with verified layouts. The reader follows the exported statement,
checks the exact set of edges, orders and owners and sends the same
export to Nanoda. The set need not be the smallest possible certificate.

Without `--model` the result reports `exact_sparse: true` for each
width and `model_bound: false` for the archive. With a model,
the script also verifies its identity, re-extracts conflicting signed
pairs, checks the witness coordinates and the entire candidate schedule
in NumPy. Use [witness.py --elide --layouts](WITNESS.md) for independent
kernel proofs over the complete assigned matrices.
