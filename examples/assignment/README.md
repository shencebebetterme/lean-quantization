# Certified row pairing for signed weights

[简体中文](README.zh-CN.md) · [Minimum movement with zero risk](ORDER.md)

## Full MiniLM model

The [24 certificates](minilm/) cover all 36 constant-weight MatMulInteger
nodes in the pinned all-MiniLM-L6-v2 ONNX model. Each projection can pair
arbitrary rows. Nodes with the same activation, activation zero point and
K dimension share one row order, so query, key and value can reuse one
activation Gather. Each order applies to **both** operands of the dot product.

| Projection over six layers | K × combined N per group | Adjacent corrections | Certified minimum |
| --- | ---: | ---: | ---: |
| Query, key and value together | 384 × 1152 | 28,635 | 13,371 |
| Attention output | 384 × 384 | 9,527 | 1,875 |
| Feed-forward expansion | 384 × 1536 | 39,647 | 20,026 |
| Feed-forward contraction | 1536 × 384 | 7,429 | 215 |
| **Total** | | **85,238** | **35,487** |

This saves 49,751 nonzero residual entries (58.37%). It counts entries
before multiplication by an activation batch. Timing, memory traffic,
other instruction choices and different grouping policies are outside
this objective.

Run from the repository root. The default replay reads the signed weights
from a [pinned local model](#verify-provenance-against-a-local-model) and
uses the checked-in certificates. It needs neither SciPy nor NetworkX.

```sh
lake --wfail build qassign
python3 -m pip install -r requirements-model.txt
MODEL=/path/to/model_qint8_avx512_vnni.onnx
python3 examples/assignment/general.py "$MODEL" .work/pair/plan.json
```

[general.py](general.py) checks the model digest, joins weight matrices
along the column axis, checks the join against each original block, and
calls the compiled Lean checker on all groups. It also recounts the
selected and original costs on each individual matrix with NumPy.
The JSON plan's `groups` entries contain zero-based ONNX `indices` in graph
order, the checked K-index `order`, dimensions, costs, dual values and
SHA-256 digests for the joined bytes and certificate. The first node
index names the group and its certificate file.

### Cost of sharing an activation order

With a separate order for each of the 36 projections, the Q/K/V total
drops from 13,371 to 5,852. The other 18 matrices have exactly the same
orders and certificates. The independent minimum is **27,968** entries.
Sharing saves twelve distinct orders at the cost of 7,519 more entries.
This is an ablation of the grouping policy. A backend must support distinct
Q/K/V permutations to consume the independent plan.

```sh
python3 examples/assignment/general.py "$MODEL" .work/pair/independent.json --independent
```

[Only the 18 additional certificates](minilm/independent/) are needed for
this comparison. The optional model test replays both policies and checks
that they cover the same 36 nodes.

### General matching certificate

```sh
.lake/build/bin/qassign --general WEIGHTS.bin CERT.txt
```

`WEIGHTS.bin` contains K × N signed bytes in row-major order. The first
three lines of the text certificate contain `K N D` with a positive integer
scale D, the K indices in pair order, and K signed integer vertex potentials.
Each remaining line is a nonnegative integer price followed by a space
and a K-character bit mask for an odd set. Bit i denotes membership of
row i. An example from [OddCut.lean](OddCut.lean) is

```text
6 9 1
0 1 2 3 4 5
0 0 0 0 0 0
1 111000
```

[AssignmentMatching.lean](../../Quantization/AssignmentMatching.lean)
proves that the checker accepts exactly a perfect matching attaining a
feasible lower bound with well-formed inputs. The cost C(i,j) counts
columns where the absolute sum of the two signed weights exceeds 128.
For every distinct pair (i,j) the checker verifies

```text
y[i] + y[j] + sum(price[S] for S containing exactly one of i,j) <= D * C(i,j).
```

Every perfect matching uses each vertex once and crosses each odd cut at
least once. Thus `sum(y) + sum(price)` is a lower bound on D times the
cost of any perfect matching. Equality on the chosen matching proves
optimality. The checker uses symmetry to inspect one triangle of each
matrix, covering 8,396,928 distinct edges across the 24 groups. Bounds
at or below zero are immediate.

* `accept_optimal` proves minimality over all perfect matchings.
  `accept_le_split` compares it with every even/odd pairing.
* `accept_sparse_minimum` also lets the competing repair change either
  or both weights of a pair. Any additive residual leaving a safe primary
  pair has at least as many nonzero entries as the chosen sparse repair.
* `accept_qkv_minimum` proves the common-order result for three projections
  under explicit column-concatenation hypotheses.
* [OddCut.lean](OddCut.lean) proves a strict gap on two zero-cost triangles.
  Vertex potentials alone give at most zero, while the true optimum is one.
  A mutation test in [check.py](check.py) constructs an even cut that would
  certify a false optimum if oddness were ignored.

The model-wide result is a run of the compiled, proved checker. Parsing
ONNX and the text files, constructing the joined matrices and executing
native code remain outside Lean's kernel. The small embedded examples
below use direct kernel computation.

### Regenerate certificates

The optional [producer](solve.py) starts from a fixed-point-free assignment
on all K rows. Adding the two directed lower bounds gives undirected vertex
potentials with D = 2. It looks for a perfect matching in a sparse subgraph.
When a gap remains, it raises the price of an odd connected component of
the tight edges until a new edge becomes tight. This heuristic suffices
for all 24 groups, with seven priced cuts across five groups. It can fail
on other inputs. All proposed certificates are independently checked
against the complete graph by Lean.

```sh
# Tested with CPython 3.13 and requirements-model.txt
python3 -m pip install scipy==1.18.1 networkx==3.7
python3 examples/assignment/general.py "$MODEL" .work/pair/fresh.json \
  --generate .work/pair/certificates
```

## Minimum-cost even/odd row pairing

For a row-major `K × N` matrix of signed bytes, put `m = K / 2`. Keep row
`2i` in the first lane of each pair and choose row `2π(i)+1` for its partner.
The cost of pairing `i` with `j` is the number of columns `t` for which
`abs(W[2i,t] + W[2j+1,t]) > 128`. Both endpoints ±128 are free. A single
permutation is shared by all columns. The identity gives consecutive pairs.

### Reproduce the 64-byte MiniLM example

Run from the repository root with the pinned Lean toolchain.

```sh
lake --wfail build qassign
lake env lean -DwarningAsError=true --run examples/assignment/MiniLM.lean .work/pair
.lake/build/bin/qassign .work/pair/weights.bin .work/pair/certificate.txt
python3 examples/assignment/check.py
```

The Lean kernel checks the slice and the proof of the minimum before
exporting the exact bytes and vectors to the two files. The CLI returns

```json
{"cost":1,"dual":1,"identity_cost":3,"k":8,"n":8,"optimal":true}
```

The four lines of `certificate.txt` are `K N`, the zero-based permutation
π, and integer potentials u and v. Each vector has exactly m entries.
`weights.bin` contains exactly K·N bytes, in two's complement with no
header or padding. Exit 1 means a certificate check failed. Exit 2 means
an input, shape or file error.

```text
8 8
0 2 3 1
1 1 0 1
0 -1 -1 0
```

The example is an intentionally small slice with a nontrivial obstruction.
Every row and every column of the cost matrix has a zero. Rows 0, 1 and 3
can only use columns 1 and 2 at zero cost, so at least one correction is
unavoidable. The certificate attains this lower bound.

```text
1 0 0 1
1 0 0 1
0 0 0 0
1 0 1 2
```

The same weights permit the unrestricted pairs (0,2), (1,7), (3,5), (4,6)
with cost **zero**. [MiniLM.lean](MiniLM.lean) also proves this counterexample
to extending the even/odd optimum to arbitrary pairings.

The repository-wide Nanoda replay covers the library. To independently
check the embedded examples, including the [shared-order proofs](ORDER.md), run

```sh
python3 examples/assignment/replay_examples.py
```

### What Lean checks

[Assignment.lean](../../Quantization/Assignment.lean) proves
`optimal_of_certificate` for arbitrary natural costs. For every edge
`u[i] + v[j] ≤ C[i,j]`, with equality on selected edges. Each matching sums
each potential once, so `sum(u) + sum(v)` bounds every total from below.
`Permutation.order_perm` shows that interleaving the pairs still visits every
K index once. Apply that order to both activations and weights.

`accept_iff` connects the executable check to the signed-byte definition,
shape, permutation, equality and all inequalities. It sign-extends the
bytes before addition, counts selected edges exactly and stops scanning
other edges when the required lower bound is reached. A nonpositive
bound is immediate. Neither a supplied cost matrix nor a solver is needed.
`accept_optimal` and `accept_totals` prove minimality and the reported
equalities for accepted data. The objective counts corrections. It
does not model packing, memory traffic or wall time.

The kernel proof uses the embedded bytes. Reading ONNX, parsing the text
certificate, printing JSON and running the compiled CLI are outside the
kernel proof. [check.py](check.py) tests those boundaries, including
mutations that keep *all selected edges tight*, exhaustive permutations
through m = 6, all 65,536 signed-byte pairs and a 1536 × 384 stress test.

## Verify provenance against a local model

The example uses [all-MiniLM-L6-v2 at revision 1110a243](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/blob/1110a243fdf4706b3f48f1d95db1a4f5529b4d41/onnx/model_qint8_avx512_vnni.onnx),
initializer `onnx::MatMul_977_quantized`, slice `[0:8, 260:268]` with zero-based
half-open indices. The optional test checks the file SHA-256, tensor type
and shape, compares each of the 64 source bytes with the Lean export, and
replays both model-wide matching policies.
No model download is needed for the default tests.

```sh
python3 -m pip install -r requirements-model.txt
python3 examples/assignment/check.py --onnx /path/to/model_qint8_avx512_vnni.onnx
```
