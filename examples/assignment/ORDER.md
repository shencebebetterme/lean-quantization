# Which zero-risk orders move the fewest entries?

[简体中文](ORDER.zh-CN.md) · [Residual minimization](README.md) · [Qwen inference](../qwen/README.md) · [Model-free replay](GRAPH.md) · [Fewer gathers on ARC](ELISION.md)

Consider a signed byte matrix W with K rows. An order p gathers
`A[p[i]]` and `W[p[i], :]` together. A pair of rows is safe when **every**
column satisfies `-128 ≤ W[i,c] + W[j,c] ≤ 128`. Can the saturating U8×S8
dot be exact on every activation row? If so, how few entries of the order
need differ from identity?

* [orders.py](orders.py) fixes a partition. It certifies the minimum for
  each group separately or proves that no order works for that group.
* [ordercover.py](ordercover.py) lets sites choose from **any number of
  tables**. It charges each table once, even if many sites use it. Lean
  compares the candidate against every partition of the same indivisible
  sites, including partitions using more or fewer tables.

Neither cost measures bytes read per token or actual Gather latency.
A dense Gather may still read the whole vector.

## Fixed partitions

An activation site groups projections with the same activation tensor,
activation zero point and K. Other policies give each projection a
separate order or share one across each K. The bound counts original
pairs with any unsafe column and rounds a count of one up to two, since
a permutation cannot move exactly one position. Counts sum over groups.

| Policy | Projections | Groups | Adjacent risks | Bound | Minimum moved | Strict groups |
|---|---:|---:|---:|---:|---:|---:|
| Qwen2.5-0.5B-Instruct, [per activation](orders/qwen-activation.json) | 168 | 96 | 715 | 658 | **665** | 7 |
| Same, [per projection](orders/qwen-individual.json) | 168 | 168 | 715 | 697 | **711** | 14 |
| Same, [per K](orders/qwen-width.json) | 168 | 2 | 715 | 354 | **354** | 0 |
| Qwen3-0.6B, [per activation](orders/qwen3-activation.json) | 196 | 112 | 2,283 | 1,900 | **1,909** | 6 |
| all-MiniLM-L6-v2 VNNI, [per activation](orders/mini-activation.json) | 36 | 24 | 85,238 | — | **all infeasible** | — |
| Same, [per projection](orders/mini-individual.json) | 36 | 36 | 85,238 | — | **all infeasible** | — |
| Xenova MiniLM, [per activation](orders/reduced-activation.json) | 36 | 24 | 0 | 0 | **0** | 0 |

A risk is one adjacent pair and one column that need a correction.
One pair can account for multiple risks. The seven strict Qwen2.5
activation groups are anchored at nodes 343, 736, 867, 1260, 1285,
2583 and 3250. At 1260, eight bad pairs contain 16 rows. Every row has a
safe partner among them, yet at most seven disjoint safe edges can be
selected. The optimal order moves **nine** entries. At 2583, nodes 2583
and 2587 must share one order. The infeasible MiniLM model is also the
one where the [residual solver](README.md) certifies 35,487 remaining
corrections under activation sharing.

## Free assignment of orders

[Independent lower-bound replay](WITNESS.md) checks the sharing obstruction
for Qwen3 using 2,338 distinct bytes at K = 1024 and for Helium using 8,710
at K = 2560. It can also replay the assigned orders on complete matrices.
All five schedules simultaneously minimize the number of nonidentity
tables. The table count below includes identities, which can be elided.

| Indivisible sites | Sites | Tables used | Minimum total moved, by K | Total |
|---|---:|---:|---|---:|
| [Qwen2.5 activations](orders/cover-qwen-activation.json) | 96 | 2 | 896 → 335, 4864 → 19 | **354** |
| [Qwen3 activations](orders/cover-qwen3-activation.json) | 112 | 4 | 1024 → 476 + 2, 2048 → 127, 3072 → 34 | **639** |
| [Qwen3 projections](orders/cover-qwen3-individual.json) | 196 | 4 including identity | 1024 → 476 + 0, 2048 → 127, 3072 → 34 | **637** |
| [Helium-1-preview-2B activations](orders/cover-helium-activation.json) | 97 | 3 | 2560 → 373 + 2, 7040 → 7 | **382** |
| [Granite-3.0-2B-Instruct activations](orders/cover-granite-activation.json) | 160 | 2 identities | 2048 → 0, 8192 → 0 | **0** |

Add `--elide` to `ordercover.py` to assign identity to every clean site.
The checker validates the new assignment. The output plan can be passed
to [the deployment checker](../deploy/README.md) with `--method order`.
One identity per affected K may appear in the plan, with zero movement
and no stored index tensor. The [pointwise proof](WITNESS.md#which-sites-need-an-order)
also establishes which sites must use nonidentity.

For Qwen3, all 140 projections with K = 1024 cannot share one order.
Row 271 has no partner across these matrices. Sharing across 136 of
them works. The remaining four are the sites at [419, 423] and
[1109, 1113]. A single transposition serves those four. If a compiler
can assign separate orders to consumers of the same activation, 24 of
the 140 projections can use identity and the other 116 use one table.
The difference of two moved entries is an exact price of the grouping
restriction under this cost.

## Replay or generate

Run from the repository root. Certificates contain sparse moves, indices,
integer prices and digests. Weight tensors stay local. Replay needs NumPy
and ONNX. Search also uses NetworkX, with SciPy for a weighted fallback.

```sh
examples/assignment/build_order.sh
python3 -m pip install -r requirements-model.txt
A=examples/assignment
Q=/path/to/qwen05/onnx/model_int8.onnx
Q3=/path/to/Qwen3-0.6B-ONNX/onnx/model_int8.onnx
python3 "$A/orders.py" "$Q" .work/qwen-plan.json \
  --certificates "$A/orders/qwen-activation.json"
python3 "$A/ordercover.py" "$Q3" .work/qwen3-cover.json \
  --certificates "$A/orders/cover-qwen3-activation.json"
python3 -m pip install scipy==1.18.1 networkx==3.7
python3 "$A/orders.py" "$Q" .work/one.json --nodes 1260 \
  --save-certificates .work/one-proof.json --artifacts .work/one-files
python3 "$A/ordercover.py" "$Q3" .work/cover.json \
  --save-certificates .work/cover-proof.json
```

Use `--group individual` or `--group width` for the other fixed policies
and `--unit individual` to let a cover separate consumers of an activation.
A failed search raises an error. Only a verified zero-scale certificate
reports infeasibility. An accepted order may differ from a previous solve
when multiple optima exist. The JSON output's `groups` contain the original
zero-based graph `indices` and an `order` for every feasible site. Table
identifiers are local to K. Infeasible sites have no order. In a fixed
partition summary the movement totals apply only to optimal groups.

The front end extracts top-level MatMulInteger weights that are static
two-dimensional int8 initializers with an absent or all-zero int8 weight
zero point and even K between 2 and 16,384. It records unsupported and
dynamic weights in `skipped`. It joins columns in graph order and supports
external tensor data. Replay pins the ONNX file and the exact selected
weight bytes separately, including bytes read from external files. ONNX
parsing, hashes, grouping and the suitability of an activation as U8 with
a scalar zero point remain outside Lean. Model-level claims here refer
to the weight matrices and this hardware recurrence. The
[deployment path](../avx2/lower.py) also checks operand types and graph scope.

### Two checks for Helium-1-preview-2B

Keep the matching `model_int8.onnx_data` beside the ONNX model.
[One archive](orders/cover-helium-activation.json) proves optimality over
every reassignment of the 97 activation sites. A [second archive](orders/helium-tables.json)
fixes the three chosen groups and verifies their actual rewritten weight
bytes and their individual minima. The latter also exports inputs for a
standalone recheck of an external rewrite. Use a fresh artifact directory.

```sh
A=examples/assignment
H=/path/to/helium-1-preview-2b-ONNX/onnx/model_int8.onnx
python3 "$A/ordercover.py" "$H" .work/he-cover.json \
  --certificates "$A/orders/cover-helium-activation.json"
python3 "$A/orders.py" "$H" .work/he-tables.json --group partition \
  --certificates "$A/orders/helium-tables.json" --artifacts .work/he-bytes
T=.work/he-bytes/46
.lake/build/bin/qorderdual "$T/original.s8" "$T/rewritten.s8" "$T/proof.json"
```

To check a different binary produced by a compiler, substitute its row-major
bytes for the second argument, in the same column order. The large table
has 2,560 × 624,000 signed bytes. Its 142 projections require **373**
moves despite only 372 bad pairs. Row 358 has no safe partner among the
744 forced rows. The solver brings in original pair 993, using row 1987
to match row 358. A second table moves two entries for the activation at
nodes [428, 432, 436]. The 24 projections with K = 7040 share a third
table moving seven entries. Remove `--certificates` and pass
`--save-certificates FILE` to `ordercover.py` to solve from the model alone.

## What the checker proves

[OrderDual.lean](../../Quantization/Pair/OrderDual.lean) accepts a permutation
of all K rows. Both parities can move. Let D be a nonnegative integer.
A safe edge retaining an original pair costs zero. One joining different
pairs costs D. Such an edge forces at least one changed position.
Conversely, alternating cycles of an original and a proposed perfect
matching let the proposer keep both positions of retained pairs and one
position of each other pair. Lean checks the final order directly.

For every safe edge the certificate establishes

```text
y[i] + y[j] + sum(z[S] over odd sets S crossed by (i,j))
  <= (0 if i // 2 == j // 2 else D).
```

The vertex prices y are signed integers. Odd-cut prices z are nonnegative.
Every perfect matching crosses each odd cut, so the dual value
`sum(y) + sum(z)` lower-bounds D times the number of moved positions.
With D positive, equality certifies the optimum. A positive dual at D = 0
rules out every clean permutation. The verifier can skip a cross edge
when the two endpoint upper bounds, each including every incident cut,
are both at most D/2. `verifyBounds_iff` proves this pruning sound and
complete for the stated inequalities.

[zero_cost.py](zero_cost.py) first pairs rows of bad original pairs. For
a deficient matching it tries to use untouched donor pairs. A separator
of the induced graph and its odd components can certify the extra cost.
If r original pairs are bad and deleting S leaves o odd components, a
scale-two certificate assigns one to every forced row outside S and one
to each odd component. Its value is `2r + o - |S|`. On the entire graph,
a Tutte obstruction instead uses scale zero, vertex price −1 on S, and
unit prices on the odd components. The fallback solves a fractional
matching LP, adds violated odd cuts, and reconstructs integer prices.
It can require quadratic storage. None of the solver, numerical tolerances
or matching algorithms is trusted for correctness.

`exact_iff` proves that clean permutations are exactly those computing
the centered dot for all U8 rows and widening orders, even for a fixed U8
zero point. `pulse_error` gives the exact error on a row with just the two
chosen bytes at 255. With a refutation, `counterexample` guarantees such a
row and column for every permutation, failing for every zero point.
`from_bytes` connects the fixed-policy check to actual rewritten bytes.

### A lower bound for every placement of shared tables

[OrderCover.lean](../../Quantization/Pair/OrderCover.lean) sums movement
over an arbitrary list of tables. The union of demanded original pairs
gives a lower bound. For Qwen3 the center is activation site 4 within
K = 1024. Its neighbors sharing at least two demanded pairs cover all 476
demands. If any uses a different table, the two shared demands are charged
twice. Otherwise one table already moves at least 476 entries. Row 271
is isolated even across just the sites with a bad original pair, so
another table must move at least two entries. `Cover.optimal_exact` proves
the resulting minimum for all assignments.

[OrderClauses.lean](../../Quantization/Pair/OrderClauses.lean) handles
Helium's stricter case. A label is the index of an original pair. A chain
of sites is connected when each site except the last shares a demanded
label from the clause with a later site. With no extra charge at any such
label, the sites must all use the same table. A row with no safe partner
across the chain contradicts this. A restricted clause also allows a
partner outside the union of demanded pairs, which costs one extra change
there. Every clause thus forces an extra charge somewhere.

For K = 2560 the union contains 372 pairs. The first two clauses require
a repeated charge in each of {179, 639} and {412, 639}. If 639 is not
repeated, 179 and 412 both are. A restricted clause at row 358 forces a
third distinct charge. If 639 is repeated, the three clauses with label
sets {345, 412, 703}, {179, 610, 703, 822, 1238} and {179, 345, 412}
have empty common intersection and omit 639, so at least two more charges
are needed. `Cover.verify_optimal` checks this reasoning and the attaining
orders. The solver in [cover_search.py](cover_search.py) searches connected
components and removes redundant labels. Its search depth defaults to
three extra charges. It tries partitions with one or two tables per K.
The lower-bound proof quantifies over any number of tables. A failed
search carries no conclusion.

### Native interface

```sh
.lake/build/bin/qorderdual ORIGINAL.s8 REWRITTEN.s8 PROOF.json
.lake/build/bin/qorderdual --refute ORIGINAL.s8 PROOF.json
.lake/build/bin/qorderdual --cover SITES.s8 PROOF.json
```

The first two modes read one row-major K×N signed byte matrix. The proof
is the `proof` object of a fixed-policy archive entry, with integer `k`,
`n`, `scale`, sparse `vertex` pairs [index, price], `cuts` with `price`
and `members`, and `moves` pairs [slot, source row]. Missing prices are
zero. Missing moves are identity. The refutation mode requires zero scale
and no moves. The cover input appends one complete row-major matrix per
site in order. Its proof contains `k`, `sites` as [width, owner] pairs,
`tables` as lists of moves, and `star` as null or [center site, blocked row].
With a null star, optional `clauses` hold [depth, list of clauses]. Each
clause gives `labels`, `chain`, `row` and `restricted`. The Python tools
can retain these inputs under `--artifacts`. The cover checker verifies
the chosen orders against every source matrix. Graph serialization and
any exported rewrites require their own checks.

## Independent checks

```sh
python3 examples/assignment/check_orders.py -v
python3 examples/assignment/replay_examples.py
ORDER_MODELS=/path/to/cache ORDER_BIG_MODELS=/path/to/cache \
  python3 examples/assignment/check_orders.py -v
```

The small tests compare against exhaustive assignments to physical slots,
including every graph on four rows and random graphs up to ten rows.
They also mutate cuts, orders, clauses, rewritten bytes and external data.
The optional cache layout follows [check_orders.py](check_orders.py).
`ORDER_MODELS` selects [Qwen2.5 and both MiniLM exports](../avx2/assets.json)
and [Qwen3](https://huggingface.co/onnx-community/Qwen3-0.6B-ONNX/blob/79346d370dfae34801d26993fda9ae2372900fd0/onnx/model_int8.onnx).
`ORDER_BIG_MODELS` selects
[Helium](https://huggingface.co/onnx-community/helium-1-preview-2b-ONNX/tree/5b88bc7be2c5c27399bf340fd52a0cf9f4cb2d0e/onnx)
and [Granite](https://huggingface.co/onnx-community/granite-3.0-2b-instruct/tree/866e8f6898560676ec315f05143765391c2e50b7/onnx).
Each archive pins the model file and selected weights by SHA-256.

[ZeroProof.lean](ZeroProof.lean) checks a Qwen2.5 slice requiring three
moves when the simple bound is two, plus a MiniLM slice with two safe
partners per row but no perfect matching. It proves vertex prices alone
cannot refute the latter. [CoverProof.lean](CoverProof.lean) checks two
Qwen3 slices with incompatible orders. Their union bound is two and their
shared-table minimum is four. [ClauseProof.lean](ClauseProof.lean)
checks two small matrices made of real Helium columns where a donor
forces a fifth move. Lean's kernel and Nanoda replay these small instances.
The tables use the compiled Lean checker. [Full-matrix kernel replay](PACKED.md)
additionally covers every projection in all 256 activation groups from
the two Qwen exports and two MiniLM exports, including 13 strict optima
and 24 infeasible groups.
