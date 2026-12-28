# How many entries must a family of shared orders move?

[简体中文](WITNESS.zh-CN.md) · [Movement problem and archives](ORDER.md) · [Complete matrix checks](PACKED.md) · [Model-free replay](GRAPH.md) · [Fewer gathers on ARC](ELISION.md)

A site contains all projections that must use the same order. At a given
K, any number of sites may share a table. Count a table's moved entries
once, regardless of its number of users. [witness.py](witness.py) checks
lower bounds over **all assignments to any number of tables**. It
extracts signed bytes at a small set of coordinates, then proves that
every matrix completion preserving those bytes has at least that cost.

## Replayed lower bounds

| Model and indivisible unit | K | Base demands | Lower bound | Distinct bytes required | Total weight bytes |
|---|---:|---:|---:|---:|---:|
| Qwen2.5-0.5B-Instruct, activation | 896 | 335 | 335 | 670 | 253,231,104 |
| Same | 4864 | 19 | 19 | 38 | 104,595,456 |
| Qwen3-0.6B, activation | 1024 | 476 | **478** | 2,338 | 293,601,280 |
| Qwen3-0.6B, projection | 1024 | 476 | **476** | 952 | 293,601,280 |
| Qwen3-0.6B, either unit | 2048 | 127 | 127 | 254 | 58,720,256 |
| Same | 3072 | 34 | 34 | 68 | 88,080,384 |
| Helium-1-preview-2B, activation | 2560 | 372 | **375** | 8,710 | 1,617,100,800 |
| Same | 7040 | 7 | 7 | 14 | 432,537,600 |

All four archives have attaining schedules checked by the
[compiled Lean verifier](ORDER.md#independent-checks). Adding independent
widths gives **354** moved slots for Qwen2.5, **639** for Qwen3 activation
groups, **637** for Qwen3 individual projections and **382** for Helium.
A different completion of the remaining bytes can cost more, or even
be infeasible. The lower bound alone survives arbitrary changes to
those other entries.

The distinct-byte count is the number of unique (site, row, column)
coordinates fixed by this certificate. Other certificates might use
fewer bytes. ONNX parsing, hash checks and the feasibility
test for the supplied schedule still read every weight.

## Number of tables

The same orders minimize a second cost. Count each nonidentity table
once, even if many sites use it, and allow the compiler to omit
identity. The optimum applies across all assignments, including ones
that move more entries.

| Model and unit | Moved entries per table, grouped by K in the order above | Fewest nonidentity tables |
|---|---|---:|
| Qwen2.5, activation | 335 / 19 | 2 |
| Qwen3, activation | (476, 2) / 127 / 34 | 4 |
| Qwen3, projection | (476, 0) / 127 / 34 | 3 |
| Helium, activation | (373, 2) / 7 | 3 |
| Granite-3.0-2B-Instruct, activation | 0 / 0 | 0 |

[OrderWitnessCount.lean](../../Quantization/Pair/OrderWitnessCount.lean)
proves these bounds without extra weight coordinates. A positive
movement lower bound forces at least one nonidentity table. If every
possible partner of some row is forbidden in at least one site that
cannot use identity, one nonidentity table cannot serve those sites.
This applies at K = 1024 in Qwen3 by activation and K = 2560 in Helium.
The count describes stored permutations. The number of executed gathers
and their latency depend on the deployment.

## Which sites need an order?

`--elide` assigns identity to every site whose original layout is clean.
This preserves both optima above. In the activation policy, a deployment
that inserts one Gather per changed site can omit 20 gathers in Qwen2.5,
15 in Qwen3 and 25 in Helium.

| Model and unit | Sites | Minimum changed sites | K summed over changed sites |
|---|---:|---:|---:|
| Qwen2.5, activation | 96 | 76 | 119,680 |
| Qwen3, activation | 112 | 97 | 164,864 |
| Qwen3, projection | 196 | 162 | 231,424 |
| Helium, activation | 97 | 72 | 215,680 |
| Granite, activation | 160 | 0 | 0 |

[OrderWitnessRoutes.lean](../../Quantization/Pair/OrderWitnessRoutes.lean)
proves a pointwise lower bound from one unsafe original pair per
changed site. A competitor may choose a different order at every site.
`Route.Least.weighted` extends optimality to **any nonnegative integer
cost per changed site**. For example, the last column charges K for
each nonidentity order. A plain U8 gather of one row writes K bytes.
Other compilers may fold or fuse gathers. The projection policy counts
consumers, even if they read the same activation.

## Complete assigned matrices

We replayed all signed weights in the three activation-sharing
[deployed ARC plans](ELISION.md), after routing already-safe sites
to identity. The links give compact records with the deployment plan
hashes and a layout digest per K.

| Model | Sites | Projections | Column panels | Signed weight bytes |
|---|---:|---:|---:|---:|
| [Qwen2.5](evidence/layout-qwen-activation.json) | 96 | 168 | 120 | 357,826,560 |
| [Qwen3](evidence/layout-qwen3-activation.json) | 112 | 196 | 112 | 440,401,920 |
| [Helium](evidence/layout-helium-activation.json) | 97 | 169 | 126 | 2,049,638,400 |
| Total | 305 | 533 | 358 | 2,847,866,880 |

For Qwen2.5 we ran the full pipeline directly. We also checked every
site of the original Qwen3 and Helium plans, then checked the 15 and
25 changed layouts separately. We combined the verified panels in
archive order and recomputed both weight hashes, assignment and
column coverage against the deployed plan. Helium's 2560 × 48000
output projection used six panels. These are independent proofs
joined by the reader. The digests allow a new replay to be compared
without redistributing the weights.

The [separate Qwen3 projection policy](evidence/layout-qwen3-individual.json)
also passed full layout replay, split by K. All 196 sites fit into
one panel apiece. It covers the same 440,401,920 bytes under a
different sharing constraint and reaches 637 moved entries. It is
excluded from the deployment total above.

## Run

Use the [pinned model files](ORDER.md#independent-checks) and the same
Lean, lean4export, Nanoda and Python setup as [packed.py](PACKED.md).
No optimizer is needed. Keep external tensor data beside its ONNX file
for both Helium and Granite.

```sh
A=examples/assignment
Q=/path/to/qwen05/onnx/model_int8.onnx
Q3=/path/to/Qwen3-0.6B-ONNX/onnx/model_int8.onnx
H=/path/to/helium-1-preview-2b-ONNX/onnx/model_int8.onnx
G=/path/to/granite-3.0-2b-instruct/onnx/model_int8.onnx
python3 "$A/check_witness.py" -v
python3 "$A/witness.py" "$Q" "$A/orders/cover-qwen-activation.json"
python3 "$A/witness.py" "$Q3" "$A/orders/cover-qwen3-activation.json"
python3 "$A/witness.py" "$Q3" "$A/orders/cover-qwen3-individual.json"
python3 "$A/witness.py" "$H" "$A/orders/cover-helium-activation.json"
python3 "$A/witness.py" "$G" "$A/orders/cover-granite-activation.json"
```

To bind the deployment plan, add `--plan FILE`. The reader checks every
selected site's indices, owner, complete order, original and rewritten
matrix digests, dimensions and initial risks. It returns the digest of
the supplied plan. Use the same `--elide` setting in both commands.

```sh
lake --wfail build qorderdual
mkdir -p .work
python3 "$A/ordercover.py" "$Q3" .work/q3.json --elide \
  --certificates "$A/orders/cover-qwen3-activation.json"
python3 "$A/witness.py" "$Q3" "$A/orders/cover-qwen3-activation.json" \
  --elide --plan .work/q3.json
```

Use `--widths 1024` on Qwen3 to select just the difficult width.
Add `--layouts` to also generate a kernel proof for **all weight
bytes** of each selected site under its assigned order. This may take
hours. `--layouts --jobs 4` processes up to four independent sites in
parallel. The default is one worker. Allow several GiB of memory per
worker on the larger inputs. `--keep NEW_DIRECTORY` retains sources, exports and Nanoda
configs. Keep replay files local. They contain signed weight values,
including whole matrices with `--layouts`.

To reproduce the compact Qwen3 record with the plan above, run

```sh
python3 "$A/witness.py" "$Q3" "$A/orders/cover-qwen3-activation.json" \
  --elide --plan .work/q3.json --layouts --jobs 2 --compact > .work/q3.layouts.json
cmp .work/q3.layouts.json "$A/evidence/layout-qwen3-activation.json"
```

`--compact` still checks every selected byte. It hashes the ordered
layout records with each panel replaced by its [start, width] pair.
The input is compact, key-sorted ASCII JSON. This preserves the node
indices, row and column counts, owner, movement, source and rewritten
matrix hashes independently of parallelism and proof declaration counts.
Use `--widths` to replay just one width and compare its group object.

## Why sparse evidence works

* [OrderWitness.lean](../../Quantization/Pair/OrderWitness.lean) uses
  a six-byte record with two signed weights, a 24-bit column and an
  eight-bit site index. If the sum lies outside [−128,128], the two
  rows cannot be partners. Each witnessed original pair forces at least
  one moved slot. Counting each such pair once gives the base demand.
* [OrderWitnessStar.lean](../../Quantization/Pair/OrderWitnessStar.lean)
  witnesses two common demands between a center and each selected site.
  For Qwen3, putting any linked pair of sites on different tables pays
  twice for two demands. Otherwise one table pays for the entire union
  of 476. Every possible partner of row 271 is forbidden at some active
  site, so an additional nonidentity permutation must move at least two.
* [OrderWitnessFamily.lean](../../Quantization/Pair/OrderWitnessFamily.lean)
  links sites by shared demands along a chain. For Helium, six such
  families force three distinct excess charges. The final restricted
  case permits a donor from outside the witnessed demands. To avoid
  assuming the absence of any further demands, the checker also proves
  an unrestricted two-charge bound. If any new demand appears, it
  already pays for the third charge.
* [OrderWitnessLayout.lean](../../Quantization/Pair/OrderWitnessLayout.lean)
  composes those bounds with independently checked layouts. Each
  site can be split into panels of at most 8192 output columns. All
  panels must use its assigned table. When their columns cover the
  site, the whole site admits that order. This lets very wide projections
  share a table without forming one huge proof input.

## Proof boundary

The generated `OrderReplay.checked` proves a lower bound for every
collection of sites satisfying the sparse coordinate bindings.
`OrderReplay.certified` names the proposed orders, verifies the sum
of their costs, and proves optimality given those bindings and a valid
schedule. `OrderReplay.fewest` proves the minimum number of nonidentity
tables using the same bindings and plans. For other archives the
`minimum_nonidentity` field is null if this second result is unavailable.
With `--elide`, `OrderReplay.routes` names the owner of each site and
verifies the pointwise minimum. `distinct_bytes_with_routes` counts
the union of all witness coordinates, including these additional pairs.
All generated roots are checked by Lean, leanchecker and Nanoda. The
default run checks the supplied assignment in NumPy. With `--layouts`,
separate Lean and Nanoda proofs also check each panel's signed bytes,
permutation, movement and exact saturating-dot execution.

The Python reader reconstructs the witnesses and tables directly from
the exported theorem statements. It reopens the site matrices and
checks every required coordinate. In full layout mode it also matches
each panel's literals and order against the same ONNX data and schedule.
Identification of ONNX sites, file hashes, column coverage, table owners
and the connection between independent exports remain external checks.
No model weights need to be committed.
