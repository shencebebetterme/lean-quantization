# When one code changes the winning index

Consider a classifier with two integer scores and a common positive output scale. Quantize `[1, 2]` at a ratio of 1/2 with zero offsets, then choose the first occurrence of the largest code.

| Path | Quantized scores | Winning index |
|---|---|---:|
| ONNX `DequantizeLinear → QuantizeLinear → ArgMax` | `[0, 1]` | 1 |
| TOSA `RESCALE → ARGMAX` with single rounding | `[1, 1]` | 0 |
| TOSA with [low-bit correction](../../Quantization/MaskPlan.lean) | `[0, 1]` | 1 |

[ONNX ArgMax](https://onnx.ai/onnx/operators/onnx__ArgMax.html#argmax-13) with `select_last_index=0` and [TOSA 1.0.2 §2.3.1](https://www.mlplatform.org/tosa/tosa_spec_1_0_2.html) both prefer the earlier index on ties. The first component rounds differently, creating a tie on just one path.

## Check your own rows

Pass the **input codes** just before DQ → Q, as one nonempty JSON array of signed byte integers per line. All classes share a profile. Rows may have different lengths.

```sh
lake build
printf '[1,2]\n[2,3,7]\n' | .lake/build/bin/qaudit argmax 1073741824 31 0 0
```

| Row | ONNX | TOSA | Corrected | Changed scores | Winner changed | Robust |
|---:|---:|---:|---:|---:|---|---|
| 0 | 1 | 0 | 1 | 1 | true | false |
| 1 | 2 | 2 | 2 | 0 | false | true |

Each JSON output row gives zero-based indices, `class_count`, `mismatching_codes`, `winner_changed` and `robust`. Status 1 means at least one winner changed. Status 0 means all winners in the input stream matched, even if individual scores differ. Empty input or any malformed row returns 2. Check the exit status before accepting a stream because rows are emitted immediately.

[`audit_spec`](../../Quantization/Decisions.lean) ties the linear scan to the first-maximum specification and proves the meaning of `robust`. A robust row keeps its winner under every independent 0/+1 perturbation. A false value allows some such perturbation, which can be impossible under the actual rounding rule. For example, `[0, 0]` is non-robust but both graphs choose index 0. The [regression test](../../tests/decisions.py) compares against exact fractions and all perturbations of short rows and also exercises a row of 65,536 classes.

## Reproduce every change

Run from the repository root. The first command after the build needs only Lean.

```sh
lake build
lake env lean --run examples/argmax/Rows.lean
# Optional backends, in a Linux x86-64 CPython 3.13 environment
python -m pip install --only-binary=:all: -r requirements-backends.txt
python examples/argmax/check.py --output "$(mktemp -d)/graphs"
```

The [test](check.py) builds an ONNX opset 23 graph and two TOSA 1.0.2 graphs with shape `[256, 256, 2]`. Each row contains the signed bytes `[a, b]` at position `[a + 128, b + 128]`. The ONNX graph executes in ONNX Runtime. Both TOSA graphs pass strict PRO-INT validation and execute in the Arm reference model. ONNX returns int64 indices and TOSA returns int32. We promote the latter to int64 for the comparison. The output folder contains `source.onnx`, both TOSA FlatBuffers, their MLIR and `changed.csv`.

Among **65,536 ordered pairs**, **191** winning indices change in the direct graph and **0** change in the corrected graph. We compare the exact list of differing rows and all three indices with Lean, so a matching count alone cannot pass the test. Exhaustive input counts do not estimate accuracy on any model or dataset.

## Proof

The [Lean module](../../Quantization/ArgMax.lean) proves the scan's first-index specification. For a nonempty row of any length, suppose each lowered score independently stays the same or increases by one, as justified by [`Params.error`](../../Quantization/Rescale.lean). Then

- `changes_iff` says the original winner must stay unchanged in score while an earlier competitor one below it or a later competitor tied with it gains one.
- `robust_iff` gives a necessary and sufficient condition for surviving **all** such perturbations. The winning margin must be at least two over each earlier index and at least one over each later index.
- `repair_preserves` proves that the corrected arithmetic preserves the first maximum for every row of legal channel parameters.

For the half-scale example `half_flip_iff` characterizes the three disjoint families, using nonnegative residues even for negative inputs.

| `a mod 4` | `b` | Index change | Pair count |
|---:|---|---|---:|
| 0 | `a + 1` | 0 → 1 | 64 |
| 1 | `a + 1` | 1 → 0 | 64 |
| 3 | `a + 2` | 0 → 1 | 63 |

For residue 3 the starting value 127 would need `b = 129`. `mem_changedPairs`, `changedPairs_nodup` and `changedPairs_count` together prove exact membership, uniqueness and cardinality. The graph builders, validators, readers and execution engines are tested separately. The theorem compares integer codes. Ranking reconstructed real scores with unequal channel scales is a different operation.
