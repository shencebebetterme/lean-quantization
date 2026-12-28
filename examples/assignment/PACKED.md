# Complete weight matrices in Lean and Nanoda

[简体中文](PACKED.zh-CN.md) · [Movement problem and model revisions](ORDER.md)

[packed.py](packed.py) proves minimum movement or infeasibility directly
from **all signed bytes** of a group of ONNX MatMulInteger projections.
An activation group uses one gather for every projection reading the
same activation, zero point and K. The theorem quantifies over every
permutation of K, every U8 activation row and every U8 zero point.

All 256 activation groups from these four exports were independently
replayed. The statement reader recovered **819,462,144 signed bytes**
from 436 projections, including every output column. Of the 232
feasible groups, 13 require more moves than the elementary bound.

| Model | Groups | Projections | Signed bytes | Elementary bound | Proved result |
|---|---:|---:|---:|---:|---:|
| Qwen2.5-0.5B-Instruct | 96 | 168 | 357,826,560 | 658 | 665 moves |
| Qwen3-0.6B | 112 | 196 | 440,401,920 | 1,900 | 1,909 moves |
| all-MiniLM-L6-v2 VNNI | 24 | 36 | 10,616,832 | — | all infeasible |
| Xenova MiniLM | 24 | 36 | 10,616,832 | 0 | all identity |

Each total adds independent group minima. Free assignment to shared
orders is a separate [optimization problem](ORDER.md#free-assignment-of-orders).

| Model | ONNX group anchors | K × N per group | Bound → minimum per group |
|---|---|---|---|
| Qwen2.5 | 343, 736, 867 | 896 × 896 | 2 → 3 |
| Qwen2.5 | 1260 | 896 × 896 | 8 → 9 |
| Qwen2.5 | 1285, 3250 | 4864 × 896 | 2 → 3 |
| Qwen2.5 | 2583 (with 2587) | 896 × 9728 | 2 → 3 |
| Qwen3 | 97 (with 101) | 1024 × 6144 | 2 → 3 |
| Qwen3 | 155, 431 | 3072 × 1024 | 4 → 6 |
| Qwen3 | 413 | 2048 × 1024 | 2 → 3 |
| Qwen3 | 689 | 2048 × 1024 | 4 → 5 |
| Qwen3 | 1103 | 2048 × 1024 | 4 → 6 |

## Reproduce

Run from the repository root with Lean, lean4export and Nanoda installed as
in the [project instructions](../../README.md). Use the
[model revisions](ORDER.md#independent-checks) matching the hashes in the
archives. Only ONNX and NumPy are needed for the Python replay.

```sh
python3 -m pip install -r requirements-model.txt
A=examples/assignment
Q=/path/to/qwen05/onnx/model_int8.onnx
Q3=/path/to/Qwen3-0.6B-ONNX/onnx/model_int8.onnx
M=/path/to/mini/onnx/model_qint8_avx512_vnni.onnx
python3 "$A/check_packed.py" -v
python3 "$A/packed.py" "$Q" "$A/orders/qwen-activation.json" --anchors 1260
python3 "$A/packed.py" "$Q" "$A/orders/qwen-activation.json"
python3 "$A/packed.py" "$Q3" "$A/orders/qwen3-activation.json"
python3 "$A/packed.py" "$M" "$A/orders/mini-activation.json"
R=/path/to/minilm/onnx/model_int8.onnx
python3 "$A/packed.py" "$R" "$A/orders/reduced-activation.json" --all
python3 "$A/packed.py" "$Q" "$A/orders/qwen-activation.json" --all
python3 "$A/packed.py" "$Q3" "$A/orders/qwen3-activation.json" --all
```

The default selection replays strict optima and refutations. Use
`--anchors` for specific groups, identified by the first zero-based graph
index, or `--all` to include optima at the elementary bound. Only selected
groups have proof records. A full replay can take hours. Each group runs
in a fresh directory. `--jobs 4` allows four independent proofs in
parallel, with the larger groups first. The report keeps the archive
order. Start with the default of one worker and budget several GiB of
memory per worker on large groups. Add `--keep NEW_DIRECTORY` to retain the generated
Lean sources, exports and Nanoda configuration. **These artifacts contain
the model's weights.** Keep them local.

To compare against the exact inputs of the compiled checker, use the
same archive in both commands. For example, this checks all Qwen2.5
activation groups in the compiled verifier and replays node 1260 in the
two kernels.

```sh
examples/assignment/build_order.sh
python3 "$A/orders.py" "$Q" .work/qwen-plan.json \
  --certificates "$A/orders/qwen-activation.json" --artifacts .work/qwen-raw
python3 "$A/packed.py" "$Q" "$A/orders/qwen-activation.json" \
  --anchors 1260 --compare .work/qwen-raw
```

## What is checked

1. [OrderPacked.lean](../../Quantization/Pair/OrderPacked.lean) packs
   a signed byte b as b+128 in a ten-bit digit. Two biased digits sum to
   0 through 510. Adding 384 sets bit 9 exactly when the sum is at least
   128. Adding 127 leaves bit 9 clear exactly when the sum is at most 384.
   No carry can reach the next digit. `packed_safe` equates these two
   whole-row checks with safety at **every column** of the unpacked
   signed ByteArray.
2. [OrderGather.lean](../../Quantization/Pair/OrderGather.lean) proves
   that a temporary 15-bit lookup agrees with the sparse list of slot
   exceptions. Checking an inverse on the entire domain proves the
   resulting order is a permutation.
3. [OrderPackedDual.lean](../../Quantization/Pair/OrderPackedDual.lean)
   checks every selected pair and counts the initially unsafe pairs.
   At the elementary bound, `tight` uses the permutation lower bound
   directly. For strict groups, `verified` lifts the sparse vertex and
   odd-cut prices to a full dual. An expensive endpoint must either
   satisfy the bound against all unsupported rows or have no legal edge
   to any of them. The same argument with scale zero and a positive
   objective proves `Impossible`.
4. The generated `OrderReplay.checked` uses `decide +kernel`.
   `Strict` includes both the exact minimum and rejection of every
   order by the checker requiring equality with the elementary bound.
   For a feasible order, `OrderReplay.rewritten` proves the weight
   transformation and the exact saturating-dot recurrence for every
   activation, column, zero point and widening order.
5. The script runs `leanchecker`, exports these theorem roots and
   confirms their presence. [packed_export.py](packed_export.py)
   follows the **statement** back to its literal buffers and sparse
   moves. It rejects malformed chunks, unused high bits, nonzero padding,
   different weights and mismatched orders. Nanoda checks this same
   export with only the repository's permitted Lean axioms.

ONNX selection and concatenation, reading files, digest comparisons and
linking the literals to model initializers remain Python checks.
`--compare` additionally compares `original.s8` and, for feasible orders,
`rewritten.s8` byte for byte. Counts of individual risky columns
(`initial`) are diagnostics. A refutation proves impossibility without
needing a precise risk count. The result concerns the integer dot
recurrence. Graph serialization, floating-point rescaling, model quality
and machine-code execution require separate validation.
