# Automatic zero-row and signed-pair corrections in Qwen2.5

[简体中文](GUARD.zh-CN.md) · [Original-layout single edits](DIRECT.md) · [ARC protocol](ARC.md)

Can a graph detect these errors without a prompt-specific correction?
We tested three standard ONNX edits at layer 3's MLP down projection on
the fixed 32 ARC prompts. Each uses model inputs alone, keeps the
original channel order and leaves the other 167 signed projections
untouched. No edit reads a label, prompt ID, token position or external
adjustment tensor.

The most selective rule restored **347 centered zero rows**. It gave
the same answer on 31 of the 32 questions, choosing A each time. The
full correction restored **1,970 integers**. Every final vocabulary
byte then agreed with an independent graph swapping channels 2247 and
2248 in that projection.

## Recheck all four integer matrices offline

With Python and the pinned Lean toolchain, from the repository root run

```bash
python3 examples/mlas/guard_proof.py
```

No model, NumPy, ORT or QEMU is needed. The [bundle](guard/manifest.json)
contains 9,737,728 activation bytes, the zero point at each position,
the original integer matrix and all three edited matrices. Each matrix
has **2,002 × 896** entries. It also contains both 151,936-word FP32
vocabulary rows for the example below and paired scores for all 32
questions. [GuardTrace.lean](GuardTrace.lean) checks every row and column.

| Rule | Applies to | Changed integers | Uncorrected errors |
|---|---|---:|---:|
| Original | No edit | 0 | 1,970 |
| `row` | All 4,864 codes equal their zero point | 347 | 1,623 |
| `pair` | Both codes of the one unsafe pair equal their zero point | 1,961 | 9 |
| `exact` | The uncentered pair sum clips | 1,970 | 0 |

The last column concerns only the targeted projection. All observed
changes were in column 62. In **1,614** additional rows the two codes
at the unsafe pair were centered zeros but some other code was nonzero.

## What each rule does

- **Whole-row guard.** `Equal`, `Cast`, `ReduceMin`, `Cast` and `Where`
  detect an activation row equal to the activation zero point and
  replace the entire integer output row with zeros. Its exact centered
  products are zero for every weight column. This preserves an already
  correct unbiased integer projection. On the native AVX-512 VNNI host,
  the edited graph preserved all 4,861,952 vocabulary words.
- **Centered-pair guard.** For the pair starting at channel 2246,
  let `x, y` denote its two unsigned codes and `z` the activation zero
  point. When `x = y = z`, add `min(0, 32768 − 134z)` at column 62.
  This rule can act even when other activations have nonzero values.
- **Full pair correction.** Add `min(0, 32768 − 7x − 127y)` to column
  62. The two signed weights are −7 and −127. This handles every input
  row under the signed adjacent-pair saturation model.

**Backend condition.** The last two edits specifically undo saturation.
Applying them to a widening kernel such as VNNI can introduce an error.
The standalone [ONNX emitter](row_guard.py) exposes only the whole-row
guard on its command line. The diagnostic driver uses the other edits
on the Haswell-v2 guest and a controlled saturating AVX2 path.

[OnePair.lean](OnePair.lean) verifies that this is the only unsafe
weight pair and column and checks the minimum two-channel permutation.
`Guard.row` proves preservation on exact inputs and either unchanged
or zero error for arbitrary measured values. `Guard.repair` proves the
two gated outcomes and the int32 addition bound. `Guard.correct` proves
the complete correction agrees with the centered reference for all
activation bytes and all orders of widened accumulation. The graph
reader and ORT dispatch remain part of the empirical test.

## Nine remaining integers changed five answers

On the unmodified ORT 1.24.4 CPU provider in QEMU Haswell-v2,
these are the sample counts and choice distributions. Each input has
four choices. The two hit counts are Challenge + Easy, each out of 16.
Changes, gains and losses compare consecutive rows.

| Rule | Hits | A / B / C / D | Changed choices | Gained | Lost |
|---|---:|---|---:|---:|---:|
| Original | 1 + 4 | 12 / 8 / 8 / 4 | — | — | — |
| `row` | 3 + 4 | 31 / 1 / 0 / 0 | 19 | 6 | 4 |
| `pair` | 5 + 9 | 8 / 14 / 7 / 3 | 23 | 11 | 4 |
| `exact` | 4 + 9 | 7 / 14 / 8 / 3 | 5 | 1 | 2 |

Between `pair` and `exact`, [the location theorem](GuardTrace.lean)
puts one changed integer in each of nine prompts and none in the other
23. Six unrestricted winners and five four-choice answers changed.
The table uses zero-based positions in the combined test prefix.

| Sample | Position | Old → new integer | Answer | Gold |
|---:|---:|---:|:---:|:---:|
| 2 | 43 | 1,253 → 246 | C → C | C |
| 8 | 92 | 1,260 → 380 | C → C | B |
| 10 | 57 | 1,131 → 258 | D → C | B |
| 11 | 45 | 1,265 → 258 | A → A | A |
| 12 | 32 | 1,263 → 256 | C → D | C |
| 16 | 11 | 1,245 → 238 | A → C | A |
| **17** | **15** | **1,125 → 252** | **A → B** | **B** |
| 21 | 17 | 1,257 → 250 | B → A | C |
| 26 | 13 | 1,259 → 252 | B → B | B |

Sample 17 is ARC-Easy row 1, `Mercury_7081673`. In a 43-token prompt,
one of 38,528 integers changed. Here `z = 252` and the two codes are
252 and 251. Their uncentered dot is −33,641 and the residual is +873.
A single nonzero centered activation in that pair defeats the second
guard. The unrestricted winner changed from A (362) to B (425). The
four-choice winner followed the same transition. Lean checks both
outcomes for independent perturbations of up to **±1/4 on each score**
in exact units of 2⁻¹⁴⁹.

The native [PairRaw control](../avx2/kernel.cc) matched every activation,
zero point and measured int32 word on the guest. The surrounding
floating-point computation was native. The four hit counts were
7, 5, 13 and 11 out of 32. Treat these as paired diagnostics, with no
estimate of accuracy on the complete splits. Better integer agreement
can change individual answers in either direction.

## Reproduce

After the [ARC setup](ARC.md#reproduce) for Qwen2.5, run

```bash
"$PY" examples/mlas/arc.py --family qwen25 --cache "$CACHE" --output "$QOUT" \
  --qemu "$QEMU" --guards --jobs 3 --custom --library "$QOUT/kernel.so"
```

This includes the adjacent swap. Use `--guest-only` and omit
`--custom --library "$QOUT/kernel.so"` for standard ORT alone.
Use `--resume` after interruption or `--replay` on completed captures.
The graphs use opset 14, disabled graph optimization and four intra-op
threads. Temporary files include up to nine copies of a 489 MiB model.
Each standard graph is also run with diagnostic outputs. Every final
vocabulary word must agree with the corresponding undisturbed run.
The [driver](guard_run.py) compares all measured tensors with the
archive, checks the actual weight matrix in Lean and verifies the
captured vocabulary rows and selected scores.

With the model available, `--guards` also recomputes all 1,793,792
integer cells of this projection in Lean from the signed weight bytes,
the 2,002 activation rows and their zero points. It checks both raw and
fully corrected values, including columns without any observed defect.
Only 5,487 of 9,737,728 activation codes differ from their zero point.
`Full.sparse` proves that omitting the other terms preserves the dense
dot product. `Full.all_outputs` relates both matrices to every allowed
accumulation order. The archive alone omits the model weights and
therefore supports only the separate trace and score checks below.

To emit only the standard whole-row graph to a new file, run

```bash
"$PY" examples/mlas/row_guard.py "$CACHE/qwen05/onnx/model_int8.onnx" "$QOUT/zero-row.onnx"
```

For separate proof replay and negative tests, run

```bash
python3 examples/mlas/guard_proof.py --proof
python3 examples/mlas/test_guard.py
"$PY" examples/mlas/test_guard_graph.py
```

The first command also replays 192 paired four-choice records using
[the ARC checker](../arc/prove.py), `leanchecker`, `leanexport` and
`nanoda_bin`. Each environment has 32 records for original → row,
32 for row → pair and 32 for pair → exact. Each 44-byte record follows
[the ARC format](ARC.md). [check_proof.py](check_proof.py) independently
replays the arithmetic and capture theorems.

The input archive stores activation bytes, repeated uint8 zero points
and the original int32 outputs. The delta archive stores each edited
matrix XOR the original bytes in row, pair, exact order. All arrays
are row-major and little-endian. The manifest pins the decompressed
bytes. Tokenization, graph construction, the emulated instructions and
the floating-point path to the scores are observed, outside the formal
semantics. See [ARC attribution](ARC.md#attribution) for the derived
tensors and scores distributed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
