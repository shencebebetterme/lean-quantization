# A signed-only export and the cost of exact repair

[中文说明](SIGNED.zh-CN.md) · [All logits](evidence/signed/logits.csv) · [Decision counts](evidence/signed/decisions.json) · [Weight counts, timings and hashes](evidence/signed/capture.json) · [Real tile](evidence/signed/tile.json)

Use [the U8 recode](README.md) when the target supports a correct
U8×U8 kernel. For a backend that needs signed weights, all seven exports
below keep the original per-channel scales and rely only on standard ONNX
operators. The pair checks assume adjacent indices (0,1), (2,3), and
so on along K. A backend that changes pairing must recheck its order.
**Four policies still change decisions.** They discard part of the
original weights to meet the safety condition.

## What the trade-off looks like

| ONNX export | Residuals kept | Extra MACs | File in MB | Correct / 872 | Changes vs exact | p50 ms / batch |
|---|---:|---:|---:|---:|---:|---:|
| U8 reference | n/a | 0% | 139.10 | 787 | 0 | 104.52 |
| `clip` | 0 | 0% | 139.10 | 789 | 20 | 109.26 |
| `large64` | 5,941 | 0.93% | 139.63 | 792 | 19 | 207.45 |
| `large32` | 46,862 | 3.29% | 140.91 | 788 | 17 | 268.52 |
| `ff1` | 116,724 | 5.55% | 142.05 | 784 | 19 | 363.33 |
| **`compact`** | 246,852 | 11.80% | 145.52 | 787 | 0 | 536.23 |
| **`wide`** | 246,852 | 33.44% | 154.07 | 787 | 0 | 279.08 |
| **`dense`** | 246,852 | 100% | 182.17 | 787 | 0 | 155.57 |

The three complete repairs recover all 1,744 score words. The same is
true of the custom AVX2 sparse and split controls at 173.82 and 237.73 ms.
The apparent improvement to 792 correct with `large64` hides seven lost
and twelve gained answers. This single validation set was used to explore
policies. It gives no held-out estimate of a selected policy's benefit.

The cost columns answer different engineering questions. `compact` adds
6.42 MB, while `dense` adds 43.07 MB. Dense was the **fastest exact
standard signed export** on this CPU. Compact executes fewer multiply-adds
but also gathers, transposes and dispatches batched products. Test the
actual deployment target before choosing.

MACs count the 38 learned integer projections, including zero padding in
the extra products, relative to 21,748,002,816 baseline MACs per batch.
The timing covers a full ORT CPU call, after three warm-up rounds,
with 109 batches of eight and models in randomized order within each
batch. The host was an AMD EPYC 9654 with affinity to cores 72–75, four
threads and optimization off. Timings exclude loading and tokenization.
The machine was shared. The [raw samples](evidence/signed/capture.json)
include the p95 latencies and paired ratios. No physical Haswell timing
is inferred from QEMU.

## Why the second product needs its own guard

For adjacent signed weights `b,c`, the [minimum L1 correction](../../Quantization/Pair/Scalar.lean)
is `d = b+c − clip(b+c, −128, 128)`. The base stores `b,c−d`. The
correction product stores `0,d` and uses the same activation zero point
as the base. `clip` discards d. `large64` and `large32` retain it when its
magnitude reaches the threshold. `ff1` retains all corrections in just
the six first feed-forward projections.

[compact.py](compact.py) groups output columns by 16 or 128, or by two
at the classifier. Each group gathers the activation positions for
nonzero correction rows. The graph flattens leading rows, stacks the
groups as a batched [MatMulInteger](https://onnx.ai/onnx/operators/onnx__MatMulInteger.html),
then restores the original shape before adding the result. `dense` uses
the uncompressed second matrix.

Removing zero rows can make formerly separated weights adjacent.
For width 16 the pass finds **32 unsafe new pairs of rows** across tiles.
It gives each row in such a pair its own zero partner. The real column
3,050 from [the single-pair study](BATCH.md) shows why this matters.
At node 236 the new adjacent K positions 699 and 703 have correction
weights 28 and 120. In the original side matrix they each had a zero
partner.

| Activation source | New uncentered pair | Correct dot | Unguarded compact dot | Guarded compact dot |
|---|---:|---:|---:|---:|
| ID 249, token 4 | 35,908 | 2,603 | −538 | 2,603 |
| ID 522, token 3 | 35,640 | −4,092 | −6,965 | −4,092 |

[tile.py](tile.py) slices the original 16 columns, repeats the two
captured rows eight times and checks all 512 output integers of the two
layouts. Both layouts agree on the native VNNI host. The stock ORT wheel
under QEMU Haswell-v2 reproduces the table. A filtered execution trace
matches entry to a block containing the U8×S8 AVX2 GEMM fragment.

### Checking every affected column

[gathers.py](gathers.py) sorts each tile's surviving K rows into their
original order and moves zero padding to the end. It checks the
nonzero indexed coefficients and produces [32 column certificates](evidence/signed/gathers.json).
For every affected column, Lean proves the guarded layout is exact for
every U8 row and zero point. It checks a counterexample to the unguarded
layout even though that layout has the same indexed coefficients.

On the widened reference trajectory, **17 of 32** columns have a
counterexample at a real non-padding position. The certificate uses the
first such position in validation ID and token order. For the remaining
15 it uses a synthetic row of 255s and zero point 0. Across all positions
there are 669,175 potential pair clips, of which 261,250 are outside
padding. This count holds the reference activations fixed. Earlier errors
can change later activations when the unguarded graph actually runs.
The Python scan identifies the set of columns and the counts. The
kernel checks the supplied layouts and witnesses. In the [full guest
run](DEPLOY.md) the unguarded graph changed 15 decisions.
The guarded graph recovered every reference score.

## Reproduce and verify

Use the [main environment](README.md#reproduce-from-the-repository-root).
Replay and offline tests need no model. For measurement, run
`run.py prepare` or `run.py all` first. `signed.py prepare` only exports
the graphs. `measure` includes export and keeps 12 ORT sessions in memory.
The default files are under `.work/distilbert/run/repair`.

```sh
python examples/distilbert/test_compact.py
python examples/distilbert/signed.py replay
python examples/distilbert/signed.py measure
python examples/distilbert/signed.py verify
python examples/distilbert/tile.py --qemu qemu-x86_64 --exec-trace
python examples/distilbert/gathers.py
```

For timing, set CPU affinity with `taskset -c` using four available
physical cores on one NUMA node. For the tile use a widening host and
[the tested QEMU build](DEPLOY.md). The optional entry trace needs GNU
grep. Omit both QEMU flags for a native-only run. Add `--nanoda` to the
proof commands for an independent kernel check.

- [Compact.lean](Compact.lean) proves equality for any U8 activation and
  zero point given a checked layout. The active indexed coefficients
  must form the same multiset, and the new signed pairs must pass the
  guard. The theorem covers arbitrary widened partial sums and the final
  signed 32-bit addition. If corrections are deliberately omitted,
  the absolute error of a single dot on the same input is bounded by
  255 times the sum of their magnitudes. This local bound cannot be
  propagated through the rest of the model without additional reasoning.
- The generated Lean tile proof checks the actual base and Gather layout
  of column 3,050, establishes its guarded equality for all inputs and
  recomputes both unguarded failures. The local file contains weights.
  [Logits.lean](Logits.lean) separately checks every captured winner and
  all reported equalities of complete score columns.
- `signed.py verify` regenerates the seven ONNX exports byte for byte,
  reconstructs the packed correction arrays, and [checks integer outputs](residual_audit.py)
  for batches 248–255 and 520–527. [Each of eight graphs](evidence/signed/integers.json)
  contributes 42,479,648 net output cells. All three complete repairs
  match the reference activation, zero-point and output fingerprints.
  For partial repairs we recompute the original dot on that graph's
  current activation, isolating the local error. Graph construction, indexing outside the proved columns,
  the runtime, traces, latency and floating-point evaluation remain
  empirical.
