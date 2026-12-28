# Count i16 saturation events from i32 outputs in one batch

[简体中文](README.zh-CN.md) · [Sharp bound](../../Quantization/Pair/Census.lean) · [Probe inputs](../../Quantization/Pair/CensusInput.lean) · [Observations](evidence/observations.json)

A real input row of zeros should produce a zero dot product. One **Helium**
projection returned **−97,182** instead. We can tell how many adjacent
pairs clipped, using just the signed i32 output of each probe. No
reference weights, labels or calibration corpus enter the decoder formula.

## Try the diagnostic

Run from the repository root on x86-64 Linux with Python 3.13. The
built-in fixture has 8 KiB of weights. It tests a sharp blind spot where
a genuine computation error disappears in the sum.

```sh
python -m pip install -r requirements-model.txt onnxruntime==1.24.4
python examples/census/run.py --output .work/probe
```

The script uses a new, private output directory. For an existing static
ONNX decoder, replace the fixture with a local export. Allow enough disk
for another copy of its projection weights plus intermediate i32 arrays.

```sh
python examples/census/run.py --model "$MODEL" --output .work/target --require-wide
```

* `--require-wide` exits 1 if a standard ONNX path disagrees with the
  wide prediction and matches pair saturation. A successful check exits
  0. Invalid inputs and results matching neither prediction exit 2.
* Add `--ort-extensions` for the supported Qwen3 export. The [supported
  layout](../deploy/README.md) includes external data. This diagnostic
  uses static, private S8 matrices with symmetric zero points or their
  U8+128 versions. K must be a multiple of 4 up to 16,384, N a multiple
  of 16. All MatMulInteger nodes must fit the profile.
* For the [QEMU control](../mlas/README.md), pass `--qemu /path/to/qemu-x86_64`.
  This runs the original ORT wheel under a Haswell-v2 CPU model.
  For all-signed graphs only, add `--library /path/to/kernel.so --dnnl`
  for [two optional controls](../qwen/README.md). These use the AVX2
  custom operator and an ISA-capped oneDNN implementation.
* `--certify` requests independent proof replay of the affected columns
  if a matching saturating run produced any. For a signed production graph
  that fails the check, try the [verified repairs](../deploy/README.md).
  Repeat the probe and the end-to-end workload on the intended backend.

## The measurement

| INT8 export | Projections | Columns | Affected columns | Pairs clipped | Max per column | Largest magnitude on a zero row |
|---|---:|---:|---:|---:|---:|---:|
| [Qwen2.5 0.5B](evidence/qwen.stock.bin) | 168 | 304,128 | 539 | 715 | 19 | 53,427 |
| [Qwen3 0.6B](evidence/q3.stock.bin) | 196 | 344,064 | 1,737 | 2,283 | 15 | 33,534 |
| [Helium 2B](evidence/he.stock.bin) | 169 | 693,120 | 187 | 526 | 59 | 97,182 |
| [Granite 2B](../deploy/README.md#model-sources) | 280 | 942,080 | 0 | 0 | 0 | 0 |
| Total | 813 | 2,283,392 | 2,463 | 3,524 | 59 | 97,182 |

[make.py](make.py) copies the original MatMulInteger node protos, actual
weight bytes, shapes and zero points into test graphs. The synthetic input
replaces the upstream network at the physical K order of each site. An
independent NumPy implementation computes predictions from the weights.
The worker checks every DQL output, scale and zero point before saving
the projections. [census_report.py](census_report.py) reads the i32 rows,
decodes counts independently of the weights, then compares both the
counts and the complete result files against the predictions.

On the four source graphs each path returned **16,894,976** i32 values.
Unmodified ORT 1.24.4 on a native EPYC 9654 matched the wide prediction
with both graph optimization settings. Under QEMU Haswell-v2 both settings
matched the saturating prediction. So did the direct AVX2 control and
813 oneDNN 3.15 calls with `ONEDNN_MAX_CPU_ISA=AVX2`. The [runtime
record](evidence/runtime.json) identifies the guest and plugin. The
[reports](evidence/observations.json) include all output digests and
oneDNN execution counts. The signed reordered and `auto` variants of
the three affected models passed on both ORT configurations on both CPUs.
All signed reorders passed the two additional AVX2 controls.

## Why −2 recovers a count

Use a floating-point input tensor containing only 0 and −255, with at
least one −255. [DynamicQuantizeLinear](https://onnx.ai/onnx/operators/onnx__DynamicQuantizeLinear.html)
gives scale 1 and zero point 255. The two byte values are 255 and 0.
Activate both lanes of each pair together. An active pair contributes
`255(b+c)` before narrowing. Every exact sum and every zero-point
correction is divisible by 255. Both signed endpoints **−32768** and
**32767** leave remainder 127. Multiplication by −2 sends 127 to 1
modulo 255. For a signed [MatMulInteger](https://onnx.ai/onnx/operators/onnx__MatMulInteger.html)
output `Y` under the adjacent-pair implementation, the result is

```text
number of clipped pairs mod 255 = (−2 × int64(Y)) mod 255
```

Use the least nonnegative remainder. The all-zero real row activates
every pair. [zero_complete](../../Quantization/Pair/Census.lean) proves
that if fewer than 255 pairs are unsafe in this column, a zero result
is equivalent to correctness for *all* U8 rows, with any fixed activation
zero point. [ORT documents the underlying saturation risk](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html).

The limit matters. Our first fixture column contains 127 pairs of (64,65)
and 128 pairs of (−64,−65), plus one padding pair. Their errors are
127 × (−128) and 128 × 127, cancelling exactly. At **255** clips, both
the all-zero output and its residue are zero. Activate at most 254 pairs
per row and sum the recovered tile counts instead. The first column's
tile outputs 32,768 and 127 decode to 254 and 1. The full probe needs
`2 + ceil(K/508)` rows including the anchor and the zero test. The
[tile theorem](../../Quantization/Pair/Census.lean) has no sparsity assumption.

The result assumes a fixed adjacent pairing, zero bias, exact compensation
and a visible i32 accumulator. A wider implementation can correctly
return zero even on weights that would be unsafe with narrower products.
Changing batch shape, packing, fusion or CPU dispatch may change which
kernel runs. See [ARC](../arc/README.md) for full-model decisions.

## Recheck the observations with no model downloads

The following replays 78,433 bytes of real observations and a 135-byte
boundary case. No Python packages are required.

```sh
lake --wfail build Quantization.Pair.CensusRecords
for key in fixture qwen.stock q3.stock he.stock; do
    python3 examples/census/proof.py "examples/census/evidence/$key.bin"
done
```

Each affected column records its node and column (u32 each), probe
length (u8), expected count (u16) and every probe response (i32), all
little-endian. The [proof](../../Quantization/Pair/CensusRecords.lean)
checks both residues and the sum of the tiled responses. It derives
column counts, the maximum absolute zero-row value and total clips.
[proof.py](proof.py) reads the theorem actually exported to Nanoda and
recovers the input bytes and all five totals. [Recorded results](evidence/proofs.json)
also identify each generated Lean file.

The proof covers every retained column. Source identities, the run,
completeness of extraction and equality at the other columns are checked
by the external harness. The data contain no model weights. For sources,
revisions and attribution see [the decoder manifest](../deploy/README.md#model-sources)
and [Qwen2.5](../qwen/README.md).
