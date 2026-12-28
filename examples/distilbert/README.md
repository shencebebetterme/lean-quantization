# DistilBERT on SST-2, from an FP32 model to a checked ONNX export

[中文说明](README.zh-CN.md) · [All logits](evidence/logits.csv) · [Paired comparisons](evidence/decisions.json) · [Graph and proof fingerprints](evidence/capture.json) · [Projection-by-projection study](LAYERS.md)

**One change to the integer dot kernel changed 451 of 872 sentiment decisions.**
Of those, 405 became wrong and 46 became right. The same signed weights,
activation quantizers and learned classifier ran through two CPU paths.
The direct AVX2 path predicted negative for 866 sentences, including 441
of the 444 positive examples. A standard U8 export recovered every
bit of the VNNI logits in the controlled native experiment.

[The stock ORT wheel on a Haswell-v2 guest](DEPLOY.md) changes **458**
winners between the original and recoded graphs with default optimization.
With optimization off, it changes **452**. Each graph then matches its
respective guest control bit for bit.

## What ran

We used the [fine-tuned English classifier](https://huggingface.co/distilbert/distilbert-base-uncased-finetuned-sst-2-english/tree/714eb0fa89d2f80546fda750413ed43d93601a13/onnx)
and the [complete GLUE SST-2 validation split](https://huggingface.co/datasets/nyu-mll/glue/tree/bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c/sst2).
[The pins](assets.json) cover the model, tokenizer, class order and dataset.
There is no retraining, synthetic head or calibration set. Validation ID
order gives 109 batches of eight. Right padding to 64 tokens includes both
special tokens. The longest example has 55 tokens, with no truncation.

ONNX Runtime 1.24.4 CPU ran on an AMD EPYC 9654 with four intra-op threads,
graph optimizations off. The two oneDNN rows used the same [ORT operator](../avx2/kernel.cc)
and [oneDNN 3.15 wrapper](../onednn/kernel.hpp), changing the ISA cap in
separate processes. The logs confirm all 4,142 matmuls per path, including
the two learned classification projections. This is a controlled test of
a [documented saturation risk](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html#data-type-selection).
It does not predict the behavior of every AVX2 implementation.

| Path | Correct | Accuracy | Flips vs FP32 | Flips vs VNNI | Max logit error vs FP32 |
|---|---:|---:|---:|---:|---:|
| Original FP32 | 794 | 91.06% | 0 | 19 | 0 |
| Full INT8, oneDNN AVX512_CORE_VNNI | 787 | 90.25% | 19 | 0 | 2.5540 |
| Full INT8, stock ORT on this host | 787 | 90.25% | 19 | 0 | 2.5540 |
| Full INT8, oneDNN AVX2 | 428 | 49.08% | 458 | 451 | 4.7867 |
| Full INT8, explicit AVX2 pair kernel | 428 | 49.08% | 458 | 451 | 4.7867 |
| Same weights recoded to U8, stock ORT | 787 | 90.25% | 19 | 0 | 2.5540 |
| Same weights, split U8 activation on AVX2 | 787 | 90.25% | 19 | 0 | 2.5540 |
| Reduced range, stock ORT or explicit AVX2 | 785 | 90.02% | 15 | 20 | 2.4890 |

All 1,744 binary32 words agree within each of the following groups.

- Full INT8 on VNNI, stock ORT, the U8 recode and the AVX2 split.
- oneDNN AVX2 and the explicit saturating AVX2 kernel.
- The two reduced-range runs.

**The deployment artifact is `recode.onnx`.** It uses the standard ONNX
domain with the original two output columns. Its weight bytes and zero
points both increase by 128. It preserves the original quantization scales.
The backend must implement U8×U8 without pair saturation. Keep `full-raw.onnx`
and other custom-domain files as diagnostic controls.

[Signed-weight exports](SIGNED.md) cover targets that need U8×S8. All
three complete repairs preserve every logit. A smaller signed graph can
be slower on CPU. The measurements include storage, extra multiply-adds
and paired latency samples.

## Reproduce from the repository root

The fast replay fetches only the 72,819-byte Parquet validation split.
It checks all 26 recorded runs and 58 paired comparisons. It needs no
AVX2, oneDNN or model weights. Use Python 3.13 and the pinned Lean toolchain.

```sh
python3.13 -m venv .work/sst-env
source .work/sst-env/bin/activate
python -m pip install --only-binary=:all: -r examples/distilbert/requirements.txt
# Main experiment only
python examples/distilbert/run.py replay
# Local tests, six score tables and the one-word intervention
examples/distilbert/check.sh
```

For a fresh export, use x86-64 Linux with AVX2, a C++17 compiler and
objdump. Allow several GB under `.work/distilbert`. Keep this directory
local because the exported models and weight proofs contain weight data.

```sh
python examples/distilbert/run.py all
```

This includes 24 full evaluations. To reproduce both oneDNN rows as
well, use the [pinned CPU-only build](../onednn/build.sh) on a host
with AVX-512 VNNI and run the following.

```sh
JOBS=4 examples/onednn/build.sh
python examples/distilbert/run.py all --onednn-prefix .work/onednn-3.15/install
```

`fetch`, `prepare`, `recode` and `measure` run the stages separately.
`prepare` accepts `--onednn-prefix`. Use `--cache DIR`, `--offline` and
`--out DIR` to reuse inputs or separate runs. A later `recode` invocation
checks any existing certificate against both graphs. Replay a new run with
`replay --evidence DIR/evidence`. The default output is
`.work/distilbert/run`. Add `--nanoda` for leanchecker and an independent
kernel when `leanexport` and `nanoda_bin` are on the Lake path.

## Why this case is sensitive

[graphs.py](graphs.py) preprocesses symbolic ranks with automatic shape
merging and optimization disabled. ORT's `quantize_dynamic` uses QInt8,
per-channel weights and constant-B MatMul only. ORT converts both Gemm
layers to MatMul plus bias. This gives 36 encoder projections and two
learned head projections, with 26 dynamic activation quantizers. Attention
products with two runtime inputs stay floating. The shared AVX2 tile
needs 16 output columns, so the diagnostic graphs add 14 zero columns to
the final weight matrix and crop before scaling. The original, reduced
and recoded standard graphs all retain width two. Counts exclude padding.

Adjacent signed weights `b,c` can overflow a signed 16-bit pair sum on
some unsigned activation if and only if `abs(b+c) > 128`.
[The guard](../avx2/GUARD.md) found 246,852 such pairs among 21,529,344,
spread over 39,898 of 42,242 output columns. The reduced-range export
used weights in [−64,64], giving zero such pairs. Its scale change still
changed 20 winners relative to full INT8. The guard counts possible
overflow under freely chosen activations. It is not an event counter.

Two controls localize the loss. Direct AVX2 in the last two projections
alone changed 1,742 logit words and zero decisions. Direct AVX2 in the
encoder alone changed 450 decisions. All other projections in each control
used the low-seven-bit/high-bit repair. These effects need not add.

## Fix the batch context before claiming an equivalence

[DynamicQuantizeLinear](https://onnx.ai/onnx/operators/onnx__DynamicQuantizeLinear.html)
uses a single scale and zero point for its input tensor. A sentence can
share the range with different neighbors. All outputs below are restored
to validation ID order, with every row evaluated exactly once per run.

| Schedule | Recode correct | Recode flips vs ordered | Direct AVX2 flips vs matched recode |
|---|---:|---:|---:|
| Ordered eights | 787 | 0 | 451 |
| Reverse within each eight | 787 | 0 | 451 |
| Shuffle with NumPy seed 42, then batch by eight | 790 | 19 | 455 |
| Single sentences | 789 | 16 | 456 |

FP32 was byte-identical across these schedules. Within-batch reversal
preserved every output byte for all four measured paths. Independently,
enabling all ORT graph optimizations changed six recoded winners, three
in each correctness direction, with unchanged accuracy. Optimized signed
and recoded logits matched each other on this host. These are measurements
at fixed settings. They do not identify the first responsible float operation.

[A one-word intervention](THRESHOLD.md) isolates a separate effect
with the same optimized U8 graph on two CPUs. Moving one activation in
ID 255 to the adjacent binary32 value changes ID 249's class. Rounding
the exact rational quotient directly to an integer misses this boundary.

[A controlled batch swap](BATCH.md) changes only ID 527's prediction.
The same sentence also flips when a diagnostic graph saturates one pair
in ID 522. The study traces shared scales and checks both observed dots
and recorded decisions.

## What the kernel checks

1. [LinearRecode.checked](../../docs/Linear.md#audit-an-s8-to-u8-graph-rewrite)
   checks **43,058,688 weights and 42,242 zero points** at all 38 sites.
   It links each stored byte to the recoded byte and proves equal centered
   integer products with safe widened accumulation for every legal input.
   The graph comparison separately checks other fields and unchanged links.
2. [Logits.lean](Logits.lean) takes the stored negative/positive score
   words and the labels. It checks finiteness, first-index ArgMax, every
   confusion matrix, paired correct counts, changes, losses, gains and
   all reported equalities of complete score columns. Signed zeros tie.
   The proof compares all rows in parallel, using one 32-bit digit per
   example. A reduction modulo 2³²−1 counts the indicators without carry.
   [proof.py](proof.py) emits fresh literal inputs for `SST2.Capture.checked`.
   Each [CSV](evidence/logits.csv) cell holds two hexadecimal binary32 words
   in class order. IDs and hashes guard the file-to-literal conversion.

The first proof stops at integer reductions. The second starts at recorded
outputs. Acquisition, parsing, inference, graph rewrites, dispatch traces,
the provenance of the labels and logits, and the floating-point pipeline
between those boundaries remain empirical. The NumPy error statistics are
recomputed during replay. No model parameters or example text are included.
