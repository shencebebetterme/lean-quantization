# The released ORT CPU wheel on an AVX2 guest

[中文说明](DEPLOY.zh-CN.md) · [Scores](evidence/deploy/logits.csv) · [Decision changes](evidence/deploy/decisions.json) · [Build, CPU, model and proof hashes](evidence/deploy/capture.json)

**With ORT's default graph optimization, the standard signed model changed
458 of 872 decisions relative to the U8 export on the same Haswell-v2
guest.** Of these, 408 became incorrect and 50 became correct. Both graphs
retain the two-class head, scales and centered weights. Neither loads a
custom operator. The [U8 recode](README.md) removes the signed pair hazard.

| CPU | ORT graph optimization | U8 correct | S8 correct | S8 predicted negative | Changed winners |
|---|---|---:|---:|---:|---:|
| QEMU Haswell-v2 | Default, all | 786 | 428 | 868 | 458 |
| QEMU Haswell-v2 | Disabled | 787 | 427 | 867 | 452 |
| Native EPYC 9654 | Default, all | 787 | 787 | 413 | 0 |
| Native EPYC 9654 | Disabled | 787 | 787 | 415 | 0 |

## Separate the comparisons

- **Same guest, optimization off.** `full.onnx` lost 406 and gained 46
  correct predictions relative to `recode.onnx`. The original and recoded
  graphs match the direct and split [AVX2 controls](../avx2/kernel.cc)
  respectively across all 1,744 binary32 words. On this configuration the
  signed graph predicts negative for 442 of 444 positive examples.
- **Same graph, different CPU.** With optimization off, the two U8 runs
  differ in 802 words and no winners. The two direct AVX2 runs differ
  in 1,042 words and the winner for ID 216. This explains why the
  [native comparison](README.md) between explicit kernels has 451 changes.
- **Same guest, different optimization.** Enabling all graph optimizations
  changes seven winners for each graph. For U8, comparing the optimized
  guest and native runs gives 747 different words and one changed winner,
  [ID 249](THRESHOLD.md). Keep the test batch, CPU and optimization level
  together with the output.

## A second failure after packing

[The signed compact export](SIGNED.md) recovered all 1,744 U8 reference
words on both CPUs with optimization off. Each comparison uses the
reference on that CPU. A diagnostic graph keeps the same indexed
coefficients, operators and tensor shapes. It moves residual rows and
their Gather indices together, returning the indices to ascending K
order with zero padding at the end. That creates 32 unsafe column pairs.

On the VNNI host the reordered graph still matches every score. On the
guest it changes **15 predictions**, with 6 lost and 9 gained.
It scores 790 correct against 787 for the guarded graph even as every
one of the 1,744 score words changes. Accuracy alone would miss the
regression in numerical equivalence. The diagnostic graph only exists
in a temporary directory. Keep the zero partners in `repair/compact.onnx`
even if a wider host sees no numerical difference.

## Reproduce

Follow the [main setup](README.md#reproduce-from-the-repository-root).
Replay needs the pinned validation data, Python dependencies and Lean.
For fresh execution use a local `qemu-x86_64` or the
[static Debian binary and hash](../mlas/README.md#reproduce).

```sh
python examples/distilbert/deploy.py replay
python examples/distilbert/run.py prepare
python examples/distilbert/signed.py prepare
python examples/distilbert/deploy.py sample --jobs 2 --qemu qemu-x86_64
python examples/distilbert/deploy.py measure --extended --jobs 2 --qemu qemu-x86_64
```

`sample` checks the recorded proofs and re-executes the six standard
graph configurations on two complete guest batches, IDs 248–255 and
520–527. It checks every one of the 192 score words. For a full run,
`measure --extended` covers all 872 rows on both CPUs. Omit `--extended`
for just the original two graphs and two controls with optimization off.
The published archive combines separate measurements of the baseline
and additional variants after comparing inputs, model bytes, CPU features
and runtime binaries. Each guest configuration uses an isolated process.

The recorded ORT 1.24.4 wheel, commit `2d924974ef`, uses the CPU provider
and four intra-op threads. QEMU 10.0.13 user mode runs the wheel under
`-cpu Haswell-v2`. The [CPU probe](../mlas/cpu.c) checks AVX2 and FMA with
AVX-512, VNNI and AMX absent. [The trace checker](../mlas/audit.py)
matches contiguous translated MLAS instructions for the
[U8×S8 and U8×U8 kernels](https://github.com/microsoft/onnxruntime/blob/v1.24.4/onnxruntime/core/mlas/lib/x86_64/QgemmU8X8KernelAvx2.S).
The signed standard graphs produced the U8×S8 fragment and the recoded
graphs the U8×U8 fragment.

Lean checks recorded logits, winners, paired classification counts and
exact score-column equalities. NumPy computes logit differences. The
executions, CPUID and translated fragments are observations. Translation
logs alone give no dynamic instruction counts. Emulation times do not
measure physical Haswell throughput.
