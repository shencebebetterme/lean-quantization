# The released ORT CPU wheel on an AVX2 guest

[中文说明](DEPLOY.zh-CN.md) · [Scores](evidence/deploy/logits.csv) · [Decision changes](evidence/deploy/decisions.json) · [Build, CPU, model and proof hashes](evidence/deploy/capture.json)

**Running the standard signed model on Haswell-v2 changed 452 of 872
sentiment decisions relative to the U8 export on the same guest.** Of
these, 406 became incorrect and 46 became correct. The signed model
predicted negative for 867 of 872 rows, including 442 of the 444 positive
examples. Both standard models use the original two-class output, the
same scales and zero-point-adjusted weights. Neither loads a custom
operator.

| Graph | CPU | Correct | Predicted negative | Same-CPU control with identical logits |
|---|---|---:|---:|---|
| Signed `full.onnx` | QEMU Haswell-v2 | 427 | 867 | Direct saturating AVX2 |
| Unsigned `recode.onnx` | QEMU Haswell-v2 | 787 | 415 | Split activation AVX2 |
| Signed `full.onnx` | Native EPYC 9654 | 787 | 415 | Split activation AVX2 |
| Unsigned `recode.onnx` | Native EPYC 9654 | 787 | 415 | Split activation AVX2 |

The [native experiment](README.md) found 451 changes between explicit
kernels. On the guest, the same two [AVX2 controls](../avx2/kernel.cc)
exactly match the respective stock graphs across all 1,744 binary32 words.
Keep those controls on the CPU being tested. Across CPUs the two recoded
runs differ in 802 words and no winners. The two direct AVX2 runs differ
in 1,042 words and the winner for ID 216. Its native logits round to
(0.096954, 0.106789) and guest logits to (0.103899, 0.103267).
No cross-CPU equality of the floating pipeline is assumed.

## Reproduce

Follow the [main setup](README.md#reproduce-from-the-repository-root).
Replay needs only the pinned validation data, Python dependencies and
Lean. For fresh execution, prepare the exports with `run.py prepare` or
`run.py all`. Use an existing `qemu-x86_64` or the
[static Debian binary and hash](../mlas/README.md#reproduce).

```sh
python examples/distilbert/deploy.py replay
python examples/distilbert/deploy.py measure --jobs 2 --qemu qemu-x86_64
```

Each guest model runs in a separate process. The recorded wheel is
ORT 1.24.4, commit `2d924974ef`, with four intra-op threads, CPU only
and graph optimization off. QEMU 10.0.13 user mode runs the wheel under
`-cpu Haswell-v2`. The [CPU probe](../mlas/cpu.c) checks AVX2 and FMA with
AVX-512, VNNI and AMX absent. [The trace checker](../mlas/audit.py)
matches contiguous translated MLAS instructions in the ORT binary for
the [U8×S8 and U8×U8 kernels](https://github.com/microsoft/onnxruntime/blob/v1.24.4/onnxruntime/core/mlas/lib/x86_64/QgemmU8X8KernelAvx2.S).
The saturating fragment appears only for the signed standard graph.

The Lean proof checks the recorded logits, winners, paired counts and
exact score-column equalities. The guest runs, CPUID, execution paths and
translation fragments are observations. Translation logs alone give no
instruction counts. This emulation does not measure Haswell throughput.
