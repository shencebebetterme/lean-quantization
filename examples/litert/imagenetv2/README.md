# ImageNetV2 · MobileNetV2 on LiteRT and IREE

[简体中文](README.zh-CN.md) · [Single-image interventions and model proof](../README.md)

Reproduce the same labeled examples on the unmodified [Coral integer MobileNetV2](../NOTICE.md) and four alternative lowerings of its 64-operator learned body. Every execution uses the original LiteRT input conversion and the original reshape, softmax and unsigned output conversion. ImageNetV2 photos, trained weights and compiled programs stay out of the repository.

## Capture

Use Linux x86-64 and CPython 3.13. From the repository root, the commands below run a 12-image smoke test. The pinned dependencies are shared with the [single-image audit](../requirements.txt). The archive is verified in full even for a smoke test.

```sh
python3.13 -m venv /tmp/litert-venv
. /tmp/litert-venv/bin/activate
cd examples/litert/imagenetv2
python -m pip install --only-binary=:all: --require-hashes -r ../requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python capture.py --split matched --limit 12 --workers 3 --export /tmp/iv2-smoke
```

Omit `--limit` for all 10,000 examples per split. Select `matched`, `threshold`, `top` or `all`. The default is `matched`. Supply a fresh directory to `--export`. A full run with `--split all` needs about 3.76 GB of downloads. The default cache is `$XDG_CACHE_HOME/lean-quantization/coral` or `~/.cache/lean-quantization/coral`. Use `--cache DIR` to change it and `--offline` to require a populated cache. The export contains trained weights in TOSA, MLIR and VMFB files. Keep it local.

### Deployment variants

| Name | Body |
|---|---|
| `source` | Unmodified 68-operator flatbuffer in LiteRT 2.5.0, BUILTIN_REF |
| `first` | Deliberate single rounding in the first convolution, corrected downstream |
| `single` | Deliberate single rounding throughout |
| `double` | TOSA DOUBLE_ROUND where a second rounding is required |
| `portable` | Equivalent staged PRO-INT operations without the double-round extension |

The [adapter](../lowering.py) emits TOSA 1.0.2. Arm tools validate each program before IREE 3.15.0 compiles it to generic x86-64 LLVM CPU code. For each variant, a 64-output build exposes all activations. An independently compiled logits-only build runs on the same input. The two builds must agree on logits and final scores. For the first example of every split the Arm TOSA reference, IREE command line and IREE Python runtime must also agree. All other rows use the local-sync runtime. The corrected variants must reproduce all 64 LiteRT tensors. The first-layer intervention must reproduce the untouched LiteRT suffix after that layer. The two single-round substitutions are controlled experiments in this adapter.

### ImageNetV2 protocol and rights

[Recht et al.](https://proceedings.mlr.press/v97/recht19a.html) collected [three test sets](https://github.com/modestyachts/ImageNetV2#imagenetv2) by different annotation-frequency rules. [The authors' archives](https://huggingface.co/datasets/vaishaal/ImageNetV2/tree/d626240be2538720e83103a0e1178d24aca8b12c) are pinned at revision `d626240be2538720e83103a0e1178d24aca8b12c`. See [corpus.py](corpus.py) for file sizes and SHA-256 digests. [The upstream license note](https://github.com/modestyachts/ImageNetV2#license) excludes Flickr photographs from the code license. Use the data subject to the applicable terms and individual image rights. This experiment downloads the archives for local evaluation and publishes no images from them.

Each split must have exactly ten JPEG members in each of 1,000 numeric class directories. The [ImageNet2012-compatible labels](https://www.tensorflow.org/datasets/catalog/imagenet_v2) are zero-based. Add one to the numeric directory to account for output 0, background. Sort the filenames inside each class, then iterate by within-class ordinal followed by numeric class. Each successive block of 1,000 rows visits every label once. The smoke-test prefix has no accuracy interpretation. Convert each image to RGB in Pillow 13.0.0 and use `ImageOps.fit` with a centered square crop and bicubic resizing to 224 × 224, as in the [single-image experiment](../network.py). This is one specified preprocessing protocol. The three sets can overlap and must be reported separately.

## An optimized CPU target

A separate experiment tests whether the translation can match **optimized LiteRT builtins on x86-64**. From this directory run `python cpu.py --split matched --limit 64 --workers 3 --export /tmp/iv2-cpu`. It uses the same cache. The reference, optimized and default interpreters each run the untouched model. The default path used XNNPACK here. A separate instrumented copy exposes intermediate results for that path and must reproduce its final scores. An independently instantiated suffix checks the original postprocessing. Switching between reference and optimized postprocessing on identical logits is measured separately.

The proposed CPU contract uses upward rounding at the second stage of regular convolutions, an uncentered 7×7 sum with separately rounded bias, and signed reference rounding on residuals. The specialized [int8 mean implementation](https://github.com/google-ai-edge/LiteRT/blob/v2.5.0/tflite/kernels/internal/optimized/integer_ops/mean.h) motivates the averaging rule. Two alternatives use the extension or staged PRO-INT operations for the remaining signed rounding. The script requires byte equality between the optimized builtins and both IREE translations at every observed body tensor, on the independent logits-only builds and after optimized postprocessing.

This is a test of a specific wheel and host dispatch path. Kernel selection can differ on another CPU. The [LiteRT quantization specification](https://ai.google.dev/edge/litert/models/quantization_spec) acknowledges implementation-dependent differences. A failed equality here is a portability finding to investigate. It does not by itself establish a compiler or runtime defect.

### Exhaustive 7×7 pooling check

Run `python mean.py` using the same environment. Only the Coral model and label text are needed. To reuse local files, pass `--offline` and, if necessary, `--cache DIR`. The script isolates the original average operator and separately compiles each pooling rule through TOSA and IREE. One constructed 7×7 input column realizes each of the **12,496 possible signed sums** from −6,272 through 6,223. Ten invocations per implementation cover them all across the model's 1,280 channels. Padding lanes repeat the last sum and are excluded from counts.

The optimized code is one greater for **1,188** sums and equal for the remaining 11,308. Reference and optimized LiteRT agree with their respective Arm TOSA and compiled IREE results on all constructed columns. SHA-256 of the interleaved signed bytes in ascending sum order, reference first, is `ac799f22ba5847017d92242f996a1cb1b0577d249e78b425b256621befad3311`.

[CPU.lean](CPU.lean) proves the signed tie condition after clipping, the exact integer formulas for both averages, the one-unit bound and the count. It takes the prepared multipliers and biases as input. The model reader, floating-point preparation, interpreter behavior and code generation remain runtime checks. A single representative per sum probes the implementations. The proof covers the sum-based formulas for every allowed sum.

## An IREE partition inside the default CPU graph

Run `python stem.py --split matched --workers 3 --limit 128 --export /tmp/iv2-stem` with the same dependencies. The cut is the first convolution. The default LiteRT interpreter executes the original downstream operators with its CPU delegate. A control injects the original stem tensor into the same suffix and requires identical scores. A second copy with extra outputs checks the downstream activations. Each cut implementation runs in IREE and is checked on the first row against the Arm TOSA reference and IREE CLI.

- `single` and `signed` use conventional Q31 single and signed two-stage rounding.
- `mixed` casts the int32 accumulator to binary32, multiplies by a binary32 channel scale and converts to an integer under [TOSA CAST semantics](https://www.mlplatform.org/tosa/tosa_spec_1_0_1.html#_cast). It then adds the zero point and clips to int8.
- `integer` targets PRO-INT. It uses the Q31 candidate and two neighboring boundaries from a 32 × 257 int32 table. If the accumulator falls outside the candidate's interval, a comparison and selection adjust it by one. The 32,896-byte table is derived from the model parameters alone. The graph uses two GATHER operations and requires no floating-point multiplication at runtime.

The two matched partitions must reproduce the exposed default-delegate activations and the unmodified model scores. The CPU delegate is identified by the runtime diagnostic and checked by inspecting the delegate node's output IDs. An observed match characterizes this deployment. It does not reveal the implementation of a private kernel.

## Check the published decisions offline

The following commands use the Python standard library. They require no photos, model or compiler. Run them in this directory.

```sh
python -S test.py
python -S audit.py
python -S audit.py --split threshold
python -S audit.py --run /tmp/iv2-smoke
```

The default split is MatchedFrequency. Choose a single target with `--profile reference`, `--profile cpu` or `--profile stem`. A fresh capture supplies its own target and split list. The auditor verifies the archive, input and output digests and checks the corrected activations during reduction. It compares complete reports against the pinned JSON and smoke-test scores against the corresponding published prefix. Offline score replay checks the complete vectors and the equality of the two corrected copies. The raw activations are recomputed only during a fresh capture.

The [evidence](evidence) directory holds XZ streams with 10,000 rows of 5 × 1,001 unsigned scores, in the [declared order](protocol.py). Each JSON digest covers the uncompressed bytes. Ties go to the smaller index. Top-5 changes count set changes, ignoring order within the five. The `guaranteed_correct` and `possibly_correct` fields put tied competitors before and after the label, respectively. Each split and target has a separate report including logit errors, per-layer counts and class coverage. The stem profile also stores compact one-lane arithmetic diagnostics for independent replay.

### Kernel replay

Use the repository's pinned Lean toolchain and Nanoda installation. These commands read the public scores and generate temporary proof sources.

```sh
python -S test_certificates.py
python -S certify.py --laws
python -S certify.py --split matched --limit 20
python -S certify.py --split matched --jobs 4
python -S certify.py --split matched --jobs 4 --cpu
python -S certify.py --split matched --jobs 4 --stem
```

Omit `--limit` to verify each full split. A prefix still checks the digest of the complete score stream. Use `--export DIR` to keep the generated Lean files in a new directory. The four-worker MatchedFrequency reference replay took about four minutes on the development host. Budget several gigabytes of RAM and temporary space.

[Rank](Rank.lean) proves a parallel packed rank and Hamming-distance calculation equal to ordinary per-class comparisons. [Paired](Paired.lean) checks each winner, label rank, repaired vector and score difference count. Blocks join into a single theorem about all rows in the given order. The summary covers top-1 and top-5 hits, losses and gains, winner switches and total differing final bytes. It uses exact counts. [Threshold](Threshold.lean) proves the two-lookup correction under a checkable interleaving condition. [Tables](Tables.lean) discharges that condition on all 32 channel scales, for every accumulator in `[-2^30, 2^30)`. The specification compares exact dyadic products at the binary32 half-spacing boundaries. The measured one-byte discrepancies are replayed against this formula as well.

The kernel checks arithmetic on the supplied literals. Dataset labels, preprocessing, model execution, compiler output, extraction, byte packing and agreement with physical FP32 multiplication remain outside the Lean proof. The ordinary Python audit also reports top-5 set movement, tie sensitivity, class coverage, intermediate tensors and error magnitudes.

[Cases](Cases.lean) pairs each measured first-layer distance with the final predictions at that row. A distance of one requires a checked accumulator and two signed output codes. The kernel checks the number of one-byte cases, winner changes, losses and gains and repeats the latter counts while requiring both winners to be unique. The distance itself comes from runtime tensor comparison. Each published `.lanes.xz` record contains three unsigned 32-bit difference counts and the optional [scalar witness](protocol.py), all little-endian.
