# ImageNetV2 · MobileNetV2 on LiteRT and IREE

[简体中文](README.zh-CN.md) · [Single-image interventions and model proof](../README.md)

Reproduce the same labeled examples on the unmodified [Coral integer MobileNetV2](../NOTICE.md) and four alternative lowerings of its 64-operator learned body. Every execution uses the original LiteRT input conversion and the original reshape, softmax and unsigned output conversion. ImageNetV2 photos, the full model and compiled executables stay out of the repository.

## Identical top-1 accuracy, 293 different winners

**TopImages** gives both the LiteRT reference and a deliberately single-rounded IREE model **7,345/10,000** top-1 hits. Yet 78 examples go from right to wrong, 78 go from wrong to right and 137 change between two wrong answers. Both winners are unique on 188 of those 293 switches. The two repaired bodies match every reference output byte.

[Explore the paired results offline](index.html) · [Download a probe for all 12 rounding exceptions](index.html#probeTitle) · [One-byte example](index.html?profile=stem&split=matched&mode=single&row=2676#witnessTitle) · [Replay without a model](#check-the-published-decisions-offline)

Each of the three ImageNetV2 splits has 10,000 images and 1,000 classes. The [overlap audit](evidence/overlap.json) finds **20,683 distinct inputs** by both JPEG and cropped RGB digests. All three splits share 1,935 inputs. No digest has conflicting labels. This exact-byte check does not detect near duplicates. Report the splits separately.

The first row of each group is its baseline. Hits and directional changes are counts for top-1 and top-5. Switches count different winners, with the subset having two unique winners in parentheses. The last column counts different bytes among 10,010,000 signed logits and 10,010,000 unsigned scores. Each split links to the complete report, including error magnitudes and per-layer counts.

<!-- begin:paired -->

### LiteRT reference vs IREE

| Split | Run | Hits 1 / 5 | Switches (untied) | Lost / gained 1 | Lost / gained 5 | Δ logits / scores |
|---|---|---:|---:|---:|---:|---:|
| [matched](evidence/matched.json) | `source` | 5,820 / 8,015 | — | — | — | — |
|  | `first` | 5,803 / 8,018 | 381 (242) | 87 / 70 | 56 / 59 | 6,922,503 / 72,423 |
|  | `single` | 5,811 / 8,012 | 428 (289) | 89 / 80 | 62 / 59 | 7,060,086 / 75,135 |
| [threshold](evidence/threshold.json) | `source` | 6,728 / 8,836 | — | — | — | — |
|  | `first` | 6,713 / 8,825 | 329 (211) | 93 / 78 | 46 / 35 | 6,814,511 / 61,258 |
|  | `single` | 6,711 / 8,825 | 366 (244) | 97 / 80 | 49 / 38 | 6,959,166 / 63,471 |
| [top](evidence/top.json) | `source` | 7,345 / 9,179 | — | — | — | — |
|  | `first` | 7,346 / 9,177 | 278 (169) | 82 / 83 | 36 / 34 | 6,714,929 / 52,859 |
|  | `single` | 7,345 / 9,180 | 293 (188) | 78 / 78 | 42 / 43 | 6,858,140 / 54,357 |

### Optimized builtins vs other intact LiteRT runs

| Split | Run | Hits 1 / 5 | Switches (untied) | Lost / gained 1 | Lost / gained 5 | Δ logits / scores |
|---|---|---:|---:|---:|---:|---:|
| [matched](evidence/cpu/matched.json) | `builtin` | 5,819 / 8,013 | — | — | — | — |
|  | `reference` | 5,820 / 8,015 | 385 (247) | 77 / 78 | 58 / 60 | 6,866,663 / 71,325 |
|  | `default` | 5,821 / 8,024 | 380 (268) | 79 / 81 | 58 / 69 | 7,066,241 / 74,984 |
| [threshold](evidence/cpu/threshold.json) | `builtin` | 6,705 / 8,829 | — | — | — | — |
|  | `reference` | 6,728 / 8,836 | 322 (205) | 70 / 93 | 39 / 46 | 6,747,546 / 60,085 |
|  | `default` | 6,725 / 8,825 | 314 (208) | 72 / 92 | 55 / 51 | 6,957,706 / 63,653 |
| [top](evidence/cpu/top.json) | `builtin` | 7,344 / 9,189 | — | — | — | — |
|  | `reference` | 7,345 / 9,179 | 265 (163) | 72 / 73 | 44 / 34 | 6,651,031 / 52,095 |
|  | `default` | 7,348 / 9,179 | 244 (168) | 71 / 75 | 46 / 36 | 6,860,300 / 54,778 |

### Default XNNPACK vs IREE at the first convolution

| Split | Run | Hits 1 / 5 | Switches (untied) | Lost / gained 1 | Lost / gained 5 | Δ logits / scores |
|---|---|---:|---:|---:|---:|---:|
| [matched](evidence/stem/matched.json) | `default` | 5,821 / 8,024 | — | — | — | — |
|  | `single` | 5,819 / 8,024 | 96 (52) | 19 / 17 | 19 / 19 | 2,167,142 / 20,606 |
|  | `signed` | 5,816 / 8,016 | 379 (235) | 80 / 75 | 64 / 56 | 6,921,495 / 72,513 |
| [threshold](evidence/stem/threshold.json) | `default` | 6,725 / 8,825 | — | — | — | — |
|  | `single` | 6,718 / 8,822 | 63 (30) | 21 / 14 | 14 / 11 | 2,073,721 / 17,248 |
|  | `signed` | 6,732 / 8,812 | 297 (186) | 68 / 75 | 47 / 34 | 6,812,563 / 61,443 |
| [top](evidence/stem/top.json) | `default` | 7,348 / 9,179 | — | — | — | — |
|  | `single` | 7,347 / 9,170 | 56 (29) | 17 / 16 | 15 / 6 | 2,073,045 / 14,839 |
|  | `signed` | 7,340 / 9,172 | 235 (151) | 70 / 62 | 41 / 34 | 6,711,060 / 53,104 |

<!-- end:paired -->

**Every repair matched its own baseline** for all three splits. Each comparison covered 68,967,770,000 int8 activations at the 64 operator outputs and 10,010,000 final score bytes per split. The repair pairs are `double` and `portable` for reference kernels, `aligned_ext` and `aligned_core` for optimized builtins, and `mixed` and `integer` for the XNNPACK cut. The measurements characterize the pinned versions on this x86-64 CPU. The intentional substitutions are experimental controls. Accuracy changes of either sign here do not establish a general accuracy advantage or an IREE compiler defect.

- **Kernel selection matters.** On MatchedFrequency, the reference and optimized builtins differ by just one total top-1 hit but switch 385 winners. At operator 3, 3,067,561 visible negative ties account for every byte difference on identical inputs. Switching only the suffix on the optimized logits changes 53 final score bytes.
- **Ties are common.** The MatchedFrequency reference has 5,013 tied top-5 cutoffs after the uint8 softmax output, compared with 970 on signed logits. The primary metric ranks emitted scores. The report includes both boundaries, smaller-index priority and best/worst counts over independent per-row tie orders.
- **One byte can decide a real label.** On MatchedFrequency the Q31 stem differs from the XNNPACK stem on 5,382 of 4,014,080,000 bytes. Among 2,874 inputs with exactly one differing byte, 73 switch winners. Of those, 36 have two unique winners, including four losses and seven gains. [Row 2676](evidence/stem/matched.json) changes at coordinate (38, 40, 4) from 6 to 5. Class 677 (muzzle) and 152 (Chihuahua) score 83/78 before and 70/91 after. The same capture recurs as Threshold0.7 row 1676. The 32,896-byte integer correction restores every measured stem byte without consulting labels.

## Try the compiled probe without a dataset

Linux x86-64 and CPython 3.13. Start at the repository root. The nine [pinned compiler dependencies](requirements-iree.txt) suffice for this path. After package installation it runs offline without a full model download. The larger corpus experiments below have a separate environment.

```sh
python3.13 -m venv /tmp/iv2-iree
. /tmp/iv2-iree/bin/activate
cd examples/litert/imagenetv2
python -m pip install --only-binary=:all: --require-hashes -r requirements-iree.txt
python run_catalog.py --offline --export /tmp/iv2-compiled
python -S catalog.py --check /tmp/iv2-compiled/sparse/host.bin
```

The synthetic signed input exposes all **12 mathematically possible** first-layer exceptions at once. All real test splits missed the same one. Compare Q31 and the sparse correction with the FP32 arithmetic [in the offline experiment](index.html#probeTitle).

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

Omit `--limit` to verify each full split. A prefix still checks the digest of the complete score stream. Use `--export DIR` to keep the generated Lean files in a new directory. For `--stem`, the top level includes all local dependencies of `Cases.lean` and `Specialized.lean`. Each split subdirectory contains the local dependencies of its own `Observed.lean`. Both use the repository’s Quantization library. The four-worker MatchedFrequency reference replay took about four minutes on the development host. Budget several gigabytes of RAM and temporary space.

[Rank](Rank.lean) proves a parallel packed rank and Hamming-distance calculation equal to ordinary per-class comparisons. [Paired](Paired.lean) checks each winner, label rank, repaired vector and score difference count. Blocks join into a single theorem about all rows in the given order. The summary covers top-1 and top-5 hits, losses and gains, winner switches and total differing final bytes. It uses exact counts. [Threshold](Threshold.lean) proves the two-lookup correction under a checkable interleaving condition. [Tables](Tables.lean) discharges that condition on all 32 channel scales, for every accumulator in `[-2^30, 2^30)`. The specification compares exact dyadic products at the binary32 half-spacing boundaries. The measured one-byte discrepancies are replayed against this formula as well.

[Binary32](Binary32.lean) decodes all nonnegative finite [binary32 encodings](https://docs.oracle.com/cd/E19957-01/806-3568/ncg_math.html) in units of 2⁻¹⁴⁹. It defines nearest-even rounding by distance and parity. The `mobileNet` theorem proves that the two integer lookups implement the following arithmetic for every one of the 32 recorded scale bit patterns and every accumulator in `[-2^30, 2^24]`. Convert the signed integer to binary32, multiply by the channel scale with binary32 rounding, round to the nearest even integer on a tie, subtract 128 and clamp to int8. Negative inputs may exceed the exact integer conversion range in magnitude because the activation floors them at −128. The proof reduces comparisons to adjacent values. It requires neither hardware floating point nor enumeration of all encodings.

The kernel checks arithmetic on the supplied literals. Dataset labels, preprocessing, model execution, compiler output, extraction, byte packing and agreement with physical FP32 multiplication remain outside the Lean proof. The ordinary Python audit also reports top-5 set movement, tie sensitivity, class coverage, intermediate tensors and error magnitudes.

[Cases](Cases.lean) pairs each measured first-layer distance with the final predictions at that row. A distance of one requires a checked accumulator and two signed output codes. The kernel checks the number of one-byte cases, winner changes, losses and gains and repeats the latter counts while requiring both winners to be unique. The distance itself comes from runtime tensor comparison. Each published `.lanes.xz` record contains three unsigned 32-bit difference counts and the optional [scalar witness](protocol.py), all little-endian.

### From two MLIR inputs to a pointwise proof

The exact first-layer [mixed](evidence/stem/mixed.mlir) and [integer](evidence/stem/integer.mlir) compiler inputs contain the same 864 signed weights and 32 signed biases, extracted from the [Coral model](../NOTICE.md) and transformed into TOSA under [Apache 2.0](../LICENSE-CORAL.txt). Each checked-in file omits the Arm printer's extra blank line at EOF. [artifact.py](artifact.py) restores that byte before hashing. Every fresh stem or AArch64 capture compares both modules with these files, verifies the serialized TOSA digests and finds the weight, bias, scale, offset and threshold bytes in the respective flatbuffers.

```sh
python -S artifact.py
python -S certify.py --laws --export /tmp/iv2-proofs
# Optional, with a fresh export from stem.py or aarch64.py
python -S artifact.py --run /tmp/iv2-stem-run
```

The generated `Compiled.lean` contains exact rational forms of the 32 printed decimals, integer multipliers and shifts, filters, biases, offsets and 8,224 table entries. [Lookup](Lookup.lean) proves every decimal rounds to the expected binary32 encoding. Both flat GATHER addresses are in bounds and retrieve the specified thresholds. `Compiled.deployed` covers every signed input tensor and all 112 × 112 × 32 output coordinates, including the last row and column. It checks accumulator and rescale bounds, zero-point padding, skipped taps, paired tiling and equality of the two modeled output codes. Lean and Nanoda replay this with `--laws` and `--stem`. The pinned text and a specialized reader connect literal arrays to a hand-written operator model. Parsing MLIR, matching graph structure and compiler correctness remain outside the proof.

### One tensor tests every possible scalar disparity

The [exception catalogue](evidence/stem/catalog.json) contains exactly **12 distinct (output channel, accumulator) pairs across 11 channels** where the modeled Q31 single-round and mixed implementations differ. [Disagreements](Disagreements.lean) bounds the dot product using the actual signed weights. It intersects each of 255 threshold gaps with the resulting inclusive range. The forward argument eliminates all other pairs. The reverse argument supplies a legal 3 × 3 × 3 signed input patch for each pair. A bounded subset-sum search constructs these patches in Python. Lean rechecks them against the original filters, including their locations in one 224 × 224 × 3 input. In the generated `Catalog.lean`, `exact` characterizes reachability in both directions and `packed` exhibits one tensor containing all twelve cases.

| Input | Different stem bytes | Distinct pairs reached | Channel 10 at 31,413 |
|---|---:|---:|---:|
| MatchedFrequency | 5,382 | 11 | 0 |
| Threshold0.7 | 5,350 | 11 | 0 |
| TopImages | 5,429 | 11 | 0 |
| Synthetic probe | 12 | 12 | 1 |

Each real split has 4,014,080,000 stem bytes. All three missed the **same** exception, where 92 becomes 93. Channel 29 at 239,669 appeared once per split. [census.py](census.py) reruns the original model and compiled cut, recomputes every changed accumulator directly from its filter and input, checks both full score vectors and compares the count on every row with the original capture. Each `.sites.xz` stream stores a zero-based flattened coordinate, accumulator and two signed codes (`<Iibb`) per change in row and coordinate order. Per-row lengths come from `.lanes.xz`. No original picture fragments are published.

```sh
python -S catalog.py --export /tmp/iv2-probe
python run_catalog.py --export /tmp/iv2-host
python -S catalog.py --check /tmp/iv2-host/integer/host.bin
python -S catalog.py --check /tmp/iv2-host/single/host.bin --target single
```

These commands work without a model download or any photographs. The default compiler run needs the pinned IREE compiler, runtime and their dependencies. The control graph is the integer graph up to its first RESCALE, checked against the original compiler-input digest. For external testing, feed `input.bin` as **signed** int8 NHWC at tensor 109 and write 401,408 signed bytes at tensor 110. The default checker target is the mixed result. Any mismatch fails. The check spans every scalar discrepancy for this fixed cut under the modeled arithmetic. Other cuts, parameter preparation, layout bugs and faults unrelated to rounding may need different probes.

```sh
python run_catalog.py --litert --aarch64 --export /tmp/iv2-guest
python census.py --workers 6 --export /tmp/iv2-census
```

The optional probe run also checks the intact LiteRT default delegate, Arm TOSA and emulated Cortex-A76 code. The census needs the original ImageNetV2 archives. Both accept `--cache DIR --offline`.

### Deploy a 384-byte integer correction

The reachability result also yields a smaller [compiled program](evidence/stem/sparse.mlir). Each of the 32 channels has at most two exceptional accumulator values. On the only channel with two exceptions, both require adding one. [sparse.py](sparse.py) emits two broadcast EQUAL operations, a logical OR, ADD and SELECT. Each channel stores two int32 keys and an int32 correction of −1, 0 or +1. The unused key 2³⁰ cannot match. All constants come from the weights, biases and scale parameters. No labels or image samples enter this optimization.

[Inspect all twelve cases in the offline page](index.html#probeTitle) or run `python run_catalog.py --export /tmp/iv2-host` to compile the four variants for x86-64. The [reader](sparse_core.py) checks the literal keys and correction signs in the sparse program. Run `python -S certify.py --laws --export /tmp/iv2-proofs` to generate `Specialized.lean`. [Sparse](Sparse.lean) proves that each comparison fires exactly at a reachable discrepancy, that addition stays in range and that the corrected tensor equals the mixed arithmetic for **every signed input**. The `suffix` theorem carries this equality through any shared deterministic continuation. The modeling and extraction limits above still apply.

| First-convolution artifact | Dense lookup | Sparse correction |
|---|---:|---:|
| Table vs two keys and a direction per channel | 32,896 B | 384 B |
| Serialized Arm TOSA | 41,656 B | 6,612 B |
| x86-64 IREE VMFB in the probe run | 54,446 B | 18,442 B |
| Cortex-A76 IREE VMFB in the probe run | 52,222 B | 16,746 B |
| Distinct translated AArch64 instruction addresses per panel row | 1,500 | 883 |

VMFB sizes can vary with embedded paths. Instruction addresses are counted within the compiled executable segment under QEMU. Neither measure estimates throughput. The sparse implementation also runs in `census.py`. Its [per-split digests](evidence/stem/sparse.json) cover the ordered input and activation row hashes and the concatenated final score bytes. It matched the measured default-delegate output at all 4,014,080,000 signed first-layer bytes and, after rejoining the original CPU suffix, at all 10,010,000 score bytes **per split**. The sparse run is a separate cut experiment. The published five-way score certificates cover their original five modes.

### Exhaust the compiled rescale paths

Use [sweep.py](sweep.py) to test the compiler on **all 6,747,332 distinct channel and accumulator pairs in the 32 filter bounds**. The first command uses the small IREE environment. The second also needs the full environment and the AArch64 tools described below. Neither command needs images or the full model.

```sh
python sweep.py --offline --export /tmp/iv2-sweep
python sweep.py --arm --export /tmp/iv2-sweep-arm
```

The script replaces the convolution by a signed int32 input and compiles the unchanged rescale operations of four programs. Every batch has 112 × 112 pixels and 32 channels. Each channel counts up from its lower bound. Slots past the upper bound repeat the last value and are checked but excluded from the counts and hashes. [Sweep](Sweep.lean) derives the bounds from the compiler literals. It proves that each integer in each band has exactly one active slot in the 52 batches, including **every** accumulator of the original convolution. A separate Python bitset calculation finds 6,746,856 pairs attainable by full signed patches. The other 476 are also tested. Lean proves reachability for the twelve disparities separately.

The [pinned report](evidence/stem/sweep.json) records SHA-256 digests in batch, pixel, channel order for active int32 inputs and int8 outputs. IREE on x86-64, Arm TOSA and IREE for emulated Cortex-A76 agreed at all 20,873,216 positions per variant. Both integer corrections matched binary32 nearest-even and an independent exact threshold search. Uncorrected Q31 differed at just the twelve listed pairs. For this isolated test, Arm’s MLIR serializer emits TOSA 1.0.0 and reports a backward-compatibility warning. The original graphs use 1.0.2. The sweep compares bytes after recompiling each fragment. It does not test convolution fusion, count guest instructions or certify the compiler.

### Interleaved CPU measurements

[benchmark.py](benchmark.py) first recompiles and checks all four partitions. It then runs `iree-benchmark-module` on the same synthetic input, one pinned logical processor, generic x86-64 and `local-sync`. Each block contains all four programs in a balanced order. Across four consecutive blocks each program occupies each position and follows each other program once. The schedule repeats three times. The configured warmup is 50 ms and the minimum timed interval is 200 ms per invocation of the benchmark tool.

| Shared AMD EPYC 9654, wall ms | Single | Mixed | Lookup | Sparse | Paired lookup / sparse | Sparse faster |
|---|---:|---:|---:|---:|---:|---:|
| [Run A](evidence/stem/timing-a.json) | 4.54 | 6.29 | 4.76 | 4.33 | 1.24× | 11 / 12 |
| [Run B](evidence/stem/timing-b.json) | 4.33 | 5.85 | 4.95 | 4.45 | 1.26× | 8 / 12 |

Each time is the median of 12 per-block means for the first convolution. The ratio column takes the median **after** dividing within each block. Individual wall-time ratios ranged from 0.72× to 1.63× on this shared host. The files retain iteration counts and CPU and wall times. This is a measurement of one partition on one input. It cannot predict a board or full-model speedup.

```sh
python -S benchmark.py
python benchmark.py --export /tmp/iv2-timing
```

The first command rechecks both timing summaries using the standard library. The second measures this machine using the compiler environment. Use `--cpu N` to select an allowed logical processor. By default it selects the first one.

## Full reproduction

Run these commands from this directory after the setup above. The first two use only the standard library. The remaining steps use the model, compilers or Lean toolchain.

```sh
python -S audit.py --split all
python -S report.py
for profile in capture cpu stem
do
  python "$profile.py" --split all --workers 6 --export "/tmp/iv2-$profile-run"
  python -S audit.py --run "/tmp/iv2-$profile-run"
done
python -S certify.py --split all --jobs 4
python -S certify.py --split all --jobs 4 --cpu
python -S certify.py --split all --jobs 4 --stem
```

On the development host the three captures used 12, 9 and 6 workers and took roughly 54, 43 and 16 minutes with cached archives. These concurrent jobs under variable CPU load are useful for scheduling a replay. They provide no throughput comparison. Each full certificate covers 50,050,000 score bytes per split and profile, including both repaired copies.

The [experiment page](index.html) embeds the per-row outcome flags, layer errors and all one-byte winner switches. [Short class names](evidence/classes.json) are the text before the first comma of each [Coral label](../NOTICE.md), under [Apache 2.0](../LICENSE-CORAL.txt). Pass `--labels path/to/imagenet_labels.txt` to verify them against the original file. Use `python -S report.py --write` to refresh the page data and both README tables. Run `python test_browser.py` in a separate environment with `playwright==1.66.1` and its Chromium browser, or set `CHROME_BIN` to an existing Chromium executable.

## Check a device or a compiled AArch64 partition

The [challenge panel](evidence/panel.json) selects **every** observed Q31 first-layer winner change with exactly one differing byte. It adds the first unchanged cut from each split as a control. The 171 rows (74 + 55 + 42) cover 128 distinct RGB inputs. Within each split, the control and first untied loss come first, followed by the remaining switches in ascending row order. This is a regression suite selected after observing the outcomes. Its hit rate has no accuracy interpretation.

```sh
python device.py pack --export /tmp/iv2-panel
python device.py run --batch /tmp/iv2-panel --scores /tmp/litert.u8
python -S device.py check --batch /tmp/iv2-panel --scores /tmp/litert.u8
python -S test_device.py
```

- `pack` verifies the original archives and each selected RGB digest. Keep the resulting images local. Add `--split matched --limit 2` for just the control and the muzzle case. The default includes all three splits. A limit applies per selected split.
- To test your own deployment, replace `run` with your runner. Feed `rgb.u8` to the pinned Coral model, one contiguous NHWC uint8 image at a time (1 × 224 × 224 × 3). Preserve the exact order from `batch.json`. Write contiguous rows of **1,001 uint8 final scores**, including background. The full files are 25,740,288 and 171,171 bytes. No headers or padding.
- The standard-library checker verifies input identities, ordering, file lengths and every score. It reports the first difference, first switched winner, aggregate errors and paired transitions. The default target is the captured XNNPACK run. Set `--target reference` or `--target builtin` for pristine LiteRT reference or optimized outputs. The local control accepts the matching `--runtime`. Any numerical difference fails the command unless `--report-only` is supplied. Malformed inputs always fail. Correct pairing of external outputs with the input stream remains the runner's responsibility.

```sh
python aarch64.py --batch /tmp/iv2-panel --workers 5 --export /tmp/iv2-arm
python -S device.py check --batch /tmp/iv2-panel --scores /tmp/iv2-arm/integer.u8
python -S device.py check --batch /tmp/iv2-panel --scores /tmp/iv2-arm/sparse.u8
python -S device.py check --batch /tmp/iv2-panel --scores /tmp/iv2-arm/single.u8 --report-only
```

This optional path uses the [pinned QEMU, Debian user-space libraries and AArch64 IREE runtime](../arm64.py). Allow about 80 MB of additional downloads. The five guest modules execute the **first convolution** on an emulated Cortex-A76. For each row, all 401,408 bytes must agree with both Arm TOSA and a separate host IREE build. The AArch64 output goes to the original x86-64 LiteRT CPU suffix. The [guest report](evidence/aarch64.json) checks 855 traced invocations, including AArch64 multiply-accumulate sites from the actual VMFB executable segment. Counts refer to translated instruction addresses. These experiments measure functional agreement under emulation. They do not measure board throughput.

| Partition | Changed stem bytes / 68,640,768 | Changed scores / 171,171 | Winner switches |
|---|---:|---:|---:|
| Q31 single | 168 | 1,682 | 168 |
| Signed two-stage | 96,063 | 2,183 | 69 |
| FP32 correction | 0 | 0 | 0 |
| Integer lookup | 0 | 0 | 0 |
| Sparse correction | 0 | 0 | 0 |

The numerical comparisons in this table use the original default delegate as baseline. All five guest outputs also matched their respective x86-64 compiled counterparts. Full guest replay took about 145 seconds using five workers here. Add `--cache DIR --offline` to `pack`, `run` and `aarch64.py` to reuse verified assets.
