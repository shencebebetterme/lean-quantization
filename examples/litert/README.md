# One byte changed the top class in MobileNetV2

[中文](README.zh-CN.md) · [Offline experiment](index.html) · [Measurements](results.json) · [AArch64 trace](aarch64.json) · [Data and licenses](NOTICE.md)

On a center crop of Grace Hopper, changing **one signed activation from 89 to 88** changed the top class from *military uniform* to *mortarboard*. The two values come from applying two real integer rounding rules to the same convolution result. Replacing just that byte is a controlled intervention. The other 401,407 first-layer bytes, trained weights and downstream LiteRT operators stayed fixed.

The input is a selected example found while trying photos and preprocessing choices. This establishes a counterexample to bit equivalence. It gives no estimate of accuracy or how often predictions change in deployment.

For a labeled comparison, see the [three ImageNetV2 splits](imagenetv2/README.md) and their [offline results](imagenetv2/index.html). On TopImages, two deployments both scored 73.45% top-1 accuracy while disagreeing on 293 of 10,000 predictions. The [synthetic probe](imagenetv2/index.html#probeTitle) tests all twelve possible rounding differences in a separate first-layer experiment.

## Explore the result offline

Open [index.html](index.html) in a browser from a local checkout, or save the [raw file](https://raw.githubusercontent.com/shencebebetterme/lean-quantization/main/examples/litert/index.html). It includes the exact 224×224 crop, the 32 first-layer filters and biases, and the measurements. No server or package installation is needed. The page uses integer arithmetic to recompute all 401,408 first-layer activations and checks the complete list of differences. The downstream scores and layer traces come from the recorded experiments.

Use the arrow keys on the first slider to inspect a signed byte, its 3×3 patch, the rounding steps and the resulting scores. The second slider examines the 64 outputs of a separately compiled graph. Its single-byte case always uses the first divergent NHWC index. Both views have text summaries and the trace has a full table. The page works in English and Chinese.

## Check output from a device

You can test another build of the pinned model using only Python’s standard library and raw byte dumps. Extract the two representations of the crop from the page. Run the original LiteRT interface with `crop.rgb` (uint8) or the compiled classifier body with `crop.i8` (int8). Each is a contiguous `1×224×224×3` NHWC tensor. Supply the bytes actually sent to the device.

```sh
work=$(mktemp -d)
python3 -S examples/litert/refresh.py --extract-crop "$work/input"
python3 -S examples/litert/test_board.py
```

For a device that wrote the signed logits to `logits.bin`, run the following from the repository root.

```sh
python3 -S examples/litert/board.py --input "$work/input/crop.i8" --logits logits.bin
```

- Use `--scores scores.bin` for the final 1,001 unsigned codes. It can be used alone or alongside a body check. Logits are 1,001 signed bytes in the same class order.
- For localization replace `--logits` with `--trace DIR`. Supply all 64 contiguous int8 outputs in NHWC order as `110.bin` through `173.bin`. The JSON result identifies the first differing operator and tensor. A NumPy-enabled host also accepts `.npy` files and checks dtype and shape. Omit `-S` when using NumPy.
- Exit 0 means all **supplied** outputs matched, 1 means byte drift, and 2 means invalid input or arguments. A retained top class can still fail. A match in `matching_controls` suggests a hypothesis about the cause. Scores alone cannot certify hidden activations.

The [checker](board.py) needs only the adjacent [results.json](results.json). It verifies the input digest, checks per-layer hashes on full traces and reports byte deltas against the measured logits and scores. Both files are copied into the runtime export along with the input files and each variant’s raw logits and scores.

## What ran

The [Google Coral model](NOTICE.md) is the full pretrained `tf2_mobilenet_v2_1.0_224_ptq.tflite`. Its 68 operators have only integer tensors. The test uses LiteRT 2.5.0, `BUILTIN_REF`, one thread, preserved intermediates and no default delegates.

1. Run the unmodified model from RGB bytes to 1,001 uint8 output scores. Read the signed input after operator 0 (`QUANTIZE`).
2. [Extract](network.py) operators 1–64 with **all 3,471,040 learned int8 weights**, int32 biases, 18,057 per-channel scales and the original dependencies. This covers 36 convolutions, 17 depthwise convolutions, 10 residual additions and one global mean. The dense count is 300,775,552 multiply-accumulates including conceptual padding.
3. [Lower](lowering.py) this specific classifier body to TOSA 1.0.2. Validate the serialized graph with Arm’s `tosa-translate` and `tosa-opt` in strict mode. Run the Arm reference model. Separately compile the validated MLIR with IREE 3.15.0 for LLVM CPU and run each VMFB via `local-sync`. The local adapter supplies TOSA to IREE.
4. Build each of five variants twice. One returns every body output for comparison. The other returns only the 1,001 logits, allowing different fusion choices. Require exact agreement between Arm and IREE, and identical logits from both builds. With `--aarch64` a second IREE build runs under QEMU and supplies the logits for the next step.
5. Feed those logits to the original LiteRT `RESHAPE → SOFTMAX → QUANTIZE` suffix. Check that feeding unmodified LiteRT logits restores every original score. For `probe` and `first`, also inject the independently reconstructed first-layer tensor directly into the original LiteRT suffix after operator 1 and compare every subsequent tensor.

### Center crop

All changes are relative to the unmodified LiteRT run. The activation count sums 64 operator outputs, including logits. The last two columns are uint8 softmax codes, each in units of 1/256. Class 653 is *military uniform*, class 668 is *mortarboard*.

| Graph | Changed / 6,896,777 activations | Changed logits | Changed output bytes | 653 | 668 |
|---|---:|---:|---:|---:|---:|
| LiteRT reference | 0 | 0 | 0 | **59** | 55 |
| `probe`, change one first-layer byte | 129,796 | 490 | 6 | 58 | **62** |
| `first`, single rounding in the first layer | 1,403,789 | 650 | 8 | 52 | **71** |
| `single`, single rounding throughout | 1,838,914 | 669 | 9 | 49 | **71** |
| `double`, double-round extension | 0 | 0 | 0 | **59** | 55 |
| `portable`, PRO-INT repair | 0 | 0 | 0 | **59** | 55 |

For `probe`, `tosa.select` picks the single-round result at `[0,0,9,24]` only. The index was chosen as the first discrepancy in NHWC order. The broader [sweep](probe.py) injects each of the 542 differing bytes independently into LiteRT. Class 668 won 232 times. Class 653 remained strictly ahead 205 times and won 105 ties by first-index order. Each trial records both codes and the maximum among the 999 other classes. The sweep covers this one crop and this particular set of possible substitutions.

**Full-frame control.** Pillow 13.0.0 uses `ImageOps.fit` with bicubic resampling for the center crop and a direct bilinear resize for the full frame. On the latter, the two rules agree at the fixed location. Class 653 wins in every graph. The reference codes are 186 and 8. The `first` and `single` graphs respectively change 5 and 6 output bytes. Both repairs restore all activations on both inputs. These are two views of a single photograph.

## Why the byte differs

The 27 RGB codes are centered at 127. The exact dot plus bias 121,025 gives `x = 194118`, multiplier `m = 1226284507`, and additional right shift `r = 9`.

```text
x · m                         = 238043895929826
single     (x · m) / 2^40     ≈ 216.49966214  → 216 − 128 = 88
LiteRT     high / 2^9         = 110848 / 512  = 216.5 → 217 − 128 = 89
```

The first rounding creates a tie. For `1 ≤ r ≤ 31` the double-round extension adds `2^(30+r)` and a sign-dependent correction of `±2^30` before the final shift. The portable implementation first emits an int32 high product `h` with `(m, 31)`. It applies a second `SINGLE_ROUND` with `(2^30, 30+r)` to `h + (h >> 31)`. When the output zero point is the lower clamp, clipping hides the negative discrepancy and the sign adjustment can be omitted. For `r = 0` only the high step is used.

These are explicit source and target policies. The negative controls do not establish a defect in the compiler. The experiment targets the [LiteRT signed multiplier path](https://github.com/google-ai-edge/LiteRT/blob/v2.5.0/tflite/kernels/internal/common.cc#L81-L90) with double rounding, [gemmlowp fixed-point arithmetic](https://github.com/google/gemmlowp/blob/16e8662c34917be0065110bfcd9cc27d30f52fdf/fixedpoint/fixedpoint.h) and [TOSA 1.0.2, sections 2.13.2 and 4.5.5](https://www.mlplatform.org/tosa/tosa_spec_1_0_2.html). See the source for [scale preparation](https://github.com/google-ai-edge/LiteRT/blob/v2.5.0/tflite/kernels/internal/quantization_util.cc#L53-L102), [convolution](https://github.com/google-ai-edge/LiteRT/blob/v2.5.0/tflite/kernels/internal/reference/integer_ops/conv.h), [addition](https://github.com/google-ai-edge/LiteRT/blob/v2.5.0/tflite/kernels/add.cc#L182-L201) and [mean](https://github.com/google-ai-edge/LiteRT/blob/v2.5.0/tflite/kernels/internal/reference/reduce.h#L404-L425).

## What Lean proves

| Evidence | Scope |
|---|---|
| [Lite](../../Quantization/Lite.lean) and [LitePortable](../../Quantization/LitePortable.lean) | Signed high multiply, shift, clipping, an exact mismatch test and two equivalent translations under the arithmetic preconditions. |
| [LiteOps](../../Quantization/LiteOps.lean) and [LiteConv](../../Quantization/LiteConv.lean) | The 20-bit residual prescale, global mean and per-channel convolutions. A sufficient bound covers every paired tiling of the int32 dot products and reserves one bit for rescaling. |
| [LiteGrid](../../Quantization/LiteGrid.lean) and [LiteGraph](../../Quantization/LiteGraph.lean) | Spatial reads, depthwise channels, skipped versus padded taps, typed tensor writes and residual connections. The static checker verifies shapes, producer IDs, zero points, fresh destinations and arithmetic bounds. |
| [Proof.lean](Proof.lean) | `topology` checks the literal graph and its counts. `all_layers` proves equality of every modeled output on either repaired path for **all** signed input tensors and shared legal parameters. `same_prediction` carries equal logits through any common deterministic suffix. Other theorems check a real patch, one Q31 multiplier from binary32 bits, and first-index winners of the measured score rows. |
| [Calibration.lean](Calibration.lean) and [channel table](channels.csv.gz) | The full replay discharges the graph theorem’s bias and scale hypotheses for all 18,057 channels. It checks the exact ratio of the input, weight and output binary32 scales, the normalization range and a rounding margin. The learned signed weight values remain universally quantified. |
| [Sensitivity.lean](Sensitivity.lean) | Checks the order, channel-specific rounding and counts for 542 observations. The winner theorem uses the two measured scores and a bound on every other score. |

The graph theorem assumes the same routing and filter lookup on both sides. The parameters have signed byte weights, biases within the recorded per-layer bounds, `0 ≤ m < 2^31` and `0 ≤ r ≤ 31`. The model-specific adapter checks these conditions, derives scales and extracts the literal program. Parsing FlatBuffers, matching all parameters to the file, the adapter, compilers, emulation, the real softmax and runtime observations remain outside the formal proof. Other LiteRT build options, delegates, hardware and models can require different arithmetic.

## Reproduce from the repository root

### Proofs and embedded evidence

Install [Elan](https://github.com/leanprover/elan) for the pinned Lean 4.35.0 toolchain. These checks use Python 3.10+ and its standard library, with no model or ML packages.

```sh
python3 examples/litert/replay_proofs.py --channels
lake env lean -DwarningAsError=true examples/litert/Laws.lean
python3 examples/litert/refresh.py
```

The replay builds the imports and certificates, exports their theorem roots and verifies them with Nanoda. Omit `--channels` for a quick replay of the graph, first patch, decisions, sensitivity sweep and general calibration lemmas. The full replay took about two minutes with peak memory under 2 GiB in one Linux run. The last command checks the embedded RGB and filter hashes, license text, first-layer channel metadata, recorded observations and layer traces.

**Channel evidence.** The full replay reads the 53 tables in the gzipped CSV. Inspect it with `gzip -dc examples/litert/channels.csv.gz | head`. Each row includes a tensor ID and channel, three positive normal binary32 bit patterns, an int32 bias, a multiplier and an extra right shift. [channels.py](channels.py) encodes each row’s channel-specific fields in a 100-bit word, starting with the weight scale’s 32 bits, followed by the offset-binary bias (32), multiplier (31) and shift (5). Channel zero comes first in the low bits. Lean consumes exactly the declared channel count, checking all words and ruling out trailing nonzero data.

For each channel, `prepared` proves that rounding the exact scaled ratio `n / d = (input_scale × weight_scale / output_scale) × 2^(31+r)` returns the supplied multiplier, even for `(n + err) / d` when the integer error satisfies `32768 × |err| ≤ d`. This bound is in multiplier units. The theorem `binary64_prepared` also rounds the normalized ratio to the binary64 grid of spacing `2^-22` with ties to even, then rounds to an integer with ties up. This returns the same multiplier for every recorded channel. The model covers these two rounding steps. It does not verify a floating-point implementation. The generated `calibrated_graph` theorem applies the general graph proof using those parameters for any shared signed filters.

### Runtime experiment

The [wheel lock](requirements.txt) targets CPython 3.13 on Linux x86-64. Use a recent glibc-based distribution. The first run downloads about 5 MB of [SHA-256-pinned public Coral assets](NOTICE.md). The exported host artifacts occupy about 150 MB and include all trained weights. A full run takes several minutes on a CPU.

```sh
demo=$(mktemp -d)
python3.13 -m venv "$demo/env"
. "$demo/env/bin/activate"
python -m pip install --only-binary=:all: --require-hashes -r examples/litert/requirements.txt
python examples/litert/test.py
python examples/litert/run.py --export "$demo/run"
python examples/litert/refresh.py --from-run "$demo/run"
python examples/litert/test_board.py --from-run "$demo/run"
```

The default run includes all three parts. Choose `--part graphs` for compiled comparisons, `--part channels` for the complete parameter replay or `--part sweep` for the 542 interventions. The asset cache defaults to `~/.cache/lean-quantization/coral` and respects `XDG_CACHE_HOME`. Select another with `--cache DIR`. After filling the cache, `--offline` rejects missing files. Corrupt cache entries fail closed. `--export` requires a new directory. Without it, generated artifacts are temporary. The pinned serializer reports a compatibility warning when reading TOSA 1.0.2.

The full run extracts `channels.csv` from the model, compares it with the checked-in data, exports `Calibrated.lean` and replays the entire channel table. It regenerates [results.json](results.json) and the literal sections of the Lean certificates, requires byte-for-byte equality and rechecks the proof terms. The tests also reject mutated biases, scores, lane substitutions, strides and residual wiring. Run one [IREE CPU](https://iree.dev/guides/deployment-configurations/cpu/) executable directly with the original signed input.

```sh
iree-run-module --device=local-sync --module="$demo/run/portable/model.vmfb" --function=main \
  --input=@"$demo/run/crop.npy" --output=@"$demo/run/out.npy"
```

The returned `1×1×1×1001` int8 tensor contains logits. The LiteRT suffix produces the final uint8 codes.

Check a matching export and a deliberately divergent export. The second command emits the `probe` signature and exits 1 as expected. The `test_board.py --from-run` step above independently runs the ten instrumented host cases and checks their 640 tensors.

```sh
python3 -S "$demo/run/board.py" --input "$demo/run/crop.i8" --logits "$demo/run/portable/crop.logits"
python3 -S "$demo/run/board.py" --input "$demo/run/crop.rgb" --scores "$demo/run/probe/crop.scores"
```

### Optional Cortex-A76 run

```sh
python examples/litert/run.py --part graphs --aarch64 --export "$demo/arm"
```

This additionally cross-compiles ten IREE LLVM CPU modules for AArch64. [arm64.py](arm64.py) retrieves about 80 MB of SHA-256-pinned archives from [PyPI](https://pypi.org/project/iree-base-runtime/3.15.0/) and [Debian Bookworm](https://packages.debian.org/bookworm/qemu-user-static). It needs `ar` from binutils. The program extracts named files into temporary storage without system installation. QEMU 7.2.22 runs the release AArch64 `iree-run-module` with `-cpu cortex-a76`. Each returned array must match Arm TOSA before the guest outputs pass to the LiteRT suffix on the host.

Inspect [aarch64.json](aarch64.json) or the fresh copy in the export for the executable-segment digest and translated instruction sites per run. The checker identifies the VMFB’s AArch64 ELF code by a unique eight-word sequence, verifies the traced words in that range, and counts distinct addresses in QEMU’s translated blocks. Across all ten modules and two inputs, every guest output matched. For instance the logits-only portable build exposed 46,986 distinct matched instruction sites per input, including 1,910 `smlal` and 342 `smlal2` sites. These counts do not measure instruction frequency, latency or physical-device performance. Machine-code hashes identify a particular build. We saw one executable hash change on recompilation while the trace counts and all returned bytes agreed. Each trace is checked against its own executable.

### Optional browser regression

Use a separate environment with `playwright==1.66.1` and its Chromium browser, or set `CHROME_BIN` to an existing Chromium executable. Run `python examples/litert/test_browser.py`. The offline tests cover 542 positions, all ten traces, keyboard controls, no-script summaries, both languages, dark and light themes and widths from 320 to 1,600 pixels.
