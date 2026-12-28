# MiniLM on the stock ONNX Runtime CPU provider

[简体中文](README.zh-CN.md) · [A zero row](MERCURY.md) · [Original layout](DIRECT.md) · [Automatic corrections](GUARD.md)

For autoregressive generation, see the [Qwen2.5](QWEN.md) and
[Qwen3](QWEN3.md) KV-cache experiments.
The [ARC experiment](ARC.md) isolates three answer changes caused by
single channel swaps and includes score proofs that run without weights.

The same [signed INT8 MiniLM graph](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/blob/1110a243fdf4706b3f48f1d95db1a4f5529b4d41/onnx/model_qint8_avx512_vnni.onnx)
runs in the unmodified ORT 1.24.4 Linux x86-64 wheel on an AMD EPYC 9654
and under [QEMU Linux user mode](https://www.qemu.org/docs/master/user/main.html)
with a Haswell-v2 CPU. The publisher targets AVX-512 VNNI. Running that
file with only AVX2 and FMA exposes a [documented saturation hazard](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html#data-type-selection).
The guest executes the wheel's MLAS code by translation. These results
establish numerical behavior on this workload. They do not measure physical
Haswell performance.

## Reproduce

Run from the repository root on Linux x86-64 with AVX2, Bash, GCC/G++, binutils,
XZ, curl, CPython 3.13 and the pinned Lean toolchain. The reference host
has AVX-512 VNNI and no AMX. Add `--guest-only` to `verify.py` on other
hosts. Only the separate cross-CPU witness requires both paths.

```bash
set -euo pipefail
T=$(mktemp -d)
python3.13 -m venv "$T/venv"
PY=$T/venv/bin/python
"$PY" -m pip install numpy==2.1.3 onnx==1.20.1 onnxruntime==1.24.4 pyarrow==27.0.0 tokenizers==0.22.2
CACHE=$T/cache
OUT=$T/prepared
"$PY" examples/avx2/run.py prepare --cache "$CACHE" --output "$OUT"
```

Use an existing `qemu-x86_64` or extract the tested static binary from
[Debian's archive](https://snapshot.debian.org/package/qemu/1%3A10.0.13%2Bds-0%2Bdeb13u1/).
The following uses a private directory and requires no package installation.

```bash
curl -fsSL -o "$T/qemu.deb" https://snapshot.debian.org/file/dec1373851d29f91642c197f4a339d0d2ad25ed0
echo "ca6ede739327a20ae5a3498230c8a3a9a072c586e131bc6bcc1201eb1725e336  $T/qemu.deb" | sha256sum -c -
ar p "$T/qemu.deb" data.tar.xz | tar -C "$T" -xJf - ./usr/bin/qemu-x86_64
QEMU=$T/usr/bin/qemu-x86_64
"$PY" examples/mlas/test_audit.py
"$PY" examples/mlas/verify.py --cache "$CACHE" --output "$OUT" --qemu "$QEMU" --audit --custom
```

Omit `--custom` to run only standard ONNX graphs. It opts into the locally
built [AVX2 operators](../avx2/kernel.cc) as separate controls. Omit
`--audit` for a faster hidden-state check. A direct original-graph run is

```bash
"$QEMU" -cpu Haswell-v2 "$PY" examples/mlas/replay.py "$CACHE/mini/onnx/model_qint8_avx512_vnni.onnx" "$OUT/ids.npz" "$T/guest.bin"
```

The driver requires ORT build `2d924974ef`. It selects only the CPU
provider, `ORT_DISABLE_ALL`, 3 intra-op threads, 1 inter-op thread and
no intra-op spinning. The [input pins](../avx2/assets.json) fix MiniLM
and [BANKING77](https://huggingface.co/datasets/PolyAI/banking77/tree/1846984189f2bc0ac51c6fc3a600fa9e1714e0c6).
[verify.py](verify.py) checks each graph's SHA-256 and the concatenated
little-endian int64 arrays in sorted key order.

## What changes in the first batch

The first 16 test rows are padded or truncated to 64 tokens. The hashes
cover all `16 × 64 × 384` float32 values of `last_hidden_state` in C order.

| Execution | SHA-256 prefix |
|---|---|
| Native original, native and guest `split` and `sparse` | `566bb55b0c056f77` |
| Guest original, native and guest `raw` | `d1378e5ddeba4852` |
| Guest standard repairs `recode`, `halves`, `residual` | `566bb55b0c056f77` |

[The dispatch code](https://github.com/microsoft/onnxruntime/blob/v1.24.4/onnxruntime/core/mlas/lib/platform.cpp#L381-L512)
reads CPUID and XCR0. [cpu.c](cpu.c) checks these under each launcher.
The guest has XCR0 `0x7` and no AVX-512, VNNI or AMX. For standard graphs,
`--audit` matches contiguous QEMU `-d in_asm` translation fragments against
the wheel and the [U8×S8](https://github.com/microsoft/onnxruntime/blob/v1.24.4/onnxruntime/core/mlas/lib/x86_64/QgemmU8X8KernelAvx2.S#L72-L82)
and [U8×U8](https://github.com/microsoft/onnxruntime/blob/v1.24.4/onnxruntime/core/mlas/lib/x86_64/QgemmU8X8KernelAvx2.S#L376-L385)
GEMM loops. The U8×S8 fragment contains `vpmaddubsw → vpmaddwd → vpaddd`
and disappears for `recode`. A translation log shows compiled guest blocks.
It gives neither execution counts nor an instruction-by-instruction proof.

Add `--exec-trace` to match block entry addresses in the execution log for
original and recoded graphs. This uses GNU grep to filter several GiB
of events in a pipe and takes a few extra minutes. Chained blocks need
not generate a new entry, so the check only requires an observed entry
for each expected fragment.

[audit.py](audit.py) separately adds outputs to diagnostic copies and checks
that the final tensor is unchanged. It verifies **all 28,311,552 int32
cells** of the original 48 [MatMulInteger](https://onnx.ai/onnx/operators/onnx__MatMulInteger.html)
nodes using centered integer products. For the 36 U8×S8 projections on the
guest it adds `clip(p, -32768, 32767) − p` per adjacent pair of **uncentered**
products, using [the proved safe-pair test](../../Quantization/Pair/Scalar.lean)
to skip impossible overflows. The 12 dynamic U8×U8 attention dots use
ordinary widened products.

| Trajectory | Clipped pairs | Of which unmasked | Cells with nonzero net correction | Of which unmasked |
|---|---:|---:|---:|---:|
| Guest observed | 30,413 | 8,124 | 30,410 | 8,121 |
| Hypothetical clipping of native activations | 36,949 | 9,433 | 36,920 | 9,409 |

At query projection `[0,0,17]`, lanes 98 and 99 give
`136 × (−26) + 255 × (−127) = −35,921`. Clipping to −32,768 adds 3,153.
With activation zero point 136, the output is −13,813 instead of −16,966.
Later activations depend on earlier results, hence the two rows above.

For every standard repair the audit checks each emitted MatMulInteger
(48 or 84), recomputes the 36 combined projections from the original weights
and compares a digest of all 144 original dynamic input and output tensors
with the native run. These are finite checks. The [Lean results](../../Quantization/Pair)
concern the arithmetic contracts. Import, graph execution, assembly,
emulation and tensor extraction remain empirical.

## All 3,080 test rows

```bash
OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false "$PY" examples/mlas/full.py \
  --cache "$CACHE" --output "$OUT" --qemu "$QEMU" --custom --jobs 7 \
  --streams "$T/streams" --exact-head
```

The full run costs several CPU hours. Reduce `--jobs` on smaller hosts.
Each child uses three intra-op threads. The optional stream directory
retains 303,562,752 bytes per graph and CPU profile. Subsequent runs
reuse files only after checking the pinned SHA-256. Use a fresh directory
to repeat inference. The full ten-run comparison with `--exact-head`
needs about 4 GB beyond the models.

[full.py](full.py) hashes all 193 fixed-size batches in test order,
including the final eight copies of the last real row. Embeddings and
labels exclude those copies. The hashes cover every FP32 hidden value,
including masked positions. On this guest, the stock graph matches
`raw` byte for byte. All three standard repairs match `split` and `sparse`
byte for byte.

| CPU | Graphs | SHA-256 prefix | Correct out of 3,080 |
|---|---|---|---:|
| Guest | Original, `raw` | `734b2319aace4a81` | 2,610 |
| Guest | `recode`, `halves`, `residual`, `split`, `sparse` | `c0179bca907794e6` | 2,606 |
| Native | Original, `recode` | `c6b805d3286e5b54` | 2,606 |
| Native | `raw` | `31828ca6a633acad` | 2,610 |

The classifier uses masked mean pooling, L2 normalization and 77 frozen
centroids derived from 10,003 training rows on native `recode`. For the
guest original and recode graphs, `--exact-head` also checks all 6,160
predicted IDs using [Lean](../../Quantization/Pair/Head.lean) on the stored
binary32 hidden states and binary64 centroids. The check recomputes an
exact masked sum and a first-index maximum. Both positive normalization
factors are common to all class scores.

| Comparison | Batches with a differing bit | Changed unmasked FP32 cells | Changed embeddings | Mean cosine | Changed predictions |
|---|---:|---:|---:|---:|---:|
| Guest `recode` → guest original | 193 | 17,800,314 | 3,080 | 0.991463 | 54 |
| Native → guest, same `recode` | 18 | 856,997 | 179 | 0.999982 | 0 |
| Native → guest, same `raw` | 15 | 773,042 | 160 | 0.999955 | 0 |

Of those 54 changes, 15 lose a correct prediction, 19 gain one and
20 switch between two incorrect labels. The example establishes a change
in semantics. The accuracy difference is specific to this frozen head and split.

`$OUT/mlas/evaluation.json` contains the per-batch hashes and comparisons.
The NPZ files contain embeddings, labels and batch hashes. With a head,
they also contain predictions, exported separately as ID-keyed Parquet.
Use `--guest-only` to skip native execution and classification, or combine
it with `--prototypes FILE` to load the pinned `mlas/prototypes.npy`
from a native run.

## A separate floating-point effect

First-batch agreement does not extend to all batches across CPU profiles.
On a VNNI host, replay the same `recode` graph twice on test rows 544–559.

```bash
lake --wfail build Quantization.Linear.Bounds Quantization.Rounding qgreedy qorder
lake env lean -DwarningAsError=true examples/mlas/Softmax.lean
"$PY" examples/mlas/drift.py --output "$OUT" --qemu "$QEMU"
```

[drift.py](drift.py) checks bitwise equality of the Softmax inputs, scales
and zero points in layers 0–4. The probabilities differ. Layer 4 has a
single changed quantized code at unmasked test row 545, head 10, query 14,
key 12 (zero-based). With scale `0x3b7f5fa1` the adjacent binary32 values
`0x3d378cbb` and `0x3d378cbc` yield codes 11 and 12. The next U8×U8 dot in
column 0 gives 1,492 and 1,516. All 32 columns change. The other input
matrix and its zero point 132 are bitwise identical across the two runs.

[Softmax.lean](Softmax.lean) checks the three finite bit patterns against
the [classifier's binary32 decoder](../../Quantization/Pair/Head.lean). It checks both
exact-ratio rounding and correctly rounded binary32 division followed by
round-to-nearest-even, then proves the resulting two dots and absence of
int32 overflow for every tiling and permutation of each 64-lane input.
For each of the 32 values `b` at key 12, `row_effect` proves that the
host result minus the guest result equals `b − 132 ≠ 0` for any shared
63 U8 lanes and independent tilings. The Python replay compares both
64-lane dots and all 32 output differences with the Lean fixture.
The proof assumes the recorded Softmax outputs. It does not formalize
the floating-point Softmax implementation.

### Every divergent batch

After `full.py --custom` with the native comparison, use the same output
directory and allow about 1.5 GB of temporary space.

```bash
"$PY" examples/mlas/drift.py --all --output "$OUT" --qemu "$QEMU"
```

[cross.py](cross.py) checks the ordered hashes of the 193 batches on each
path and selects every mismatch. It exposes the three outputs of all 48
`DynamicQuantizeLinear` nodes and the input and output of all six Softmax
nodes. Each diagnostic run must retain the hidden-state hash recorded by
the original execution. The first differing quantizer in graph order
always follows a Softmax. All attention score tensors up to that point
are identical across CPUs. The probabilities differ and the zero point
remains zero. The report is `$OUT/mlas/drift.json`.

| Same graph on two CPUs | Only codes differ | Only scale differs | Both differ | Changed code positions |
|---|---:|---:|---:|---:|
| `recode` | 9 | 4 | 5 | 16 |
| `raw` | 10 | 4 | 1 | 12 |

These are 33 graph–batch comparisons spanning 28 batch indices. At 14 of
the 28 changed code positions, both query and key are unmasked. Counts
include repetitions across graphs. They describe the first divergent
quantizer and do not attribute every downstream difference to one input.

[Boundaries.lean](Boundaries.lean) checks 66 scales against the observed
maximum divided by 255. It also checks 56 quotients, one per CPU for
each changed position. The proof compares exact integer distances to
**every finite binary32 candidate** and enforces even parity on ties.
All 56 recorded codes agree with rounding the quotient to binary32, then
rounding to the nearest integer with ties to even. Direct integer rounding
of the exact ratio disagrees in 13 cases.

For both graphs at batch 111, layer 0, head 1, query 9, key 17, the exact
ratios are 54,739,784 / 8,421,505 and 54,739,788 / 8,421,505. Both are
just above 6.5. The guest ratio rounds to exactly 6.5 in binary32, then
to code 6. The native ratio rounds to the next binary32 value and yields
code 7. `double_rounding` proves these calculations from the captured bits.
The proof checks candidate quotients supplied by the replay script.
It assumes the captured Softmax values and leaves their computation,
the extraction of tensor values and the search for maxima to the runtime
and Python.

### Independent replay

For an independent check, run `python3 examples/mlas/check_proof.py`
with `leanchecker`, `leanexport` and `nanoda_bin` available under `lake env`.
The 39 exported roots cover `threshold`, `captured_exact`, `row_effect`,
binary32 rounding, the local pair and permutation bounds, the
[captured column checker](Projection.lean), the [single-pair defect](OnePair.lean),
[partial corrections and single-cell changes](Correction.lean),
[answer-token selection proofs](Choices.lean) and the
[greedy and streaming theorems](../../Quantization/Greedy.lean).
The script replays their dependencies without loading any model.
