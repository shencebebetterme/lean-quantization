# MiniLM on the stock ONNX Runtime CPU provider

[简体中文](README.zh-CN.md)

The same [signed INT8 MiniLM graph](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/blob/1110a243fdf4706b3f48f1d95db1a4f5529b4d41/onnx/model_qint8_avx512_vnni.onnx)
runs in the unmodified ORT 1.24.4 Linux x86-64 wheel on an AMD EPYC 9654
and under [QEMU Linux user mode](https://www.qemu.org/docs/master/user/main.html)
with a Haswell-v2 CPU. The publisher targets AVX-512 VNNI. Running that
file with only AVX2 and FMA exposes a [documented saturation hazard](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html#data-type-selection).
The guest executes the wheel's MLAS code by translation. These results
establish numerical behavior on this workload. They do not measure physical
Haswell performance.

## Reproduce

Run from the repository root on Linux x86-64 with Bash, GCC/G++, binutils,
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

## A separate floating-point effect

First-batch agreement does not extend to all batches across CPU profiles.
On a VNNI host, replay the same `recode` graph twice on test rows 544–559.

```bash
lake --wfail build Quantization.Linear.Bounds Quantization.Rounding
lake env lean -DwarningAsError=true examples/mlas/Softmax.lean
"$PY" examples/mlas/drift.py --output "$OUT" --qemu "$QEMU"
```

[drift.py](drift.py) checks bitwise equality of the Softmax inputs, scales
and zero points in layers 0–4. The probabilities differ. Layer 4 has a
single changed quantized code at unmasked test row 545, head 10, query 14,
key 12 (zero-based). With scale `0x3b7f5fa1` the adjacent binary32 values
`0x3d378cbb` and `0x3d378cbc` yield codes 11 and 12. The next U8×U8 dot in
column 0 gives 1,492 and 1,516.

[Softmax.lean](Softmax.lean) starts at those captured bits. It checks both
exact-ratio rounding and correctly rounded binary32 division followed by
round-to-nearest-even, then proves the resulting two dots and absence of
int32 overflow for every tiling and permutation of each 64-lane input.
The Python replay compares every captured lane with the Lean export.
The proof assumes the recorded Softmax outputs. It does not formalize
the floating-point Softmax implementation.
