# Follow a MiniLM dot product through the oneDNN JIT

[中文说明](README.zh-CN.md) · [MiniLM evidence](evidence/minilm.json) · [Exhaustive byte test](evidence/domain.json) · [Tile boundaries](evidence/layout.json) · [Qwen write watchpoint](Qwen.md) · [Deploy Qwen](Deployment.md) · [Qwen attention](Optimizer.md) · [Whole-model experiment](../avx2/) · [Qwen3](Qwen3.md) · [One-cell experiments](Switch.md) · [Offline explorer](index.html) · [Centered-zero rows](Solo.md)

The first query projection of MiniLM produces **−16,966** for the first CLS token at column 17. Under an AVX2 cap, oneDNN produces **−13,813**. A debugger caught the entire difference of 3,153 in one signed 16-bit intermediate. Both repairs recover the exact output.

We deliberately ran [the publisher's VNNI-targeted checkpoint](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/blob/1110a243fdf4706b3f48f1d95db1a4f5529b4d41/onnx/model_qint8_avx512_vnni.onnx) with two dispatch settings on an AMD EPYC 9654. [oneDNN documents this saturation risk](https://github.com/uxlfoundation/oneDNN/blob/v3.15/doc/advanced_topics/int8_computations.md) and asks callers to choose compatible quantization ranges. This is a controlled portability experiment. The default oneDNN path on this host used VNNI.

## Results on 36 real projections

The first 16 [BANKING77 test examples](https://huggingface.co/datasets/PolyAI/banking77/tree/1846984189f2bc0ac51c6fc3a600fa9e1714e0c6) were padded to 64 tokens. ONNX Runtime CPU 1.24.4, with graph optimizations disabled, exposed the inputs, zero points and i32 outputs of all 36 constant-weight MatMulInteger nodes. We left the 12 dynamic products outside this test. A separate i64 computation checked every baseline output.

| oneDNN 3.15.0 path | Implementation | Direct differences | Sparse repair | Split activations |
|---|---|---:|---:|---:|
| AVX2 cap | `gemm:jit` | 36,920 | 0 | 0 |
| No cap | `brg_matmul:avx512_core_vnni` | 0 | 0 | 0 |

- **21,233,664** outputs were checked per path. AVX2 changed outputs in 24 of the 36 projections. The largest absolute error was 15,854.
- **9,409 of 4,396,032** outputs at unmasked positions differed. This count excludes padding and includes special tokens.
- Across 10,616,832 weight bytes, **85,238** adjacent pairs have an absolute signed sum above 128. The sparse repair edits one byte per such pair. These pairs can saturate for some U8 activations.
- The adjacent-pair model predicts **36,949** clipped words and matches every AVX2 output. Multiple clipped words can affect one dot. The test counts words and differing i32 outputs separately.

Each projection receives the same captured input on both paths. For error propagation and classification, the [ONNX Runtime plugin](../avx2/kernel.cc) uses the same [oneDNN wrapper](kernel.hpp) inside the graph.

## The instruction that changed column 17

The four bytes at K indices 96–99 are `[134, 132, 136, 255]`. Their weights in column 17 are `[−31, 17, −26, −127]`. The two raw pair sums are −1,910 and −35,921. The second is below −32,768.

| Stage | AVX2 | VNNI |
|---|---:|---:|
| Accumulator before these four bytes | 17,582 | 17,582 |
| Contribution from these four bytes | −34,678 | −37,831 |
| Accumulator after them | −17,096 | −20,249 |
| Raw dot, all 384 channels | −49,173 | −52,326 |
| After subtracting `136 × (−260)` | −13,813 | −16,966 |

`--trace` reruns the first projection under GDB. It matches the complete JIT kernel by SHA-256 against an [uninstrumented dump](https://github.com/uxlfoundation/oneDNN/blob/v3.15/doc/performance/inspecting_jit.md), matches the input bytes in lane 1, single-steps the dot and checks the returned matrices again. The identical CLS row occurs 16 times. The trace identifies the values and prefix accumulator, without claiming a unique occurrence.

```asm
# AVX2 dump 15, offset 0x6b6
vpmaddubsw ymm6,ymm3,ymm0     # -1910, -32768
vpmaddwd   ymm6,ymm7,ymm6     # -34678
vpaddd     ymm8,ymm8,ymm6     # -17096

# VNNI dump 0, offset 0x30c
vpdpbusd   zmm14,zmm0,zmm6    # -20249
```

The ordinary check verifies the verbose execution records, row-major descriptors, runtime source zero point and emitted dot instructions. Each `dispatch` entry retains oneDNN's execution record for its shape with the elapsed time removed. An emitted kernel can go unused. The optional [debugger check](trace_jit.py) additionally requires the matching live instruction during the first unmodified matmul.

## Run locally

Use Linux x86-64 with AVX2, a C++17 compiler, CMake, Make, GNU binutils, curl, tar, sha256sum and Python. We tested GCC 11.5, CMake 3.26.5, binutils 2.35.2 and CPython 3.13. Run from the repository root.

```sh
python3 -m venv .work/dnnl-env
source .work/dnnl-env/bin/activate
python -m pip install --only-binary=:all: numpy==2.1.3
python examples/onednn/test.py
JOBS=4 examples/onednn/build.sh
python examples/onednn/check.py
LF_DNNL_RUNNER=.work/onednn-3.15/matmul python examples/onednn/test.py
```

[build.sh](build.sh) checks the [v3.15](https://github.com/uxlfoundation/oneDNN/releases/tag/v3.15) source archive by SHA-256 and builds CPU-only sequential inference under `.work/onednn-3.15/`. To choose another directory, pass it to the script and use `--runner DIR/matmul`. The default demo needs no model. It checks 256 outputs including 11 AVX2 differences, two saturation directions and exact threshold pairs.

The first [test run](test.py) needs only NumPy. It recomputes the domain counts, checks the saved trace arithmetic and report totals, and tests the integer reference on adversarial cases. With `LF_DNNL_RUNNER` set, the tests also exercise the CPU backend and reject malformed binary inputs.

Each ISA runs in a fresh process. The default is `--isa avx2`. Add `native` for a host that dispatches to a VNNI matmul. For an AMX host, `--isa avx2 vnni` requests the [AVX512_CORE_VNNI cap](https://github.com/uxlfoundation/oneDNN/blob/v3.15/doc/performance/dispatcher_control.md). Both VNNI settings require an implementation name containing `vnni` and a VPDPBUSD instruction in the JIT dump.

### When pairs restart at tile boundaries

At K=258 the AVX2 kernel reduces two tiles of 129 bytes each. The pair at indices 129 and 130 crosses two global pairs. With weights 127 at those positions and zeros elsewhere, the global repair leaves both bytes unchanged. For activations 255 and zero point 136, the exact value is 30,226. The unguarded result is −1,777.

For the sequential row-major AVX2 path, [oneDNN's blocking parameters](https://github.com/uxlfoundation/oneDNN/blob/v3.15/src/cpu/x64/gemm/gemm_info.cpp#L247-L255) and [tile selection](https://github.com/uxlfoundation/oneDNN/blob/v3.15/src/cpu/x64/gemm/gemm_driver.cpp#L189-L212) give a single tile at K ≤ 256, two equal tiles for even K between 256 and 768, and tiles of up to 384 thereafter. [Blocking.lean](Blocking.lean) proves that for positive even K the global pairing is exact **iff K ≤ 256, K ≥ 768 or 4 divides K**. It also proves that restarting the repair in each tile and leaving a final singleton alone restores the exact dot for any partition.

```sh
python examples/onednn/check.py --layout --isa avx2 native --report .work/layout.json
lake --wfail build Quantization.Pair.Scalar
lake env lean -DwarningAsError=true examples/onednn/Blocking.lean
```

The probe places two equal extreme weights in each column and shifts them across every possible adjacent edge. The [measured ranges](evidence/layout.json) are inclusive with stride two. For K=258 the starts are 0..126 and 129..255. A global repair misses **64 of 128** saturated outputs. Across 14 boundary shapes it misses 575. The tile-aware repair misses zero. The probe also checks all three MiniLM shapes and 30 shapes drawn from Qwen dimensions with synthetic inputs. Both repair plans agree on all 33 of these shapes.

### Exhaustive CPU test

```sh
python examples/onednn/check.py --domain --isa avx2 native --report .work/domain.json
```

At K=2 and source zero point 136 the runner crosses all 65,536 U8 pairs with all 65,536 S8 pairs in 128-row tiles. Both direct and sparse oneDNN computations are checked at each of **4,294,967,296** combinations. AVX2 changes **153,563,371** dots, comprising 78,847,501 below the lower limit and 74,715,870 above the upper limit. Direct VNNI and both sparse paths match every exact dot. An independent [count](reference.py) solves for the first clipping value of the second activation given the other three bytes. These are uniform-domain counts at a single zero point.

### Capture the first batch

```sh
python -m pip install --only-binary=:all: -r requirements-model.txt \
  onnxruntime==1.24.4 pyarrow==23.0.1 tokenizers==0.22.2
cache=.work/minilm-cache
out=.work/minilm-capture
python examples/avx2/run.py capture --cache "$cache" --output "$out"
```

The [input manifest](../avx2/assets.json) pins the public model, tokenizer and data. The capture includes the 1,024-row query projection in `sample.npz` and the model inputs in `ids.npz`.

### Check the certificate without oneDNN or GDB

```sh
python examples/onednn/certificate.py --input "$out/sample.npz"
```

With the sample, NumPy and the repository's Elan toolchain, you can replay the seven published theorem roots without AVX-512. The script checks the input and reference digests, reconstructs the ten observed output rows from the integer model and inserts the saved register trace. It requires the SHA-256 of the entire generated Lean file to match the one from the live run **before** calling Lean and Nanoda. This procedure verifies the stored certificate. It makes no new hardware measurement.

### Run both JIT paths and generate a new certificate

```sh
model="$cache/mini/onnx/model_qint8_avx512_vnni.onnx"
python examples/onednn/check.py --input "$out/sample.npz" --isa avx2 native
python examples/onednn/check.py --model "$model" --input "$out/ids.npz" \
  --isa avx2 native --lean --report .work/minilm-jit.json --artifacts .work/jit-dumps
```

Use a fresh artifacts directory. It receives per-run verbose logs and JIT dumps. With `--lean` it also receives `Capture.lean`, which contains the first activation row and the query weights. Keep generated data local.

- The model run requires a host whose ONNX Runtime CPU path agrees with the i64 reference for this checkpoint. It stops at the first disagreement. On an AVX2-only host, run the demo or supply a projection captured on the reference host and use `--isa avx2`.
- Omit `--lean` for numerical checks and disassembly alone. Use `--trace` for live registers without the proof. Both tracing modes require GDB with Python support, permission to debug a child process and this particular input and JIT layout. The recorded run used GDB 10.2. Layout changes can prevent a match.
- `--lean` implies tracing and needs Elan with the repository toolchain. [The generator](certificate.py) packs the 384 activation bytes and 384 weight columns in K order, then checks the 384 reference outputs and five observations per ISA. [Replay.lean](Replay.lean) proves the compensation and both repairs using [the pair lemmas](../../Quantization/Pair/Scalar.lean). Lean checks that exactly **20 of 384** first-CLS outputs change, including the measured column-17 trace. Nanoda independently checks the exported theorem roots. Allow several minutes.
- The proof starts at the captured literals. It checks the recorded instruction bytes against two fixed sequences and the numerical register transitions against integer formulas. Debugger access, register selection, x86 decoding, model parsing and execution remain empirical trust boundaries.

## Inject your own projection

Pass `--input case.npz` alone for an arbitrary projection. This example uses a nonzero source zero point even when the centered products fit easily in i32.

```python
import numpy as np

a = np.full((8, 64), 255, np.uint8)
b = np.zeros((64, 32), np.int8)
b[:2] = 127
np.savez("case.npz", a=a, b=b, a_zero=np.uint8(136), b_zero=np.int8(0),
         expected=(a.astype(np.int32) - 136) @ b.astype(np.int32))
```

Run `python examples/onednn/check.py --input case.npz`. Expect all 256 direct AVX2 outputs to differ and both repairs to agree exactly.

`a` is U8 with shape `[...,K]` and at least two axes. Its leading axes flatten into M. `b` is S8 `[K,N]`, `a_zero` is a scalar U8 and `b_zero` is all-zero S8, scalar or `[N]`. Optional `expected` is i32 `[...,N]`. The runner requires positive sizes, even K and at most 2²⁴ elements in each supplied matrix. For each column, let P be the sum of the positive weights and N₋ the absolute sum of the negative weights. The check requires `255 × max(P,N₋) ≤ 2²⁴`. [Accumulator.lean](Accumulator.lean) proves the bound is tight over all U8 activations and shared U8 zero points. It constructs exact finite binary32 encodings for integers in this range.

For each pair `(b,c)` inside a tile, [the repair](matmul.cpp) sets `e = b+c − clip(b+c, −128, 128)`. It sends `(b,c−e)` to oneDNN and adds `(a_second−z) × e` in i32. The first projection uses 1,699 edits. For column 17, four residuals add −2,985 to the guarded result of −13,981. The second repair splits both the activation and its zero point into low seven bits and the high bit, runs two unmodified-weight matmuls and combines the results as `low + 128 × high`.
