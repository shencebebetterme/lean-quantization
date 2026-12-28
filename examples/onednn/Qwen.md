# Follow an AVX2 output write in Qwen2.5

[中文说明](Qwen.zh-CN.md) · [oneDNN setup](README.md) · [Register and memory evidence](evidence/qwen.json) · [336 projection records](evidence/qwen.projections.tsv) · [Decoder experiment](../qwen/) · [Folded layout and timings](Deployment.md)

Two input bytes equal the zero point. They contribute zero to a centered dot, yet the AVX2 kernel adds **1,134** to the result. A hardware watchpoint caught the output changing from **6 to 1,140** during this tile. The default VNNI path returned 6.

## The experiment

We exposed all 168 constant-weight MatMulInteger nodes of [Qwen2.5-0.5B-Instruct INT8](https://huggingface.co/onnx-community/Qwen2.5-0.5B-Instruct/blob/22942cb7d7ba4cc81bb4673549ca4d4614469b5e/onnx/model_int8.onnx) in ONNX Runtime CPU 1.24.4 with graph optimizations disabled. The [decoder](../qwen/decode.py) encodes “What is the capital of France?” with its chat template. The 26-token prefill selects token 785. The next call consumes that token and all 48 cached key/value tensors, checks that the past remains unchanged and selects token 6,722.

Each projection is measured independently on the original reference activations. An i64 computation must match every exposed ORT i32 value. The same [oneDNN kernel](kernel.hpp) is then run in separate processes, under an AVX2 cap and with native dispatch. This isolates local arithmetic. The [intervention experiment](../qwen/isolate.py) separately measures downstream effects on generation.

| Phase | i32 outputs | Modeled clipped words | Direct AVX2 differences | Affected nodes | Largest absolute error |
|---|---:|---:|---:|---:|---:|
| Prefill | 7,907,328 | 304 | 56 | 6 | 23,115 |
| First decode | 304,128 | 24 | 7 | 5 | 7,268 |

The AVX2 saturation model matches every output. Direct VNNI, sparse repair and split activations all have **zero differences**. Many clipped words can feed one result. Layer 21's attention output projection alone accounts for 274 clipped words and 26 changed outputs in prefill.

The 168 matrices contain 357,826,560 signed weights and 715 unsafe adjacent pairs. For three columns, 255 times the L1 norm exceeds 2²⁴. The [tight uniform bound](Accumulator.lean) uses the larger of the positive and negative masses. The largest across all 304,128 columns is 36,856, giving a bound of **9,398,280**. Lean proves both attainability and exact binary32 representability throughout the permitted range. This bound addresses integer precision during conversion. Saturation still needs a separate check.

## The write at row 25, column 62

At graph node 630, `/model/layers.3/mlp/down_proj/MatMul_quant`, K is 4,864 and the activation zero point is 253. This matrix has one unsafe pair. The following indices start at zero.

| Quantity | AVX2 | VNNI |
|---|---:|---:|
| Activations at K = 2244..2247 | 253, 253, 253, 253 | 253, 253, 253, 253 |
| Weights in column 62 | −2, 4, −7, −127 | −2, 4, −7, −127 |
| K origin of the current accumulator | 1,920 | 2,048 |
| Before the four-byte dot | 8,349 | 14,927 |
| Four-byte contribution | −32,262 | −33,396 |
| After the dot | −23,913 | −18,469 |
| Full raw dot | −60,339 | −61,473 |
| Subtract `253 × (−243)` | 1,140 | 6 |

The word sums are 506 and −33,902. VPMADDUBSW clips the second to −32,768 before the kernel subtracts the zero-point correction. Changing −127 to −121 puts that pair on the safety threshold. The centered residual is `(253−253) × (−6) = 0`.

```asm
# AVX2, lane 6
vpmaddubsw ymm6,ymm3,ymm1
vpmaddwd   ymm6,ymm7,ymm6
vpaddd     ymm13,ymm13,ymm6
# Later, at offset 0x14b6
vmovdqu    YMMWORD PTR [rbx+r11*1+0x20],ymm0

# VNNI, lane 14
vpdpbusd   zmm24,zmm0,zmm4
# Later, at offset 0x1040
vmovups    ZMMWORD PTR [r14+0xec0],zmm24
```

The four input values occur in many rows. To identify the output, [the debugger](trace_jit.py) records the source, weight, destination and zero-point handles at `dnnl_memory_create_v2`. It checks the full source and weight buffers and watches byte offset `4 × (25 × 896 + 62) = 89,848` of the destination after the dot. The first changing store must reach this address with the observed vector lane. Both the dot and store bytes must match the kernel dumped without a debugger.

- AVX2 already has 6 at this address. The next changing store writes 1,140.
- VNNI has the raw prefix −22,005 at K=2,048. Further writes give −58,184 and −40,727 at K=3,072 and 4,096. Final compensation gives 6.
- The debugger hashes the full destination as the primitive returns control to the caller. This must match the independently recorded direct output.

## Replay

Follow the [CPU build instructions](README.md) first. Use a reference host that runs the published checkpoint exactly and dispatches to VNNI. Run from the repository root.

```sh
python -m pip install --only-binary=:all: -r requirements-model.txt \
  onnxruntime==1.24.4 pyarrow==23.0.1 tokenizers==0.22.2
python examples/onednn/check.py --qwen .work/qwen-cache --isa avx2 native \
  --lean --report .work/qwen.json --artifacts .work/qwen-jit
lake --wfail build Quantization.Pair.Head Quantization.Pair.Scalar
lake env lean -DwarningAsError=true examples/onednn/Accumulator.lean
```

The [manifest](../avx2/assets.json) pins about 520 MB of downloads. Use `--offline` to require cached inputs. The report has a companion `.projections.tsv` containing node-level counts and input/output digests. Use a fresh directory for optional JIT artifacts. They include model data in the generated Lean file. Keep these files local.

- Omit `--lean` to run numerical and disassembly checks. Use `--trace` for the three instruction traces and watchpoint without a proof. Tracing requires Linux x86-64, GDB with Python and ctypes, permission to debug the child, and matching kernel layouts. The EPYC host uses CPUID-derived XSAVE offsets to read high ZMM lanes correctly.
- With `--lean`, [the generator](qwen_proof.py) checks complete 896-, 4,864- and 896-byte dots, the recorded instruction bytes, the live register transitions and the watched writes. Nine theorem roots are exported and rechecked by Nanoda. The first two dots are prefill attention output and the down projection. The third is the first decode query projection, where 37,200 clips to 32,767. Together these include the first affected projection in each phase.
- The proof begins with the captured literals. Host code establishes buffer identity, instruction decoding, the connection to the model and physical execution. The [synthetic edge tests](evidence/layout.json) check all thirty combinations of M ∈ {1, 26, 29, 64, 128}, K ∈ {896, 4864} and N ∈ {128, 896, 4864} separately.

## Run the whole decoder with reordered producers

The [deployment driver](deploy.py) folds the 24 widest activation gathers into the gate and up weights of the preceding SwiGLU blocks. Both the explicit and folded repairs matched the stock model on 128 prompts and all 1,760 greedy decisions with both oneDNN dispatch settings. [The report](evidence/deployment.json) includes the row and column checks, internal tensor hashes, execution counts and paired timings.

```sh
python examples/onednn/deploy.py --cache .work/qwen-cache --output .work/dnnl-quick \
  --lean --isa avx2 native --prompts 1 --pairs 4
```
