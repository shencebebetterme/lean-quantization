# Let Qwen's feed-forward layers emit channels in the required order

[简体中文](Deployment.zh-CN.md) · [Layout theorem](Fold.lean) · [oneDNN measurements](evidence/deployment.json) · [Standard ONNX measurements](evidence/portable.json) · [Why this model needs a repair](Qwen.md) · [Qwen3](Qwen3.md) · [Centered-zero rows](Solo.md)

The [Qwen2.5-0.5B-Instruct INT8 repair](../qwen/) makes 168 integer projections safe for adjacent-pair saturation. It also introduces 96 activation gathers. We removed the 24 widest gathers by changing only the output column order of 48 producers. On the measured EPYC 9654, this reduced full 26-token prefill latency by **4–5% with oneDNN** and **7% with optimized ONNX Runtime** in paired runs. Single-token decoding showed no consistent improvement.

The [standard exporter](portable.py) writes an ONNX model usable without a plugin. We also tested the [oneDNN variant](deploy.py) with a controlled AVX2 cap and native VNNI dispatch.

## What moves

Let `p` be the [4,864-channel index table](../qwen/order-4864.txt), with `p[j]` the original channel at new position `j`. Only 19 entries change. The explicit repair reorders rows of each down projection offline and runs `Gather(axis=-1)` on its U8 input. The [folding pass](fold.py) keeps those reordered rows and moves the activation permutation upstream.

1. In each of 24 SwiGLU blocks, replace the gate and up weight matrices by `gate[:, p]` and `up[:, p]`. Both already have the [896-channel row order](../qwen/order-896.txt).
2. The two producers now emit the desired order. Cast, scalar rescaling, sigmoid and the two pointwise multiplications preserve it. The minimum and maximum over all rows and zero are unchanged, so dynamic quantization can emit bytes in that same order.
3. Connect these bytes directly to the down projection. Remove each redundant Gather and the now unused 38,912-byte index initializer. The 72 width-896 gathers remain. No residual-stream or attention reduction is reordered.

The pass checks single-use weights, consumers of affected intermediates, scalar weight scales, activation zero points and private use of the index table. It rejects unsupported cases such as vector scales or a graph output exposing an intermediate whose order would change. A separate check compares the serialized model's edited columns, remaining tensors, node wiring and interface to the explicit graph.

## What actually ran

With ORT graph optimization disabled, the [plugin](../avx2/kernel.cc) runs one [oneDNN 3.15 matmul](kernel.hpp) per projection. Both graphs use the same library. The producer order is baked into the weights at export. The two instrumented graphs executed **672** real oneDNN CPU matmuls per ISA across prefill and first decode. Verbose output identified `gemm:jit` for AVX2 and `brg_matmul:avx512_core_vnni` for native dispatch.

| ORT CPU profile, layout Gather outputs | Explicit | Folded | Removed |
|---|---:|---:|---:|
| 26-token prefill | 4,712,448 B | 1,677,312 B | 3,035,136 B |
| One-token decode | 181,248 B | 64,512 B | 116,736 B |

These are sums of actual logical output sizes, down **64.4%**. They exclude embedding lookups. Peak allocator usage and DRAM traffic depend on reuse and caching.

The second experiment uses only standard ONNX operators and enables `ORT_ENABLE_ALL` in ONNX Runtime CPU 1.24.4. The optimizer can now fuse dynamic quantization with each down projection. The [projection audit](../mlas/qfusion.py) compares all 168 input names, index tables, weights, scales and zero points before and after optimization. We also match every projection in each optimized graph to two CPU profile events, one for each call.

| Optimized graph | Nodes | Gather, all types | DynamicQuantizeLinear | MatMulIntegerToFloat | DynamicQuantizeMatMul |
|---|---:|---:|---:|---:|---:|
| Original checkpoint | 2,237 | 295 | 48 | 118 | 48 |
| Explicit repair | 2,381 | 391 | 96 | 166 | 0 |
| Folded repair | 2,333 | 367 | 72 | 142 | 24 |

The 24 newly fused nodes are all `com.microsoft::DynamicQuantizeMatMul` in ORT's internal graph. Both saved inputs use only standard ONNX operators. The optimized machine-specific graphs are discarded after inspection.

## Accuracy

- On the [capital question](Qwen.md), each oneDNN path checks seven tensors per block on prefill and first decode. These include gate and up i32 outputs, the floating-point product, both quantization scalars, the exact down input bytes and the down i32 output. The first three tensors are compared in the new order. All **13,188,192** elements match bit for bit across the two layouts. Logits and all 48 cache buffers match the [unmodified ORT capture](evidence/qwen.json).
- The [same workload](../qwen/decode.py) has one fixed question and 127 BANKING77 prompts, 5,477 prefill tokens and a budget of 16 generated tokens. With optimizations disabled, the stock model produced **1,760 tokens**, ending 59 responses within the budget. Both layouts on both oneDNN paths matched every generated token and every logit and cache digest. The [Lean greedy checker](../mlas/GreedyMain.lean) independently checked all 1,760 choices from the original model's final-position logits.
- In the standard ONNX experiment both repairs matched the original on all 128 prompts **within each optimization level**, including all logit and cache digests. Changing only the original session from disabled to full optimizations changed token sequences for **117 of 128** prompts and both digests on all 128. Total tokens rose from 1,760 to 1,785. Both runs ended 59 responses within budget. The [single-score experiment](Optimizer.md) isolates a one-byte change for the first BANKING77 prompt. Its controls distinguish pass settings from interventions on an individual output.

On a Linux user-mode [QEMU Haswell-v2 guest](evidence/guest.json) without VNNI, the folded ONNX model returned “The capital of France is Paris.” with both optimization settings. All generation and 128-position WikiText logits and cache hashes matched the [independently recorded explicit repair](../mlas/QWEN.md) under the corresponding setting. Lean checked the eight generated decisions and 128 teacher-forced choices in each run. The guest exercised the stock ORT wheel. Emulation provides a numerical check only.

## End-to-end timing

The two latency columns show median wall time for a complete `session.run`, including all logits and cache outputs. Each pair ran the explicit and folded graphs on the same inputs. Percentage changes are calculated **within pairs** as `100 × (folded / explicit − 1)`. Their median can differ from a ratio of the two marginal medians.

| CPU path | Phase | Explicit ms | Folded ms | Paired median | Paired p10 to p90 | Faster pairs |
|---|---|---:|---:|---:|---:|---:|
| oneDNN AVX2 cap | Prefill | 517.62 | 490.46 | −3.97% | −5.90 to −2.16% | 38/40 |
| oneDNN native VNNI | Prefill | 402.00 | 380.88 | −4.97% | −6.83 to −2.57% | 38/40 |
| Standard ORT, all optimizations | Prefill | 629.90 | 589.12 | −6.96% | −10.80 to −3.01% | 40/40 |
| oneDNN AVX2 cap | Decode | 220.68 | 221.76 | +0.07% | −1.72 to +3.31% | 19/40 |
| oneDNN native VNNI | Decode | 191.28 | 189.74 | −0.47% | −2.77 to +1.53% | 24/40 |
| Standard ORT, all optimizations | Decode | 187.46 | 186.14 | −0.45% | −8.43 to +8.33% | 23/40 |

The [timer](deploy.py) pins the single inference thread to one logical CPU (110 here), reverses session construction order between two rounds and alternates call order within rounds. Each round has four warm-up pairs and 20 measured pairs per phase. Decode uses token 785 and the same 26-token cache. Checks run outside the timer. Sessions are uninstrumented and already loaded. Generation accuracy uses four ORT threads separately. This shared host had other workloads. Compare layouts **within each row**. Absolute times from separate runs cannot rank providers.

## Formal boundary

[Fold.lean](Fold.lean) proves that a checked column permutation preserves pair safety, gives the permuted producer dots and commutes with pointwise arithmetic and a quantizer determined by the batch extrema and current value. `OneDNN.Fold.fused` composes these facts with the [row-layout verifier](../../Quantization/Pair/Order.lean) to justify the direct, compensated saturating down projection under any order of widened pieces.

The [driver](fold_proof.py) checks 357,826,560 row-layout bytes and **209,190,912** producer bytes. The latter are the 48 gate and up matrices stacked into 43,008 rows. Flipping the first byte of the last row, an unmoved channel, causes rejection. Nanoda independently rechecked eight theorem roots. The ONNX reader, extraction of those bytes, execution of the compiled checkers and physical CPU behavior remain outside the kernel proof. The pointwise and quantization functions must be deterministic as modeled. Actual floating-point implementation behavior is tested on the stated inputs.

## Check a model before deployment

The [standalone verifier](fold_proof.py) accepts the actual folded file. It snapshots that file, reconstructs the explicit graph from the pinned checkpoint, compares the graph and checks both sets of tensor bytes with Lean. Only NumPy, ONNX and the repository toolchain are needed. This check covers the two self-contained Qwen exports above. For other model families see the [decoder deployment guide](../deploy/).

```sh
python -m pip install --only-binary=:all: -r requirements-model.txt
python examples/onednn/fold_proof.py /path/to/folded.onnx \
  --cache .work/qwen-cache --report .work/release.json
```

Use a fresh report path. Add `--engine dnnl` for the oneDNN export and `--offline` for a populated cache. Compare the report's `candidate_sha256` with the file you will serve. The check runs independently of the plugin and the CPU backend. Both recorded exports passed. Flipping the last byte of the first layer's gate matrix in a copy of the standard export caused rejection. The checker refuses external initializers without opening their data files.

## Reproduce

From the repository root, use CPython 3.13, a fresh output directory per command and the repository's Lean toolchain for `--lean`. The checked standard export requires no oneDNN build.

```sh
python -m pip install --only-binary=:all: -r requirements-model.txt \
  onnxruntime==1.24.4 pyarrow==23.0.1 tokenizers==0.22.2
cache=.work/qwen-cache
python examples/onednn/portable.py --cache "$cache" --output .work/standard \
  --export-only --lean
```

Load `.work/standard/folded.onnx` with the standard CPU provider. `--export-only` skips inference. Omit `--lean` for graph export and Python checks only. For full measurements use a Linux x86-64 reference host with native VNNI dispatch and [build oneDNN](README.md) before the second command. The oneDNN graph additionally needs the generated `kernel.so`.

```sh
python examples/onednn/portable.py --cache "$cache" --output .work/ort-deploy \
  --lean --prompts 128 --workers 3 --pairs 40
python examples/onednn/deploy.py --cache "$cache" --output .work/dnnl-deploy \
  --lean --prompts 128 --isa avx2 native --pairs 40
```

Both scripts accept `--offline` after the [pinned files](../avx2/assets.json) are cached. Set `--cpu` to a permitted logical CPU. The smaller `--prompts 1 --pairs 4` exercises every stage. `--workers` only parallelizes independent ORT correctness runs. Each exported model takes about 512 MB. The checked export peaked near 4 GB of RAM here. The JSON reports retain model hashes, counts and raw timing pairs. Keep generated weights and profiling artifacts local. The [small CI fixture](fold_test.py) tests the transformation and optimizer with no download.

For the [guest check](guest.py) obtain the pinned QEMU binary from the [MLAS setup](../mlas/README.md#reproduce) and set `QEMU` to its path. It runs the standard exported model with optimizations disabled and at ORT's default level in separate processes.

```sh
python examples/onednn/guest.py --cache "$cache" --graph .work/standard/folded.onnx \
  --qemu "$QEMU" --output .work/folded-guest --jobs 2
```
