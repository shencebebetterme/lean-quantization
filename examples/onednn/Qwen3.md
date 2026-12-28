# Folding 28 Qwen3 activation gathers into the producing weights

[简体中文](Qwen3.zh-CN.md) · [Deployment verifier](q3proof.py) · [Reproduction script](q3fold.py) · [Measurements](evidence/q3fold.json) · [Qwen2.5](Deployment.md) · [Layout theorem](Fold.lean) · [One-cell experiments](Switch.md) · [Offline explorer](index.html)

The [signed deployment plan](../deploy/plans/qwen3.json) for the [published Qwen3-0.6B INT8 export](https://huggingface.co/onnx-community/Qwen3-0.6B-ONNX/blob/79346d370dfae34801d26993fda9ae2372900fd0/onnx/model_int8.onnx) uses four row permutations to keep adjacent U8×S8 products within the signed 16-bit range when added. The 3,072-channel table is private to the down projections in all 28 layers. Moving its permutation into the columns of 56 gate and up producers eliminates 28 activation gathers. ONNX Runtime then fuses dynamic quantization with all 28 down projections.

## What the two checks cover

The [decoder checker](../deploy/README.md) first reopens the explicit repair and checks 440,401,920 signed weight bytes at 196 projections against the original model. The [folding pass](fold.py) consumes this verified export. For each block its two producers must share a quantized input, use scalar scaling and have the expected private consumers. The checker rejects altered wiring and side exits.

The [Lean producer checker](fold_proof.py) then compares 57,344 rows of 3,072 columns, covering **176,160,768 bytes** of reordered matrices. It uses the exact table whose row permutation was checked on all 28 consumer weights. The table moves 34 entries. The other three tables remain. Nanoda rechecks the same eight [theorem roots](Fold.lean) used for Qwen2.5. A negative test flips a byte of an unmoved channel in the final row and requires rejection.

The checkpoint already uses ONNX Runtime extensions, including `SimplifiedLayerNormalization` in the default domain of an opset-14 graph. The deployment checker enforces its ORT profile. CPU session creation validates operator resolution and types for the transformed graph. This export needs an extension-aware runtime. It does not need a custom kernel library for ordinary ORT execution.

## Measured execution

| ONNX Runtime CPU 1.24.4 | Original | Explicit layout | Folded layout |
|---|---:|---:|---:|
| Nodes after full optimization | 638 | 806 | 750 |
| Layout gathers | 0 | 112 | 84 |
| All Gather nodes | 3 | 115 | 87 |
| DynamicQuantizeLinear | 56 | 112 | 84 |
| MatMulIntegerToFloat | 138 | 194 | 166 |
| DynamicQuantizeMatMul | 56 | 0 | 28 |

Each optimized graph produced **392** CPU projection events over the 19-token prefill and first decode, including 56 down-projection events. The [audit](../mlas/qfusion.py) binds each projection's activation, optional permutation, weight, scale and offset before and after optimization. The removed logical U8 results total 86,016 bytes per token, or 1,634,304 bytes during prefill. Actual memory traffic depends on buffer reuse.

With thinking disabled, the [capital prompt](../mlas/QWEN3.md) generates “The capital of France is Paris.” including eight tokens with the stop marker. A separate WikiText-2 block tests 128 next-token decisions. Every run checks the complete logits and KV cache hashes against [recorded controls](../mlas/qwen3.json). The [Lean greedy checker](../mlas/GreedyMain.lean) checks each generated choice and each WikiText winner over 151,936 logits.

- Native ORT with optimization disabled or full optimization matches the original native model.
- Under QEMU Haswell-v2, both optimization levels match the explicitly repaired emulated model. Its floating-point hashes differ from native execution.
- Routing all 196 folded projections to [oneDNN 3.15](kernel.hpp) gives the original native results with both an AVX2 cap and native AVX-512 VNNI. Verbose records show 1,764 matmuls per path across nine calls. They identify `gemm:jit` and `brg_matmul:avx512_core_vnni`, respectively. Every folded pair passed the saturation test. The uniform bound on a centered accumulator is 7,669,380.

## Paired latency

| Phase | Explicit median | Folded median | Paired median | Paired p10 to p90 | Faster pairs |
|---|---:|---:|---:|---:|---:|
| 19-token prefill | 331.07 ms | 315.59 ms | −4.04% | −9.74% to −0.36% | 73/80 |
| One-token decode | 105.86 ms | 104.31 ms | −0.97% | −3.72% to +7.36% | 53/80 |

Prefill improved in both rounds, with paired medians of −4.51% and −3.93%. The decode effect was smaller and more variable.

The [timer](deploy.py) uses optimized, uninstrumented ORT sessions on one logical CPU of a shared AMD EPYC 9654. Each phase has two rounds with opposite construction orders, four warm-up pairs per round and 80 measured pairs in total. Calls alternate within pairs. Decode always feeds token 785 with the same 19-token cache. Percentage changes use each pair's explicit time as the denominator. Timing excludes model load and covers complete CPU inference, including logits and all KV outputs. The oneDNN and emulated runs measure correctness.

## Export and verify a deployment artifact

Use the repository toolchain, CPython 3.13 and a new output directory. The export step builds and runs both Lean checks. It fetches the [pinned files](../deploy/assets.json) and needs ORT to validate the extension graph.

```sh
python -m pip install --only-binary=:all: -r requirements-model.txt onnxruntime==1.24.4
python examples/onednn/q3proof.py --cache .work/qwen-cache --output .work/q3-export
python examples/onednn/q3proof.py --cache .work/qwen-cache --offline \
  --candidate .work/q3-export/folded.onnx --report .work/q3-accepted.json
```

The [deployment verifier](q3proof.py) snapshots the supplied self-contained file, regenerates the explicit graph from the pinned source and four tables in a temporary directory, and checks nodes, interfaces, constants, weight rows and producer columns. It can check a file from another machine offline. Session creation resolves operators and types, with no custom library or inference needed. A negative test changed one bit of the final weight byte in the first gate projection and was rejected.

## Reproduce inference and timing

For the full recorded configuration, [build oneDNN](README.md) and follow the [QEMU setup](../mlas/README.md). Use a native AVX-512 VNNI host without AMX for these references.

```sh
python -m pip install --only-binary=:all: pyarrow==23.0.1 tokenizers==0.22.2
python examples/onednn/q3fold.py --cache .work/qwen-cache --output .work/q3-fold \
  --onednn-prefix .work/onednn-3.15/install --qemu /path/to/qemu-x86_64 --pairs 80
python examples/onednn/q3proof.py --cache .work/qwen-cache --offline --engine dnnl \
  --candidate .work/q3-fold/dnnl.onnx --report .work/q3-dnnl-accepted.json
```

The final command checks the oneDNN artifact separately. It requires all 196 projections to use the specified custom registration, rejects mixed registrations and restores the standard matmul registrations to verify the same folded graph. The runtime tests separately check execution of the plugin.

Omit `--qemu` or `--onednn-prefix` to skip that backend. Use `--offline` after the Qwen3, WikiText and optional build inputs are cached. The output retains `explicit.onnx`, `folded.onnx`, proof records and raw timing pairs. With oneDNN it also contains `dnnl.onnx`, `kernel.so` and both verbose logs. The [formal scope](Deployment.md#formal-boundary) is shared with Qwen2.5. The generation checks above cover this prompt and WikiText block.

## ARC test with seven independent sessions

The [ARC replay](q3arc.py) keeps all 151,936 final scores per question in source order, ARC-Challenge followed by ARC-Easy. The [answer protocol](../arc/README.md#definition-of-one-decision) uses a fresh empty KV cache each time. Both optimization levels have a separate original-model run with four ORT threads.

| ORT optimization | CPU reference | Explicit repair | Folded repair | Direct diagnostic |
|---|---|---|---|---|
| All | Original | ORT | ORT | — |
| Disabled | Original | oneDNN AVX2 | oneDNN AVX2 | oneDNN AVX2 |

The diagnostic recreates the pinned direct AVX2 graph, checks its bytes, then changes only the operator registration to route the original operands through oneDNN. This deliberately exercises the adjacent-pair contract on unmodified weights. It requires a custom operator and an AVX2 cap. The [log reader](arc_capture.py) checks the descriptors of each of the 196 JIT matmuls per question, including the current token count.

Two checks use the same full row. [Choices.lean](../mlas/Choices.lean) extracts only allowed answers in answer order. [qgreedy](../../Quantization/Greedy.lean) scans the entire vocabulary in ID order. The [tie theorem](ChoiceScope.lean) explains how a legal vocabulary winner can differ from the forced answer. An earlier answer must have exactly the same score and a larger vocabulary ID. The unrestricted next token is a separate diagnostic. ARC accuracy uses only the forced answer.

### Full test results

The [seven-session report](evidence/q3arc.json) covers **3,548 questions** and 208,360 input tokens. Across all prompts the shapes include 127 distinct sequence lengths between 25 and 196. Every oneDNN session recorded the same sequence of **695,408** `gemm:jit` matmul descriptors, totaling 2,086,224 calls. Each session saved 539,068,928 final-position binary32 values. Comparing unmodified, explicitly reordered and producer-folded graphs at each optimization level found **zero differing words**. The two independent reference runs also agreed across optimization levels for this workload.

| Split | Questions | Reference and four repairs correct | Direct correct | Forced answers changed | Unrestricted tokens changed |
|---|---:|---:|---:|---:|---:|
| ARC-Challenge | 1,172 | 346 | 344 | 555 | 853 |
| ARC-Easy | 2,376 | 918 | 918 | 1,052 | 1,653 |
| Both | 3,548 | 1,264 | 1,262 | 1,607 | 2,506 |

The direct diagnostic differs from folded oneDNN at 539,068,897 words across all 3,548 rows. Moving from the exact path to the direct one loses 493 correct answers, gains 491 and changes 623 wrong answers to other wrong answers. The **net loss of two** conceals 1,607 changed decisions. On ARC-Easy alone all 334 losses cancel against 334 gains. [An offline experiment](Switch.md) isolates individual integer switches on two of these items.

Both the forced answer and the unrestricted token changed on 1,520 prompts. Only the forced answer changed on 87, only the unrestricted token on 986 and neither on 955. The unrestricted winner was outside the legal answer set on 1,292 exact runs and 1,458 direct runs. No reversed tie was observed. [The paired token IDs](evidence/q3tokens.i32) are two little-endian int32 values per question, folded then direct. The following command uses just Python's standard library to recheck both transitions and the recorded control comparisons against the original ARC records. The raw vocabulary files remain local.

```sh
python3 -S examples/onednn/arc_replay.py
```

### Reproduce the ARC comparison

Start with the oneDNN-enabled `.work/q3-fold` directory above. The small run uses the first two rows of each split. For the complete run, omit `--first 2` and use a new output directory. Allow 20 GiB beyond the existing graphs for seven vocabulary captures, models, temporary files and verbose logs. `--jobs` controls concurrent processes, defaulting to one.

```sh
python examples/onednn/q3arc.py --cache .work/qwen-cache --graphs .work/q3-fold \
  --output .work/q3-arc-four --first 2 --jobs 2
python examples/onednn/q3arc.py --cache .work/qwen-cache --graphs .work/q3-fold \
  --output .work/q3-arc-four --first 2 --verify-only
```

The second command rechecks the local captures offline. It regenerates the two oneDNN controls, compares every vocabulary word to the corresponding reference for each repaired path, reruns both Lean checkers and reconstructs the selected records of [q3.bin](../arc/evidence/q3.bin) from the folded and direct oneDNN paths. The [ARC attribution](../arc/README.md#attribution-and-scope) and the limits of these checks apply here too.

The [full report](evidence/q3arc.json) predates launch-time source stamps, so `capture_sources_sha256` is null. The hashes in `verification_sources_sha256` identify the scripts used to check the saved outputs. The replay used the ARC evaluator and ORT session helper from [revision 66c436a](https://github.com/shencebebetterme/lean-quantization/tree/66c436ac3c48a190ba7f1de8232d20e328bc2214) with the source tracking in [q3arc.py](q3arc.py). New runs check these files at the start and end of every worker and save `capture-sources.json`. Rechecking an existing run retains its recorded capture hashes separately from the replay's own hashes. A run with disabled optimizer passes or a saved optimizer snapshot is outside this comparison.
