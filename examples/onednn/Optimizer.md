# How one attention score changes a Qwen token

[简体中文](Optimizer.zh-CN.md) · [Measurements and top five logits](evidence/optimizer.json) · [Experiment](optimizer.py) · [Arithmetic](Threshold.lean) · [Deployment comparison](Deployment.md)

The first [BANKING77 request in this workload](../qwen/decode.py) takes 36 tokens. With full optimization, Qwen2.5-0.5B-Instruct INT8 begins its answer with **“Certainly”**. Substitute one neighboring float32 score from another compilation of the same model and the first token becomes **“Yes”**. A single byte at the next integer projection reproduces that change. Restoring the byte recovers all 5,469,696 logits and 48 cache tensors bit for bit.

This experiment ran the original checkpoint on ONNX Runtime CPU 1.24.4 with four threads on an AMD EPYC 9654. No plugin, weight rewrite or ISA cap was involved. It isolates one example of sensitivity to floating-point arithmetic in the [128-prompt comparison](Deployment.md#accuracy). The causes of the other sequence differences remain open. Token changes alone say nothing about answer quality.

## Observe the compiler before editing the graph

The [runner](optimizer.py) first loads the model directly, using the same prompt for each session. Disabling individual passes means passing their names to ORT's `disabled_optimizers` option with optimization level `ORT_ENABLE_ALL`.

| Original session | First token | ID |
|---|---|---:|
| Full optimization | Certainly | 95456 |
| Disable `SimplifiedLayerNormFusion` | Yes | 9454 |
| Disable `MatMulScaleFusion` | Of | 2124 |
| Disable both | Yes | 9454 |
| `ORT_DISABLE_ALL` | Yes | 9454 |

Disabling only `QuickGeluFusion`, `MatMulIntegerToFloatFusion` or `DynamicQuantizeMatMulFusion` separately preserves every output byte on this prompt. The [projection audit](../mlas/qfusion.py) checks activation sources, index tables, weights, scales and zero points for all 168 projections in the fully optimized and both-passes-disabled snapshots.

Next, the runner builds a diagnostic graph from those two snapshots. At 48 normalization and 24 attention sites, a `Where` selects between the compiled operator and its alternative subgraph on identical inputs. Further optimization is disabled. All four combinations of the two pass settings reproduce their direct session outputs byte for byte. Changing one site at a time from full optimization changes the first token at seven sites. Six are normalizations. The only attention site is layer 0. Switching that site gives “Yes”, with different logits and caches from globally disabling optimization.

## From one score to one byte

All indices are zero-based. For head 2, query 5 and key 1, ORT's `FusedMatMul` returns `0x43bfe0df`. The alternative uses two input multiplications, a transpose and a matrix multiplication. It returns `0x43bfe0e0`, larger by **2⁻¹⁵**. Only that output cell is switched. The original fused output projection remains in the graph.

| Cells changed from the fully optimized run | Switch all layer 0 scores | Switch that one score |
|---|---:|---:|
| Attention scores | 12,038 | 1 |
| Softmax probabilities | 8,445 | 6 |
| Context floats | 26,868 | 63 |
| U8 codes among 32,256 | 1 | 1 |
| Integer projection outputs | 764 | 764 |
| Scaled projection outputs | 764 | 764 |
| First token | Yes | Yes |

The dynamic scale `s` is `0x3af8da8f` and the zero point is 94 in all three runs. Context row 5, channel 151 moves from `0x3c4a3199` to `0x3c4a3191` for the one-score substitution. The original value is 77/16 local float32 steps above **6.5 × s**. The replacement is 51/16 steps below it. One step here is 2⁻³⁰. Nearest-even rounding and adding 94 give **101 → 100**. With zero weight offset, the old integer projection minus the new one equals weight row 151 across all 896 columns.

For direct inspection, a parallel standard ONNX path exposes `DynamicQuantizeLinear` and `MatMulInteger`. An independent int64 calculation and rescaling check every projection element. Routing through the materialized path preserves the fused outputs. Forcing only code 100 on the original run reproduces the one-score result. Conversely, restoring only 101 after the one-score or whole-site replacement recovers the original logits and caches. These are controlled interventions. ORT normally keeps those intermediate codes inside its fused operator.

The two observed score vectors differ at keys 0 through 4. Key 5 agrees and all later keys are masked. The runner tries **all 32 subsets** of those five changes in the full graph. Twenty runs give “Yes” and twelve give “Certainly”. Three single changes suffice, at keys 1, 3 and 4. Key 1 by itself changes the token. Switching keys 0 and 1 together restores it. In the [JSON](evidence/optimizer.json) each set bit `i` of `combinations[mask].mask` selects the alternative value at key `i`.

## What is checked

- [Threshold.lean](Threshold.lean) and [the generated certificate](threshold.py) use integer multiples of 2⁻¹⁴⁹ and round to a 24-bit significand with ties to even. On the captured 64-element query and six keys, sequential fused multiply-adds reproduce both score vectors. One calculation scales the final dot by `0x3dffffff`. The other first scales each input by `0x3eb504f3`.
- For each of the 32 score vectors, subtract the maximum, evaluate degree-29 and degree-30 exponential polynomials over exact rationals, and round their results. The normalizer sums the six weights as `((a+b)+(c+d))+(e+f)` with rounding after each addition. Multiply by the rounded reciprocal. Both degrees reproduce **all 192 probability words**. The six-term value dots then recover the measured context words and codes. The [offline tests](threshold_test.py) cross-check with 60-digit decimal exponentials.
- Nanoda checks 14 theorem roots, including the measured query, keys, probabilities and all 896 output differences. The [Lean greedy checker](../mlas/GreedyMain.lean) checks 129 final-position rows of 151,936 logits each, including repeated controls. The runner verifies full tensor equality separately.
- These proofs establish the stated finite arithmetic and captured equalities. They do not certify ORT's internal reduction order, a real exponential, graph extraction, or the remaining decoder layers. Multiple evaluation orders can produce these words.

## Reproduce

The [offline test](threshold_test.py) needs only NumPy. The static Lean proof works without model files. Run from the repository root.

```sh
python -m pip install numpy==2.1.3
python examples/onednn/test.py
lake --wfail build Quantization.Linear.Kernel Quantization.Pair.Head Quantization.Rounding
lake env lean -DwarningAsError=true examples/onednn/Threshold.lean
```

The complete experiment uses CPython 3.13, the repository's Lean toolchain and a matching CPU path. It checks a specific numeric trajectory, so other kernels can cause a check to fail. The recorded run used about 6.3 GiB peak resident memory and three temporary optimized graphs. Use a new artifact directory.

```sh
python -m pip install --only-binary=:all: -r requirements-model.txt \
  onnxruntime==1.24.4 pyarrow==23.0.1 tokenizers==0.22.2
python examples/onednn/optimizer.py --cache .work/qwen-cache \
  --report .work/optimizer.json --lean --artifacts .work/attention
cmp examples/onednn/evidence/optimizer.json .work/optimizer.json
```

Add `--offline` after caching the [pinned inputs](../avx2/assets.json). Omitting `--artifacts` discards the generated `Capture.lean` after verification. Keep it local because it contains a row of model weights. Omit both `--lean` and `--artifacts` to run just the CPU experiment. The resulting report then lacks the two proof records.
