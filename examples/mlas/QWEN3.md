# Qwen3-0.6B on the unmodified ORT CPU provider

[简体中文](QWEN3.zh-CN.md) · [Qwen2.5](QWEN.md) · [ARC choices](ARC.md) · [Environment](README.md#reproduce)

On an emulated Haswell-v2 CPU the [published INT8 Qwen3 export](https://huggingface.co/onnx-community/Qwen3-0.6B-ONNX/blob/79346d370dfae34801d26993fda9ae2372900fd0/onnx/model_int8.onnx)
and both repairs answer “The capital of France is Paris.” The original
graph still clips 472 adjacent pairs while generating that answer. Reordering
eliminates the observed clipping. On the first 128 WikiText predictions it
changes 26 winners, with three gains and six losses.

## Reproduce

Follow the [Linux, Python and QEMU setup](README.md#reproduce), skipping
the MiniLM commands. Run from the repository root with `leanchecker`,
`leanexport` and `nanoda_bin` available under `lake env` for the
[preparation proofs](../deploy/certify.py). Use a new output directory.
The two preparations below verify the [Qwen3 input files](../deploy/assets.json) and
[WikiText-2 raw test split](../avx2/assets.json).

```bash
Q3OUT="$T/qwen3"
"$PY" examples/deploy/run.py prepare qwen3 --cache "$CACHE" --output "$Q3OUT"
PYTHONPATH=examples/avx2 "$PY" -c 'from pathlib import Path
import sys, assets
assets.fetch(Path(sys.argv[1]), {"wiki"})' "$CACHE"

export OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
"$PY" examples/mlas/qwen3.py --cache "$CACHE" --output "$Q3OUT" --qemu "$QEMU" \
  --jobs 3 --wiki --optimized --audit
```

Use `--guest-only` on hosts without the reference AMD EPYC 9654 CPU features.
Omit the WikiText download and `--wiki` to check only the prompt. The primary
runs use the ORT 1.24.4 CPU provider with no added kernel library.
Each session uses four intra-op threads without spinning and one
inter-op thread. Graph optimization is off in the reference run. Add
`--controls` to preparation and `--custom` to replay to include the
[AVX2 controls](../avx2/kernel.cc). For this option, pass
`--library PATH` to reuse a previously built Qwen2.5 library, or run
the following between preparation and replay.

```bash
PYTHONPATH=examples/avx2 "$PY" -c 'from pathlib import Path
import sys, assets
cache, out = map(Path, sys.argv[1:])
assets.fetch(cache, {"build"})
assets.build(cache, out)' "$CACHE" "$Q3OUT"
```

With controls, native CPU and default optimizations included, the run
records 18 generation traces and executes six additional optimized
sessions to check serialization.
The control graphs retain the original pairing in `raw`, apply the
signed permutation in `safe`, and correct only risky pairs in `sparse`.

[The driver](qwen3.py) checks the [input and output hashes](qwen3.json)
and writes `$Q3OUT/mlas-qwen3/trace.json`. Each invocation replaces the
report. Save a copy before the optional instruction trace below. QEMU
records entry into blocks containing the AVX2 U8×S8 sequence for `stock`
and `perm`, and U8×U8 for `recode`, with graph optimizations both off and on.

```bash
"$PY" examples/mlas/qwen3.py --cache "$CACHE" --output "$Q3OUT" --qemu "$QEMU" \
  --guest-only --jobs 3 --optimized --exec-trace
```

## Greedy decoding and cache

The [published chat template](https://huggingface.co/onnx-community/Qwen3-0.6B-ONNX/blob/79346d370dfae34801d26993fda9ae2372900fd0/tokenizer_config.json)
uses [non-thinking mode](https://huggingface.co/Qwen/Qwen3-0.6B) for
`enable_thinking=False`. The driver implements the single-user branch
with `add_generation_prompt=True`, no system turn and no tools. It checks
the 19 token IDs for “What is the capital of France?” including the empty
thinking block. We select greedy decoding explicitly, overriding the
generation configuration's sampling default. All runs emit these IDs.

```text
785 6722 315 9625 374 12095 13 151645
```

Prefill consumes the 19 IDs together. Seven one-token steps reuse all
56 FP32 cache tensors, each shaped `[1, 8, length, 128]`. The report
records the per-step IDs, five highest scores, and hashes of the complete
logits and cache. Cache bytes are ordered by layer, key before value.
Each previous prefix must remain bitwise unchanged. For every decision
[qgreedy](../../Quantization/Greedy.lean) checks all 151,936 binary32
scores for finiteness, the first index attaining the maximum, and
termination on ID 151645 or 151643 or at the budget of 16.

## Why the signed repair has four tables

The preparation report at `$Q3OUT/report.json` checks one obstruction.
Across the 140 projections of width 1,024, channel 271 has **no safe
partner**. All 1,023 alternatives have a witness among the 286,720
output columns. [Isolated.no_exact](../../Quantization/Pair/Isolated.lean)
rules out a single common permutation that would be exact for every
activation. The signed repair uses two tables for this width and one
each for the other widths. The [order checker](../../OrderMain.lean)
checks every permuted weight byte and finds zero unsafe pairs afterward.

| Width | Projections | Unsafe pairs before | Moved positions | Lower bound for this group |
|---|---:|---:|---:|---:|
| 1,024 | 136 | 2,096 | 476 | 476 |
| 1,024 | 4 | 1 | 2 | 2 |
| 2,048 | 28 | 146 | 127 | 127 |
| 3,072 | 28 | 40 | 34 | 34 |

Each group meets its own lower bound with this assignment of projections.
The separate `recode` route checks 440,401,920 weights and 196 zero
points. It maps signed weights to unsigned bytes by adding 128.

## Every integer projection during generation

With graph optimizations disabled, `--audit` adds 112 activation tensors,
112 zero points and 196 int32 results as outputs of diagnostic copies.
[qproj.py](qproj.py) checks bitwise preservation of the original outputs
and recomputes every observed int32 cell from the captured codes and weights.
Each raw adjacent pair is clamped to [−32,768, 32,767] before zero-point
compensation. Corrections can overlap or cancel in a cell. The original
graph clips pairs in 23 projections.

| Guest graph | Cells checked | Clipped pairs | Cells with nonzero net defect |
|---|---:|---:|---:|
| Original prefill | 6,537,216 | 447 | 378 |
| Original seven decode steps | 2,408,448 | 25 | 25 |
| Reordered, all steps | 8,945,664 | 0 | 0 |

Only column 856 of the 2,048-column layer-0 query projection changes
during prefill. In the original graph channels 6 and 7 have weights
`[39, 112]`. At position 0 their activation codes `[145, 253]` produce
`145 × 39 + 253 × 112 = 33,991`. Clamping this sum to 32,767 loses
1,224 even after compensation at activation zero point 136.

| Position | Pair before clipping | Original dot | Reordered dot | Difference |
|---|---:|---:|---:|---:|
| 0 | 33,991 | 41,772 | 42,996 | −1,224 |
| 10 | 33,548 | 42,279 | 43,060 | −781 |
| 12 | 33,991 | 41,772 | 42,996 | −1,224 |
| 15 | 34,098 | 38,807 | 40,138 | −1,331 |
| 17 | 33,762 | 44,212 | 45,207 | −995 |

[projection.py](projection.py) reads both sets of operands, the actual
`Gather` table and the observed signed outputs. [Projection.lean](Projection.lean)
checks the captured column for **all 19 rows and 1,024 channels**.
`sound` proves the two operands follow the same permutation, all repaired
pairs are safe, and any accumulation order of widened terms produces
the observed values. The repaired dot equals the centered integer dot.
The observed difference equals the sum of the original clipping defects.
`offsets` supplies byte bounds. Try `python3 examples/mlas/test_projection.py`
after `lake --wfail build qorder qgreedy` for small positive and negative cases.

## Fixed WikiText block

We join the [test rows](https://huggingface.co/datasets/Salesforce/wikitext/tree/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1)
with two newlines and tokenize without added special tokens. A fresh cache
receives positions 0 through 127 to predict 1 through 128. `qgreedy --rows`
checks all 128 predictions against the complete FP32 rows. Perplexity
uses float64 cross-entropy. Within each table row the driver also checks
byte equality of all generation and WikiText logits, caches and token IDs.

| CPU | Graphs | Hits / 128 | Perplexity |
|---|---|---:|---:|
| Guest | `stock`, `raw` | 53 | 35.47099 |
| Guest | `perm`, `recode`, `safe`, `sparse` | 50 | 36.07812 |
| Native | `raw` | 52 | 31.55483 |
| Native | `stock`, `perm`, `recode`, `safe`, `sparse` | 50 | 34.20376 |

On the guest, all eight generated IDs agree while logits and cache
hashes change between the original and reordered graphs. The WikiText
winners change at 26 positions. The repaired guest and native graphs
both score 50 yet disagree at 24 positions. This small block establishes
neither a general quality gain nor a physical CPU performance result.

## Production graph optimizations

The `--optimized` run uses [ORT_ENABLE_ALL](https://onnxruntime.ai/docs/performance/model-optimizations/graph-optimizations.html).
Each optimized session is repeated with graph export enabled and must
produce identical output bytes. Here the optimized graphs also preserve
all unoptimized output bytes on each CPU. [qfusion.py](qfusion.py)
matches the FP activation input, any `Gather` table, and the weight,
scale and zero-point bytes for each of 196 projections.

| Graph | Nodes before → after | MatMulIntegerToFloat | DynamicQuantizeMatMul | MatMulInteger |
|---|---:|---:|---:|---:|
| `stock` | 1,312 → 638 | 138 | 56 | 2 |
| `perm` | 1,424 → 806 | 194 | 0 | 2 |
| `recode` | 1,312 → 638 | 138 | 56 | 2 |

The [four-table plan](../deploy/plans/qwen3.json) adds 112 activation
gathers. In all three optimized graphs the unfused projections are
the layer-16 MLP gate and up projections, which share a scale product.

The published graph requires ORT extensions. ONNX 1.20.1's generic
checker rejects its `SimplifiedLayerNormalization` at opset 14 in the
empty domain. For these diagnostic graphs we reload the protobuf,
remove only the extra output declarations and compare it with the
source. ORT, QEMU, file capture, graph and tensor extraction, and the
whole-model numerical comparisons are empirical. The Lean proofs begin
at the checked bytes and assume the stated integer and decoding semantics.
