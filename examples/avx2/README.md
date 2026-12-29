# A portability test for all-MiniLM-L6-v2

[简体中文](README.zh-CN.md) · [Model guard](GUARD.md) · [29-arm report and all 54 decisions](minilm.json) · [Qwen decoder](../qwen/)

**Four more answers were correct, but 54 intent predictions changed.**
With one fixed head and 3,080 public [BANKING77](https://huggingface.co/datasets/PolyAI/banking77/tree/1846984189f2bc0ac51c6fc3a600fa9e1714e0c6)
test requests, 15 predictions went from correct to wrong, 19 from wrong to correct, and 20 between two wrong labels.
The [publisher's signed INT8 graph](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/blob/1110a243fdf4706b3f48f1d95db1a4f5529b4d41/onnx/model_qint8_avx512_vnni.onnx)
targets VNNI. Running that representation through a saturating AVX2 kernel is a deliberate retargeting experiment.
[ONNX Runtime documents the risk and common mitigations](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html#data-type-selection).

## From one pair to a different intent

For test ID 1585 the correct intent was `declined_cash_withdrawal`. Change **one**
integer in the first query projection, keep every other operator and input,
and the classifier selects `pending_cash_withdrawal`.

| Observation | Value |
| --- | --- |
| Position | CLS, output column 100, K slots 98 and 99 |
| U8 inputs and S8 weights | [136, 255] and [−35, −127] |
| Pair before and after i16 saturation | −37,145 → −32,768 |
| Compensated i32 output | −23,894 → −19,517 |
| Independent single-pair trials reaching the raw prediction | 17 of 398 |

The intervention runs [an ONNX ScatterND](intervene.py) on the exact trajectory.
It tests every saturating pair at the selected request's unmasked positions, one at a time.
The identity replacement must preserve the hidden bytes. ID 3 changes in the
other direction, from `card_delivery_estimate` to the correct `card_arrival`
in 197 of 609 trials. We selected these low-margin examples after observing
flips. The fractions describe these two rows only.

## Compare deployments on the same inputs

All 36 signed constant projections are replaced. Twelve runtime-right-hand-side
attention products and every floating operator remain in the model.
The head uses frozen class means of L2-normalized mean-pooled embeddings from all
10,003 training requests. We use binary64 pooling and cosine scores, first-index
ties, sequence length 64, source order, batch size 16 and repeat the last real
row to fill the last batch. Thirty train and five test inputs were truncated.
Changing batch composition can change dynamic quantization.

| Controlled CPU path | Correct / 3,080 | Predictions changed | Hidden output bytes equal |
| --- | ---: | ---: | :---: |
| Signed original on VNNI | 2,606 | 0 | yes |
| oneDNN AVX2 or the independent GCC AVX2 kernel | 2,610 | 54 | no |
| Shared optimal ordering alone | 2,615 | 50 | no |
| Separate optimal orders alone | 2,621 | 55 | no |
| Sparse correction with or without the orders | 2,606 | 0 | yes |
| U8 recode, clipped halves or dense residual | 2,606 | 0 | yes |
| Publisher's separately quantized AVX2 export | 2,611 | 54 | no |
| Published FP32 encoder, same frozen head | 2,618 | 45 | no |

The reference is a lossless recoding of the signed bytes and their zero points.
On the measured EPYC 9654 it matches the signed graph with optimizations off.
We hash the complete padded f32 output stream (193 batches). The three standard
repairs also preserve the original within each of two separate compilation
experiments, ORT with all optimizations and OpenVINO CPU with a static
16×64 signature. Each of those baselines itself changes 21 predictions
relative to the controlled reference. [MLAS under QEMU](../mlas/) isolates
a separate cross-ISA Softmax rounding effect. The reported accuracy is for
this reproducible head and batching policy only.

## Reproduce from the repository root

The plugin requires Linux x86-64 with AVX2, GCC or Clang with C++17, and
`objdump`. Use Python 3.13 and the pinned Lean toolchain. The default path
uses the public dataset and MiniLM graph in [assets.json](assets.json).
Pass `--offline` after the cache is populated.

```sh
python3.13 -m venv .venv
. .venv/bin/activate
python -m pip install --only-binary=:all: -r examples/avx2/requirements.txt
export CACHE="$PWD/.work/avx2/cache" OUT="$PWD/.work/avx2/run"
python examples/avx2/test.py --simd --cache "$CACHE"
python examples/avx2/run.py all --cache "$CACHE" --output "$OUT" --matching --exact-head
python examples/avx2/intervene.py --cache "$CACHE" --output "$OUT"
python examples/avx2/report.py "$OUT" "$OUT/report.json"
```

Use `capture` in place of `all` to obtain just the inputs and first
projection. `prepare` includes capture, compilation and graph generation.
`evaluate` reuses a trusted prepared directory, checking recorded digests first.
The 29-arm experiment uses these options **on the all command**.

```sh
python -m pip install --only-binary=:all: openvino==2026.5.1
JOBS=4 examples/onednn/build.sh
python examples/avx2/run.py all --cache "$CACHE" --output "$OUT" \
  --matching --exact-head --optimized --openvino --comparators \
  --onednn-prefix .work/onednn-3.15/install
```

Preparation of the extended suite creates 18 graphs. Allow several GiB for
dependencies, graphs, captured state and proofs. `--exact-head` retains about
606 MB of hidden states. Treat the run directory as a local build artifact,
including the native shared library. The separate [oneDNN replay](../onednn/)
provides JIT evidence. The plugin caps oneDNN at AVX2 in this comparison.

## Check the proof boundaries

Use new paths for each proof directory. `--nanoda` uses the independent
checker in the project's pinned toolchain.

```sh
lake build
M="$CACHE/mini/onnx/model_qint8_avx512_vnni.onnx"
python scripts/linear.py onnx "$M" "$OUT/linear" --all --max-k 64 --bind-columns
python scripts/linear.py verify "$M" "$OUT/linear" --nanoda
python scripts/linear_recode.py "$M" "$OUT/recode.onnx" "$OUT/recode-proof" --nanoda
python examples/scores/replay.py "$OUT" --banking77 --exact-bytes --keep "$OUT/score-proof" > "$OUT/scores.json"
for key in recode raw; do
  .lake/build/bin/qpool "$OUT/$key.hidden.f32" "$OUT/mask.u8" \
    "$OUT/centers.f64" "$OUT/$key.pred.bin"
done
```

* [Linear](../../docs/Linear.md) checks the widened i32 kernel for 48 sites.
  The recoding certificate binds 10,616,832 signed weights and 20,736 zero
  points from 36 projections to the candidate bytes.
* [Pair](../../Quantization/Pair/Repair.lean) proves both activation splits and
  the sparse repair including signed widening and arbitrary partial reductions.
  [Assignments](../assignment/) independently check minimum residual support
  for each sharing policy. The original 85,238 nonzero side entries can drop
  to 38,541 (even–odd), 35,487 (shared unrestricted) or 27,968 (independent).
  Movement, latency and the number of changed decisions are distinct objectives.
* [qpool](../../Quantization/Pair/Head.lean) is a compiled Lean checker for
  all saved hidden bytes, binary masks and frozen centroids. It ranks exact
  dyadic dot products before the common positive normalization. The
  [score certificate](../scores/) checks the actual 474,320 binary64 scores
  and all first-index winners in the kernel and Nanoda, including every flip ID.
* ONNX parsing, compilation, floating-point execution, the source of the
  frozen centroids and dataset labels are outside the mathematical proofs.
  The tests cover sampled execution of the surrounding graph.

## Hand off the same rows to Arrow

`recode.parquet` uses ordered i8 predictions. `raw.parquet` and
`sparse.parquet` use shuffled i32 predictions with stable i64 sample IDs.
From a sibling [lean-apache-arrow](https://github.com/shencebebetterme/lean-apache-arrow)
checkout with its Python requirements installed, run the following two checks.
The first should exit 1 with exactly 54 differences and the second 0.

```sh
python scripts/keyed.py "$OUT/recode.parquet" --id sample_id --column prediction \
  --candidate "$OUT/raw.parquet" --certify "$OUT/arrow-raw"
python scripts/keyed.py "$OUT/recode.parquet" --id sample_id --column prediction \
  --candidate "$OUT/sparse.parquet" --certify "$OUT/arrow-sparse"
```

## Attribution

[All-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
and the [Xenova comparison export](https://huggingface.co/Xenova/all-MiniLM-L6-v2)
are marked Apache-2.0. The comparison has zero unsafe pairs in its 36
static matrices. [BANKING77](https://huggingface.co/datasets/PolyAI/banking77)
by PolyAI, from [Casanueva et al.](https://aclanthology.org/2020.nlp4convai-1.5/),
is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
We tokenize, truncate, batch and derive scores and labels. No model or source
utterances are bundled. [ONNX Runtime](https://github.com/microsoft/onnxruntime/tree/v1.24.4)
headers are fetched from the tagged MIT-licensed source.
