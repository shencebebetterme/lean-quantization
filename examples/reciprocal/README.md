# 102 weight bytes, 1,967 different answers

[简体中文](README.zh-CN.md) · [Input pins and edits](evidence/ov.json) · [Lean table](HalfPeak.lean) · [Model hashes and ARC runs](evidence/answers.json)

On one Qwen2.5-0.5B-Instruct export, changing **102 of 357,826,560** projection weight bytes changed **1,967 of 3,548** multiple-choice answers. Each edit moved one INT8 code by one. A 16-byte lookup table plus the original BF16 weights restored the entire **512,096,557-byte ONNX file**. We also measured two other weight conversions, keeping the decoder fixed.

| Weight conversion | Edits | Matrices | First token changed / 128 | Sequence changed / 128 | ARC changes | Lost / gained / other | Correct |
|---|---:|---:|---:|---:|---:|---:|---:|
| Published export, direct binary32 reference | 0 | 0 | 0 | 0 | 0 | 0 / 0 / 0 | 1,200 |
| Divide with constant scale | 102 | 18 | 84 | 121 | 1,967 | 591 / 522 / 854 | 1,131 |
| QuantizeLinear with constant scale | 240 | 31 | 85 | 117 | 1,959 | 562 / 567 / 830 | 1,205 |
| QuantizeLinear with input scale | 116 | 11 | 83 | 123 | 1,945 | 567 / 550 / 828 | 1,183 |

**How to read this.** The constant QuantizeLinear run gained five correct answers overall and lost 562 previously correct answers. A different answer can still be correct on another task. The free generations are unscored. All four runs answered the France question with Paris.

## What ran

1. [weights.py](weights.py) checks pinned [BF16](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775) and [ONNX](https://huggingface.co/onnx-community/Qwen2.5-0.5B-Instruct/tree/22942cb7d7ba4cc81bb4673549ca4d4614469b5e) files. For all 168 projections it transposes the BF16 input, widens exactly, checks each scalar scale against the peak divided by 127 and regenerates the released bytes with rounded binary32 division followed by ties-to-even integer rounding.
2. [graphs.py](graphs.py) compiles **weight conversion** in OpenVINO 2026.5.1 CPU, f32 hint, one thread. Divide → Round → Cast with either scale binding and explicit reciprocal multiplication produced the same 102 edits. The two QuantizeLinear cases produced distinct streams. This is observed output equivalence. The internal rewrite sequence is not inferred. [ORT 1.24.4 and 1.32.0](evidence/ort.json) matched the release on Divide and QuantizeLinear. Explicit reciprocal multiplication produced the 102 edits with graph optimization off or DivMulFusion disabled, zero with full optimization. Each digest in this compact file refers to the shared [full change list](evidence/ov.json).
3. [decoder.py](decoder.py) checks the complete weight stream, applies only recorded differences and checks the serialized byte count. Every decoder runs in stock **ORT 1.24.4** on AMD EPYC 9654, four threads with graph optimizations off. We used [128 greedy requests](../qwen/README.md) with the KV cache and a 16-token cap, plus [both ARC test splits](../arc/README.md) with the same single-token answer protocol. These are pinned comparisons on a specific CPU. They do not isolate any one edited weight or establish a general error rate.
4. [answers.py](answers.py) re-extracts choices from 539,068,928 final-position vocabulary scores per run using Lean. The three `.bin` files contain both sides of each comparison, in the [44-byte ARC format](../arc/prove.py). Its generic `recode` and `raw` fields mean *published* and *converted* here. Kernel checking, leanchecker and Nanoda verified the decisions, transitions and margins. The generation logs record token IDs, cache and score digests, plus compiled-Lean checks of the last-position winners. Inference, source parsing, weight provenance and file comparisons are external measurements.

## A small correction

All observed edits occurred at exactly half the absolute peak. For normalized BF16 significand `m = 128 + f`, compute `s = RN32(m/127)`, then `RN32((m/2)/s)`. [HalfPeak.lean](HalfPeak.lean) proves strict nearest finite binary32 results at both stages and validates the signed ties-to-even codes for all 128 significands. The table chooses 63 for `m` in 143–149, 175–179, 207–209 and 64 elsewhere, before applying the sign.

[repair.py](repair.py) scans the source using integer magnitudes and rewrites only those positions. The 16 bytes store coefficients only. The BF16 source and a full pass are required. Of 1,075 half peaks, 130 need magnitude 63. We verified all four [restored files](evidence/repair.json) against the original with SHA-256 and byte comparison. The Lean result is about normalized arithmetic. The check of actual exponents and the absence of other differences rely on the pinned files. Use trusted local files. Output requires a fresh path and the published digest.

## Replay

From the project root, use the pinned Lean toolchain and Python 3.13. The first three commands need no external model files. The last command regenerates one full independent proof. Repeat for `constant` and `dynamic`.

```sh
python3 -S examples/reciprocal/check.py
lake --wfail build Quantization.DivMulFloat Quantization.Rounding
lake env lean -DwarningAsError=true examples/reciprocal/HalfPeak.lean
python3 examples/arc/prove.py examples/reciprocal/evidence/reciprocal.bin
```

For full reproduction allow tens of GB of scratch storage, including four full vocabulary dumps. Use a clean virtual environment and fresh output paths. Each decoder reconstruction checks the chosen stream digest. The original BF16 file can be obtained from the revision pinned above.

```sh
python -m pip install -r examples/avx2/requirements.txt openvino==2026.5.1
lake --wfail build
export CACHE="$PWD/.work/avx2/cache" OUT="$PWD/.work/reciprocal"
export BF=/path/to/model.safetensors
mkdir -p "$OUT"
python examples/qwen/run.py fetch --cache "$CACHE"
R=examples/reciprocal
M="$CACHE/qwen05/onnx/model_int8.onnx"
python "$R/grid.py" ov --output "$OUT/grid.json"
python "$R/weights.py" ov --source "$BF" --onnx "$M" --output "$OUT/ov.json"
for key in baseline reciprocal constant dynamic; do
  python "$R/decoder.py" build "$key" --cache "$CACHE" --output "$OUT" --capture "$OUT/ov.json"
  python "$R/repair.py" "$OUT/$key.onnx" --source "$BF" --output "$OUT/$key.fixed.onnx"
  cmp "$M" "$OUT/$key.fixed.onnx"
  python "$R/decoder.py" generate "$key" --cache "$CACHE" --output "$OUT"
  graph="$OUT/$key.onnx"
  if [ "$key" = baseline ]; then graph="$M"; fi
  python examples/arc/evaluate.py --model "$graph" --tokenizer "$CACHE/qwen05/tokenizer.json" \
    --cache "$CACHE" --capture --output "$OUT/$key.arc"
done
python "$R/answers.py" --cache "$CACHE" --input "$OUT" --baseline "$OUT/baseline.arc" --output "$OUT/results"
for key in reciprocal constant dynamic; do
  cmp "$OUT/results/$key.bin" "$R/evidence/$key.bin"
done
```

For other CPU policies pass `off`, `all` or `skip` to grid.py and weights.py and use separate output files. The [grid captures](evidence/grid) give exact package versions. Across signed bytes and integer divisors 1–127, rounding a reciprocal before multiplying changes 7,886 of 32,512 f32 values and four integer codes. For example 91/14 rounds to 6, but reciprocal multiplication produces a value just above 6.5 and rounds to 7. Constant QuantizeLinear on this OpenVINO build changed four *other* cases.

ARC-derived scores, labels and predictions are distributed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/), from [AI2 ARC, Clark et al.](../arc/README.md#attribution-and-scope). [Generation inputs and terms](../qwen/README.md) cover the public BANKING77 requests. No original weights, requests or question texts are included.
