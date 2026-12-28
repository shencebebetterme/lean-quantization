# Whisper tiny.en on AVX2

[中文](README.zh-CN.md) · [Results](evidence/result.json) · [One cache cell](CELL.md) · [Sources and licenses](SOURCES.md)

Switching full-range INT8 projections from an unsigned recode to oneDNN
AVX2 **changed the token sequence on 160 of 320 utterances**.
English normalization left 103 changed transcripts. The net word error
count rose by 22. The two output sets are **172 word edits apart**.

A release engineer can [check a local recording](#check-a-recording), replay
the published tables without downloading a model, or export three ordinary
ONNX graphs for a CPU serving stack.

## What changed on LibriSpeech

Each row uses ONNX Runtime CPU 1.24.4 on an AMD EPYC 9654 with AVX-512 VNNI
available. The oneDNN row uses an AVX2 cap for the integer projections.
The reference denominator is 7,345 words in all six runs.

| Execution path | Token decisions | Changed sequences¹ | Changed texts¹ | Minimum errors | WER |
|---|---:|---:|---:|---:|---:|
| Published FP32 | 9,107 | 55 | 34 | 410 | 5.5820% |
| Full-range U8×S8, stock ORT | 9,112 | 0 | 0 | 405 | 5.5140% |
| U8×U8 recode, stock ORT | 9,112 | 0 | 0 | 405 | 5.5140% |
| Split U8 into low seven bits and high bit, AVX2 | 9,112 | 0 | 0 | 405 | 5.5140% |
| Adjacent saturating pairs, AVX2 | 9,104 | 160 | 103 | 427 | 5.8135% |
| oneDNN 3.15.0 AVX2 | 9,104 | 160 | 103 | 427 | 5.8135% |

¹ Compared with the recoded path, counting utterances. The [per-utterance
records](evidence/utterances.jsonl) retain separate labels for words and
tokens. All generations reached EOS. The stock signed, recoded and split
paths matched on the encoder-state, cross-cache, self-cache history, raw
logit, masked logit and token hashes of every utterance. The two saturating
paths also matched one another on every capture. The [oneDNN
trace checker](measure.py) verified 301,568 U8×S8→S32 `gemm:jit` calls
including dimensions and zero-point attributes.

Of the 103 changed texts, 47 cost more edits, 32 fewer, and 24 changed with
equal cost. For example, `6930-81414-0019` went from one error to five on
11 words, with a different first token. `1320-122617-0036` went from two
errors to zero on 37 words. These are paired observations on this sample.
They give neither a population error estimate nor a ranking of quantizers.

## Is the persistent cache sufficient?

We repeated all 320 utterances from the recoded encoder, prefill logits and
self-attention state. We also projected the **same encoder output** through the
direct AVX2 path. After prefill we substituted only the selected cross-attention
tensors. Every subsequent call used the recoded decoder. The first token was
identical by construction. Of 1,474,560,000 compared binary32 cache cells,
12,108,201 differed. [Intervention results](cross-evidence/result.json)

| Replaced memory | Changed token sequences | Changed texts | Minimum errors | WER |
|---|---:|---:|---:|---:|
| None | 0 | 0 | 405 | 5.5140% |
| Only K | 20 | 9 | 403 | 5.4867% |
| Only V | 22 | 17 | 398 | 5.4187% |
| K and V | 29 | 19 | 398 | 5.4187% |

A small aggregate improvement can coexist with individual regressions.
[One V cell](CELL.md) changed by 720 integer counts before rescaling.
Substituting it at steps 12 and 13 first changed the chosen token at step
15. None of the 64 single-read interventions changed any token. Restoring
only the self cache after step 13 recovered every subsequent logit byte.

## Check the evidence without speech or model files

Use Python 3.13 and the repository's Lean toolchain from the repository root.
The first two commands verify the main table. The shell script also checks
both interventions, links their controls, and tests rejection of false claims.

```sh
python3 examples/asr/evidence.py --uid 6930-81414-0019
python3 examples/asr/proof.py
examples/asr/check.sh
```

For a conventional ASR metric, install `jiwer==4.0.0 rapidfuzz==4.0.1` in
a separate environment and run `python examples/asr/evidence.py --jiwer`.
It independently reproduced the edit totals and WER for all 80 paths across
the three tables. The same check on the local normalized strings agreed.

Pass `--nanoda` to the script or proof command when `leanexport` and
`nanoda_bin` are on the Lake path. Each run generates readable Lean source
under `.work/asr/replay`. All three [main](evidence/verified.json),
[cache](cross-evidence/verified.json) and [cell](cell-evidence/verified.json)
theorem roots have recorded independent replays.

## Reproduce

Use Linux x86-64 with AVX2, a C++17 compiler, CMake, binutils and several GB
of local space. The [pinned input files](assets.json) total about 618 MB
before build headers. No PyTorch or GPU is needed. The three FP32 models
are converted locally. Keep generated files under `.work/asr` private.

```sh
python3.13 -m venv .work/asr-env
source .work/asr-env/bin/activate
python -m pip install --only-binary=:all: -r examples/asr/requirements.txt
JOBS=4 examples/onednn/build.sh

asr=examples/asr/run.py
python "$asr" fetch
python "$asr" prepare --offline --onednn-prefix .work/onednn-3.15/install
python "$asr" recode --offline
python "$asr" measure --offline
python "$asr" cross --offline
python "$asr" cell --offline
python "$asr" report --offline
python "$asr" compare
python examples/asr/proof.py --evidence .work/asr/run/evidence
```

- The optional [oneDNN build](../onednn/build.sh) provides the production
  matmul comparison. Omit that line and `--onednn-prefix` for five paths.
  For a smoke run, pass `--per-speaker 1` to both `measure` and `cross`
  in a fresh `--out` directory. A separate 40-utterance re-export matched
  all five sets of captures in the larger run.
- `report` writes tables under `.work/asr/run`. Use `--evidence` on
  `proof.py` to check any new table. `compare` requires the full published
  profile and exact recorded trajectories. A different host may change
  floating-point results or CPU dispatch. The exploratory `cell` command
  stops if the delayed flip cannot be reproduced.
- The deployment files are `encoder.recode.onnx`, `decoder.recode.onnx`
  and `decoder_with_past.recode.onnx`. Their input and output contracts
  match the signed graphs. The recoded models use standard ONNX operators.
  The `raw`, `split` and `dnnl` controls load the shared [plugin](../avx2/kernel.cc).
- `recode --nanoda` independently replays all three weight proofs.
  Run `python examples/asr/test_backend.py` for input, log and cache checks.

## Check a recording

For a new deployment fixture, `prepare` and `recode` alone suffice. Supply a
mono 16 kHz WAV or FLAC of at most 30 seconds and a UTF-8 reference. Use a
new output directory for each comparison.

```sh
python examples/asr/run.py clip voice.wav reference.txt --offline \
    --against raw --evidence .work/asr/private-case
python examples/asr/proof.py --evidence .work/asr/private-case
```

Choose `--against signed` to compare both stock graphs or `--against split`
or `--against dnnl` to check those controls. `--show-text` prints normalized
hypotheses locally. By default only the metrics are printed. The evidence
still reveals lengths, repetition patterns and hashes. Treat it as sensitive.

## Protocol and proof boundary

1. From the pinned 2,620-row **LibriSpeech test-clean** Parquet, rank each
   speaker's ASCII utterance IDs by SHA-256, take the first eight for each of
   40 speakers and restore file order. Selection uses only IDs. No selected
   utterance exceeded 30 seconds or was skipped. The sample totals 2,762.605
   seconds. We score one utterance at a time.
2. [Export](export.py) uses ORT dynamic QInt8, per output channel, full range,
   constant right-hand sides of MatMul only, without a preprocessing pass.
   The encoder, prompt decoder and cached decoder contain 24, 40 and 32
   transformed sites. Counts include repeated sites across the two decoder
   files. The shared [guard](../avx2/guard.py) identified 178,809 potentially
   saturating pairs. These are static risks over possible byte inputs.
   Convolutions, attention-score products and the vocabulary head stay floating.
   See [oneDNN's INT8 range guidance](https://github.com/uxlfoundation/oneDNN/blob/v3.15/doc/advanced_topics/int8_computations.md).
3. [Weight checking](../../scripts/linear_recode.py) compares the ONNX graph
   structure and extracts the arrays. Lean verified the +128 transformation
   of **24,772,608 weights and 50,688 zero points** and the resulting centered
   integer dot-product identity. This says nothing about equality to FP32.
4. [Decoding](recognize.py) uses ORT basic optimizations with 3 intra-op
   threads for encoder and prefill, 1 for cached steps. Features are padded
   80 × 3,000 Whisper log-Mel bins. Start with IDs 50257 and 50362. Apply the
   pinned suppression list, suppress IDs above 50256, and also suppress
   220 and EOS on the first decision. Greedily emit until EOS or 128 tokens.
   No beam search, temperature fallback, timestamps or long-audio stitching.
5. Every masked row goes through the compiled [Lean checker](../../Quantization/Greedy.lean)
   before disposal. The primary run checks **2,834,419,464** binary32 scores
   across 54,651 decisions. [Mask.lean](Mask.lean) proves earliest eligible
   maximization given an accurate mask and a strictly lower finite sentinel.
   Reproducing these full checks requires inference and the native toolchain.
6. Normalize both sides with the same Whisper English normalizer. WER is the
   sum of minimum insertions, deletions and substitutions per utterance,
   divided by the total reference words. [Edit.lean](Edit.lean) proves a
   rolling dynamic program attains that minimum and no cheaper alignment
   exists. It proves invariance under equality-preserving local relabeling.
   The portable kernel proofs cover the relabeled traces, stopping conditions,
   minimum costs, text differences and first differing token positions.
   They rely on external extraction, normalization and labeling. They do not
   formalize the tokenizer, IEEE execution, backend dispatch or the audio model.
