# When does a small Whisper repair travel?

[中文](README.zh-CN.md) · [Frozen plan](PLAN.md) · [Locked patch](DECISION.md) · [Data, model and licenses](../SOURCES.md)

**Two projections recover all 13 normalized words on one regression.** All
64 single-projection changes leave that utterance's erroneous token sequence
unchanged. The same patch restores 17 transcripts on a separate set of 160,
but breaks 7 previous matches. A CPU change removes the original success.

For a release requiring parity with the fully recoded graph, reject this
selective patch. It still misses 31 transcripts. Even the fully recoded
graph needs a check on the target CPU.

## What was minimized

The [protocol](https://github.com/shencebebetterme/lean-quantization/tree/3c409ab6c8fb49cf4f92f99f7c4ef4843db37feb/examples/asr/repair)
was committed before searching. We selected six known regressions from
[320 earlier utterances](../README.md). A logical projection bundles all
identical prefill and incremental copies. The 64 actions cover 96 physical
sites. Each action adds 128 to the signed weight bytes and their column
zero points. ORT executes these unsigned projections. Unchanged integer
projections use the oneDNN 3.15.0 AVX2 control. The floating operations,
prompts, masks and greedy decoding policy stay fixed.

The [search](decision/search.json) measured no change, every singleton and
the first pair in payload order, six whole utterances each. It selected
**4970-29095-0002** after exploration. Changing layer 0 encoder self-attention
K and output projections (IDs 2 and 3) recovers all words. The token stream
has an extra comma at step 3. All steps here start at zero.

[Optimal.lean](Optimal.lean) proves minimum count and, at that count,
minimum payload over every subset consistent with these observations.
It needs neither monotonicity nor results for any larger set. Only one
pair was tested. Uniqueness is open. The two smallest payloads total
**295,680 bytes** (294,912 weights and 768 zero points), 1.191% of the
24,823,296 coefficients. This excludes packaging and says nothing about
latency or file-size savings. The [export](deploy.py) checks the graph
outside the selected arrays and runs the existing Lean byte-recoding proof.
Both decoder files remain unchanged.

[Additional checks](interaction.json) on these six cases verify two
interactions. Projection 3 alone fully recovers the **token streams** of
anchors 0, 2 and 5, the best singleton coverage. K alone restores anchor
3. Adding the output projection costs two errors there.

## One locked transfer test

The [decision](https://github.com/shencebebetterme/lean-quantization/tree/98d83a9c3e4b996a6a2c00871ec8409c0875831c/examples/asr/repair)
preceded inference on all 160 reserved LibriSpeech test-clean IDs. We
excluded all 320 earlier IDs and took four eligible utterances per speaker
by ID hash. **Speakers overlap.** No reselection followed testing.

| Host route | Decisions | Token sequences differing from full recode | Normalized texts differing | Minimum edits / 3,475 words | WER |
|---|---:|---:|---:|---:|---:|
| Direct oneDNN AVX2 | 4,363 | 62 | 41 | 203 | 5.8417% |
| Two projections repaired | 4,367 | 50 | 31 | 198 | 5.6978% |
| Full unsigned recode | 4,346 | 0 | 0 | 193 | 5.5540% |

A fourth route replaced remaining oneDNN calls with the saturating AVX2
control. All six capture hashes matched the selective repair on all 160
cases. The [measurement](holdout/result.json) covered 289,280 oneDNN calls
and checked 904,663,752 masked scores across all four routes. JiWER
independently matched all edit totals.

Of 41 initial text differences, 17 disappeared, 13 persisted unchanged and
11 became another mismatch. Seven previously matching texts diverged.
Against the actual reference, 17 error counts fell and 13 rose. Seven
utterances gained exact agreement and seven lost it.

**The five-error gain is fragile.** In a post-hoc [speaker analysis](holdout/verified.json),
11 speakers improved and 8 worsened. Omitting one speaker at a time gives
a benefit from −1 to +7 errors. Removing speaker 4970, who also supplied
the exploratory target, leaves **189 direct vs 190 repaired** on 3,361 words.
The held-out utterance 4970-29093-0005 alone went from 12 errors to 6.
These are paired observations on one sample.

## Stock ORT and a one-bit discrepancy

On the same six development anchors, the [unmodified ORT CPU wheel](guest/result.json)
under QEMU Haswell-v2 gave **7 → 4 → 1** word errors for signed, mixed
and fully recoded standard ONNX graphs. All three made the same word error
on the original target. QEMU translated the expected U8×S8, mixed and
U8×U8 GEMM fragments. This is a numerical replay, with no physical
Haswell timing claim. The projection minimum applies to the host
controlled experiment.

We investigated the target **after** observing the discrepancy. Every
following run used only the fully recoded U8×U8 models.

* Across all [eight host/guest assignments](stages/result.json) of encoder,
  prompt decoder and cached decoder, the entire token sequence followed the
  encoder. The first different token was at step 10.
* At encoder node 243 the dynamic activation scale was `0x3d5ff14b`
  on the host and `0x3d5ff14f` on the guest. The XOR is 4, one mantissa
  bit. All 576,000 activation bytes, zero point 162 and 576,000 INT32
  projection outputs agreed. The runtime also recomputed that matrix with
  centered integer operands.
* A [diagnostic graph](scale.py) redirected only the scale input of Mul
  244. With its own observed scale each CPU reproduced its original hashes.
  Applying the guest scale on the host selected the guest transcript.
  Applying the host scale on the guest restored the host transcript.
  At the next quantizer, node 259, five byte codes change. [Lean](Activation.lean)
  verifies strict nearest-code inequalities for all five pairs from the
  captured binary32 values and scales.
* On the host, even the preceding binary32 scale (−1 ULP) flipped step 10.
  For offsets −4 through +4, [word errors](scale/result.json) were
  `0 0 1 1 0 0 1 1 1`. The scale input bypasses one edge while retaining
  the computed activation codes. This isolates a sufficient perturbation
  on one recording. It does not identify a faulty instruction or establish
  general backend semantics.

## Replay

Use Python 3.13 and the pinned Lean toolchain from the repository root.
These commands need no model files or third-party Python packages.

```sh
q=examples/asr/repair
python3 "$q/transfer.py" --summary
python3 "$q/transfer.py" --uid 3575-170457-0011
"$q/check.sh"
# With leanexport and nanoda_bin installed on the Lake path
"$q/check.sh" --nanoda
```

[Lean](Transfer.lean) checks disjoint ID lists, transitions, minimum
edit costs, first divergences, score reversals and the recorded finite
comparisons. The proofs concern local aliases and explicitly supplied
observations. Model parsing, byte extraction, inference, CPU tracing,
normalization, aliasing and hashes are trusted. Full greedy-row and
weight checks require the private runtime replay.

For that replay use the [parent setup](../README.md#reproduce) through
`prepare --offline --onednn-prefix .work/onednn-3.15/install` and
`recode --offline`. Use fresh output directories. Keep checkpoints,
recordings, raw outputs and model files local.

```sh
q=examples/asr/repair
# Direct stock export, without rerunning the exploratory search
python "$q/run.py" export
python "$q/test_export.py"
python "$q/run.py" holdout
python "$q/transfer.py" --evidence .work/asr/repair/holdout/evidence --out .work/asr/check-local

# Optional full search and local certificate
python "$q/run.py" search --out .work/asr/search-copy
python "$q/run.py" lock --out .work/asr/search-copy
cmp "$q/decision/search.json" .work/asr/search-copy/decision/search.json

# Optional guest and cross-CPU diagnosis on the development anchors
python "$q/stock.py" --qemu "$QEMU"
python "$q/stages.py" --qemu "$QEMU"
python "$q/scale.py" --qemu "$QEMU"
python "$q/cpu.py" --stages .work/asr/repair/stages/evidence --scale .work/asr/repair/scale
```

The three standard files are in `.work/asr/repair/stock`. The holdout
runner requires the [locked](locked.py) graph hashes. Exact diagnostic
replay uses the original AMD EPYC 9654 environment, ORT 1.24.4 and the
[pinned QEMU binary](../../mlas/README.md#reproduce). Different CPU
dispatch or library builds may fail those controls.
