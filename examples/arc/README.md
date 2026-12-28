# Same accuracy, 1,052 different answers

[简体中文](README.zh-CN.md) · [Two-row proof](Example.lean) · [All row proofs](evidence/proofs.json) · [Model checks](../deploy/README.md)

Two CPU implementations of one INT8 Qwen3 export both answered **918 of
2,376** ARC-Easy questions correctly. They chose different options on
**1,052**. Each side got 334 questions right that the other missed. On
384 more they chose two different wrong answers.

Here are two consecutive questions. Both have label B. Even the histogram
of predicted options stays unchanged.

| ARC-Easy row | ID | Exact U8 recode | Saturating AVX2 | Reordered AVX2 |
|---:|---|---|---|---|
| 1930 | Mercury_400752 | **B** | A | **B** |
| 1931 | Mercury_7233345 | A | **B** | A |

This pair was selected after the run for its wide margins. A standalone
[88-byte example](Example.lean) proves both transitions from the captured
choice scores on the first two paths. Every legal choice on both paths
may move independently by up to **±0.375** without changing either result.
The ordered path reproduces the reference in the controlled measurement.

## Replay without weights

Use the pinned Lean toolchain and Python 3.13 from the repository root.
No ONNX runtime or Python package is needed to check the packed scores.

```sh
lake --wfail build Quantization.Choice
lake env lean -DwarningAsError=true examples/arc/Example.lean
python3 examples/arc/prove.py examples/arc/evidence/q3.bin --split easy
```

Omit `--split` to replay all 3,548 questions. Add `--keep DIR` to inspect
the generated theorem and compiled module. `--limit 16` checks only the
first 16 rows of the selected split. Each proof uses `decide +kernel`,
`leanchecker` and Nanoda. The [statement reader](binding.py) follows the
actual exported theorem and recovers **every byte, transition position,
count and radius** before sending the same export to Nanoda.

For the same file under **different compiler settings**, see
[all eight pass combinations and a two-flag workaround](PASSES.md).

## What changed?

Counts compare the same exported weights under an exact signed-to-unsigned
recode (reference) and the [adjacent-pair AVX2 kernel](../avx2/kernel.cc)
(direct). Each model processes every question separately. Default graph
optimizations are disabled in this controlled run. Stock CPU dispatch can
differ across hosts. See the [unmodified ORT experiments](../mlas/README.md).

| Export | Split | Questions | Correct reference → direct | Changes | Lost | Gained | Wrong → wrong |
|---|---|---:|---:|---:|---:|---:|---:|
| [Qwen2.5](evidence/qwen.bin) | Challenge | 1,172 | 355 → 281 | 874 | 272 | 198 | 404 |
| | Easy | 2,376 | 845 → 589 | 1,757 | 632 | 376 | 749 |
| | Both | 3,548 | 1,200 → 870 | 2,631 | 904 | 574 | 1,153 |
| [Qwen3](evidence/q3.bin) | Challenge | 1,172 | 346 → 344 | 555 | 159 | 157 | 239 |
| | Easy | 2,376 | 918 → 918 | 1,052 | 334 | 334 | 384 |
| | Both | 3,548 | 1,264 → 1,262 | 1,607 | 493 | 491 | 623 |
| [Helium](evidence/he.bin) | Challenge | 1,172 | 434 → 415 | 387 | 128 | 109 | 150 |
| | Easy | 2,376 | 1,152 → 1,128 | 655 | 211 | 187 | 257 |
| | Both | 3,548 | 1,586 → 1,543 | 1,042 | 339 | 296 | 407 |
| [Granite](evidence/ibm.bin) | Challenge | 1,172 | 550 → 550 | 0 | 0 | 0 | 0 |
| | Easy | 2,376 | 1,472 → 1,472 | 0 | 0 | 0 | 0 |
| | Both | 3,548 | 2,022 → 2,022 | 0 | 0 | 0 | 0 |

Granite is a negative control. The [weight census](../census/) flags
zero pairs across 280 projections. Direct and recoded executions matched
on every candidate score and the full final-logit digest. On the first
three models, scores can differ even with an unchanged top choice.
In the measured EPYC 9654 run, those models' reordered signed graphs, reordered
AVX2 route, hybrid `auto` and exact recode produced matching full final-logit digests.
Capped oneDNN reproduced both Qwen2.5 paths separately. A match is scoped
to this graph, execution policy and input set.

### Definition of one decision

We take both test splits of the [AI2 Reasoning Challenge](https://arxiv.org/abs/1803.05457)
in source order, Challenge first. At every row we preserve the order of
the three to five possible answers, map the original label to its position
and reletter the displayed options from A. The prompt is exactly

```text
Question: {question}
A. {choice 0}
B. {choice 1}
…
Answer:
```

No demonstrations, chat template, leading special token or trailing
newline. We check that each answer, including its leading space, appends
one distinct token to this exact prompt. Use the earliest maximum
among **only those tokens** in the final vocabulary row. Reset the KV
cache on every question. Scores under this forced-letter protocol cannot
be directly compared to model cards, free response, length normalization,
or a log-likelihood over whole answers. Chance levels vary with the number
of choices. These experiments study the effect of changing one CPU path
within a model.

### Two independent checks

1. [Choices.lean](../mlas/Choices.lean) reads full final vocabulary rows,
   selected scores, widths and winners from the local run. It checks the
   exact word at every answer token, the least-finite padding and the
   first-index maximum. The extraction code is tied to the actual
   continuation IDs. Tokenization and the model call remain external.
2. [Choice.lean](../../Quantization/Choice.lean) proves the transition
   sets by re-evaluating the paired binary32 rows. It also gives the maximum
   uniform absolute perturbation allowed on an integer lattice with unit
   `2⁻¹⁴⁹`. Every finite binary32 score lies on this lattice. Perturbed
   lattice values need not themselves be representable in binary32.
   An earlier challenger must stay strictly lower. A later one may tie.
   The theorem guarantees every answer for all independent perturbations
   in the closed interval. At one unit more, some answer can change.

The certified simultaneous radii for both splits together are approximately
0.0000219345 (Qwen2.5, row 1145), 0.000220299 (Qwen3, row 2732)
and 0.000206470 (Granite, row 1487). Rows are zero-based.
Helium has radius zero. The raw scores for A and B tie for first place
on row 246, so every positive radius admits a change in this choice.
Use `radius_units` in the [proof records](evidence/proofs.json) for the
exact integers. These bounds concern scores at the input of the choice
operator. They say nothing about the size of a change in an earlier layer.

Each `.bin` is 3,548 consecutive 44-byte records. Bytes 0–3 encode the
number of options minus one, the gold index, the recoded winner and the
direct winner. Bytes 4–23 and 24–43 are respectively the recoded and direct
scores, five little-endian IEEE binary32 words each. Indices start at zero.
Unused slots have bit pattern `0xff7fffff`. `prove.py` needs only these
records. Reproducing their extraction requires the full model experiment.

## Run the models

Use the [pinned Python dependencies](../avx2/requirements.txt) and a
Linux x86-64 machine with AVX2. The quick path uses Qwen3 and the custom
AVX2 library. Prepare Qwen2.5 once to obtain the common library. Start with
a fresh `RUN` directory. The quick run checks the first three rows of
each split.

```sh
lake --wfail build
export CACHE="$PWD/.work/avx2/cache" RUN="$PWD/.work/arc-study"
export QWEN="$RUN/qwen-models" MODELS="$RUN/models"
python examples/qwen/run.py prepare --cache "$CACHE" --output "$QWEN"
python examples/deploy/run.py prepare qwen3 --cache "$CACHE" --output "$MODELS/qwen3" --controls --auto
python examples/arc/suite.py q3 --cache "$CACHE" --qwen "$QWEN" --deploy "$MODELS" \
  --output "$RUN/six" --capture --modes recode raw perm safe --limit 3
python examples/arc/report.py q3 --cache "$CACHE" --input "$RUN/six" --output "$RUN/results-six" \
  --modes recode raw perm safe --limit 3 --require-parity --certify
```

For every variant use a new `RUN` path. The full study takes hours
and needs around 100 GiB including caches and vocabulary captures.
Set `--offline` on `suite.py` after downloading the corpus.

```sh
export CACHE="$PWD/.work/avx2/cache" RUN="$PWD/.work/arc-full"
export QWEN="$RUN/qwen-models" MODELS="$RUN/models"
JOBS=4 examples/onednn/build.sh
python examples/qwen/run.py prepare --cache "$CACHE" --output "$QWEN" \
  --onednn-prefix .work/onednn-3.15/install
python examples/deploy/check.py repair "$CACHE/qwen05/onnx/model_int8.onnx" \
  --require-all --candidate "$MODELS/qwen/auto"
python examples/deploy/run.py prepare qwen3 --cache "$CACHE" --output "$MODELS/qwen3" --controls --auto
python examples/deploy/run.py prepare helium --cache "$CACHE" --output "$MODELS/helium" --controls --auto --baseline
python examples/deploy/run.py prepare granite --cache "$CACHE" --output "$MODELS/granite" --controls
for family in qwen q3 he ibm; do
  python examples/arc/suite.py "$family" --cache "$CACHE" --qwen "$QWEN" --deploy "$MODELS" \
    --output "$RUN/data" --capture
  python examples/arc/report.py "$family" --cache "$CACHE" --input "$RUN/data" \
    --output "$RUN/results" --certify --require-parity
done
```

`--require-parity` checks each corrected path against the recode,
and capped oneDNN against direct AVX2. It leaves the original stock
signed graph descriptive because the CPU provider can dispatch to
different kernels. `--optimized` on both commands selects a different
experimental regime. Keep those outputs separate.

### Attribution and scope

Source questions and labels come from Allen Institute for AI,
[Clark et al., 2018](https://arxiv.org/abs/1803.05457),
[ARC on Hugging Face](https://huggingface.co/datasets/allenai/ai2_arc/tree/210d026faf9955653af8916fad021475a3f00453).
The ARC-derived data in `evidence/` and two records in `Example.lean` are
provided under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
We retained test order, mapped labels to zero-based option indices and added
model predictions and scores. No question text or model weights are bundled.
[Model origins and terms](../deploy/README.md#model-sources) also apply to the
local experiment.

The independent proof starts at captured scores and supplied answer keys.
Dataset parsing, tokenization, graph-to-kernel mapping and inference remain
external. The [deployment check](../deploy/) covers the integer projection
contract. It does not prove each floating-point operation, the backend's
choice of a kernel or an architecture-independent model accuracy.
