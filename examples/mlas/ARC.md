# Multiple choice under AVX2 emulation

[简体中文](ARC.zh-CN.md) · [Qwen2.5](QWEN.md) · [Qwen3](QWEN3.md) · [A zero row](MERCURY.md) · [Original layout](DIRECT.md)

In a fixed sample of **32 ARC questions**, reordering signed channels
changed **23** answers from Qwen2.5-0.5B-Instruct and **12** from Qwen3-0.6B on the
unmodified ORT CPU provider with graph optimizations disabled. We
localized three cases where swapping just two channels in one projection
changed the selected letter with the surrounding layouts held fixed.

Two follow-ups start with the original channel order.
[Single-cell interventions](DIRECT.md) edit one centered row at a time.
[Automatic corrections](GUARD.md) use only standard ONNX operators and model inputs.

## Protocol and scope

We fixed the first **16 test questions from each split** of
[AI2 ARC](https://huggingface.co/datasets/allenai/ai2_arc/tree/210d026faf9955653af8916fad021475a3f00453)
before running the models, taking Challenge first, then Easy.
[arc.json](arc.json) pins the 32 IDs in order,
the prompt hash, answer tokens and per-route full vocabulary hashes.
Both tokenizers give exactly the same 2,002 input IDs.

[arc.py](arc.py) calls the question and label builders in
[evaluate.py](../arc/evaluate.py). The `plain-v1` prompt contains
`Question:`, the question, one lettered choice per line and a final
`Answer:`. There is no chat template, system message, sampling or
generation loop. Each question starts with an empty cache. Both models
continue `Answer:` with a space and one letter using a single token.

| Letter | A | B | C | D | E |
|---|---:|---:|---:|---:|---:|
| Token ID | 362 | 425 | 356 | 422 | 468 |

All selected questions have four choices. The scoring code compares
A through D, preserving answer order on ties. It also records the
unrestricted vocabulary winner separately. This is a deterministic
diagnostic sample. Its hit counts do not estimate whole-split accuracy.

## Answer changes on the two CPU paths

All graphs ran on the CPU provider of the unmodified ORT 1.24.4 wheel.
The guest is QEMU Haswell-v2 with AVX2 and FMA, without AVX-512, VNNI or
AMX. The native host is an AMD EPYC 9654 with AVX-512 VNNI. The three
standard graphs use the published signed weights (`stock`), a signed
K-channel permutation with matching activation Gather (`perm`) or
unsigned recoding with the corresponding zero-point shift (`recode`).

The table compares **guest stock → guest perm**. Each pair of hit counts
is Challenge + Easy, each out of 16. Gained and lost count only switches
between a correct and an incorrect answer. Word changes count all
4,861,952 binary32 vocabulary entries including both signs of zero.

| Model | ORT optimization | Stock hits | Perm hits | Changed answers | Gained | Lost | Changed words |
|---|---|---:|---:|---:|---:|---:|---:|
| Qwen2.5 | Disabled | 1 + 4 | 4 + 11 | 23 | 11 | 1 | 4,861,951 |
| Qwen2.5 | All | 5 + 2 | 6 + 8 | 28 | 12 | 5 | 4,861,952 |
| Qwen3 | Disabled | 5 + 2 | 5 + 3 | 12 | 3 | 2 | 4,861,952 |
| Qwen3 | All | 5 + 2 | 5 + 3 | 12 | 3 | 2 | 4,861,952 |

Every guest `perm` matched `recode` byte for byte. With optimizations
disabled the [AVX2 controls](../avx2/kernel.cc) gave two more matches
on the guest. `raw` matched `stock`, and sparse integer correction
matched `perm`. All three standard graphs matched on the native host
within each optimization setting. Each equality compares every word
of the final vocabulary rows.

| Model | ORT optimization | Native hits | Guest → native `perm` answer changes | Changed words |
|---|---|---:|---:|---:|
| Qwen2.5 | Disabled | 5 + 9 | 6 | 3,927,542 |
| Qwen2.5 | All | 7 + 9 | 4 | 4,320,509 |
| Qwen3 | Disabled | 5 + 5 | 10 | 4,666,512 |
| Qwen3 | All | 5 + 5 | 10 | 4,666,512 |

On both models even the forced `raw` paths differed across CPUs on four
answers. Turning on graph optimizations changed 13 Qwen2.5 guest
`stock` answers, 15 guest `perm` answers and 15 native `stock` answers.
For Qwen3 the same switch preserved every final vocabulary byte on
each of the three graphs on both CPUs. Keep the CPU and optimization
setting fixed when interpreting a change as an effect of the graph edit.

Every native route was also run through the independent
`evaluate.py --capture --limit 16` worker. Its vocabulary rows, selected
scores and predictions matched the [ARC worker](arc_worker.py) exactly.
For both models we additionally compared the corresponding rows in the
[whole-split experiment](../arc/README.md) for `stock`, `perm`, `recode`
and `raw` with optimizations disabled.

## Replay the answer changes without weights

The [Qwen2.5](arc-qwen25.bin) and [Qwen3](arc-qwen3.bin) score files total
12,408 bytes. The first 32 records compare guest `stock` → `perm` with graph
optimizations disabled. The next 32 repeat the comparison with optimizations
enabled. The next 32 compare guest → native `perm` with optimizations disabled.
The next four or eight records compare each retained subset below to the
all-safe local layout. The files also include four or ten records for the
first gain, followed in Qwen2.5 by two 32-record adjacent-swap controls. A 44-byte record follows the
[paired-score format](../../Quantization/Choice.lean). It contains two
five-word rows plus four bytes for width minus one, gold and both winners.

Run with Python 3.13 and the pinned Lean toolchain including
`leanchecker`, `leanexport` and `nanoda_bin` under `lake env`.

```bash
python3 examples/mlas/arc_proof.py
```

For a single check add e.g. `--family qwen3 --section exchange`.
The [replay](arc_proof.py) uses the [full ARC proof generator](../arc/prove.py).
It rederives winners and every changed, gained and lost position from
the score bytes, then checks the exported statement and proof with
[the same independent tools](../arc/binding.py). The indices start at
zero within each section. `radius_units` is the largest integer radius
in units of 2⁻¹⁴⁹ preserving every decision under arbitrary independent
integer score perturbations. This offline check starts at the recorded
scores. The model run additionally binds them to the full vocabulary.

## Reproduce

Use the [Linux, QEMU and Python setup](README.md#reproduce), skipping
MiniLM. Qwen3 preparation also requires `leanchecker`, `leanexport` and
`nanoda_bin` under `lake env`. Run from the repository root. If reusing
[prepared Qwen2.5](QWEN.md) and [Qwen3](QWEN3.md) directories with
controls, skip both preparation commands.

```bash
export OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
QOUT="$T/arc-qwen25"
Q3OUT="$T/arc-qwen3"
"$PY" examples/qwen/run.py prepare --cache "$CACHE" --output "$QOUT"
"$PY" examples/deploy/run.py prepare qwen3 --cache "$CACHE" --output "$Q3OUT" --controls

ARGS=(--cache "$CACHE" --qemu "$QEMU" --jobs 4 --custom --optimized
      --library "$QOUT/kernel.so" --protocol-check --isolate --gain)
"$PY" examples/mlas/arc.py --family qwen25 --output "$QOUT" --adjacent "${ARGS[@]}"
"$PY" examples/mlas/arc.py --family qwen3 --output "$Q3OUT" "${ARGS[@]}"
```

- `--guest-only` skips native runs. Omit `--protocol-check` with this flag.
- `--native-only` skips QEMU. Omit `--isolate`, `--gain` and `--adjacent` with this flag.
- `--custom` adds the `raw` and `sparse` controls with optimizations
  disabled. Omit it and `--library` to run just the stock ORT provider.
- `--optimized` adds `ORT_ENABLE_ALL` for the original, permuted and recoded
  graphs. Every session uses four intra-op threads, no intra-op spinning
  and one inter-op thread.
- `--protocol-check` reruns every native route independently through
  `evaluate.py --limit 16`. `--reference DIR` checks the corresponding
  rows of existing unoptimized `DIR/stock`, `DIR/perm` and other matching
  runs, including whole-split runs. It checks all final row hashes,
  selected score bytes, answer indices and question metadata.
- `--offline` requires the [pinned ARC files](../arc/corpus.json) in the cache.
  `--resume` checks completed vocabulary files before reusing them after
  an interruption. `--replay` checks stored rows without launching the
  inference workers. Omit `--protocol-check` for a fully offline replay
  of captured outputs.

The driver writes `mlas-arc/trace.json` under each output directory.
Each raw file stores the entire last binary32 logit row per question,
19,447,808 bytes for the 32 prompts. A complete run has 19 such files
for Qwen2.5 and 16 for Qwen3. The largest prefix experiment also uses about 5 GB
of temporary space for eight graphs.
Each report includes the question IDs, prompts' hashes, final row
hashes, answer values and bit patterns, correct counts per split,
and paired comparisons. Rerunning the driver replaces the report.

## Checking decisions from the vocabulary bytes

```bash
lake --wfail build qgreedy qorder Quantization.Pair.Zero
python3 examples/mlas/test_choices.py
"$PY" examples/mlas/test_arc.py
lake env lean --run examples/mlas/Choices.lean 151936 "$QOUT/mlas-arc" stock perm
```

[Choices.lean](Choices.lean) checks that the offered scores are exactly
the corresponding words of the full vocabulary, with unused slots
padded by `0xff7fffff`. It requires distinct in-range token IDs and
proves that the prediction is the earliest maximum among the allowed
answers. For other tokenizers, insert `--codes A B C D E` before the
vocabulary size with decimal token IDs in answer order. Each key reads
`KEY.f32`, `KEY.choices.f32` and `KEY.pred.i32` with shared `widths.u8`.
The JSON output records a verified index and the unpadded scores
as exact integers in units of 2⁻¹⁴⁹. [qgreedy](../../Quantization/Greedy.lean)
separately checks every vocabulary word for finiteness and verifies
the unrestricted and padded predictions.

For an answer changing from `x` to `y`, `swing` proves that the old
margin `s[x] − s[y]` and the new margin `t[y] − t[x]` are nonnegative
and their sum is strictly positive. Either margin can be zero. The
report records the two margins and their sum in exact units for every
changed answer. The theorem allows exact ties, including signed zeros.

## Isolating one pair

`--isolate` chooses the first changed answer in the fixed sample, regardless
of correctness. It uses the guest with optimizations disabled and standard
operators throughout. The first change was A → B in each model. **Both
answers were wrong**. The label was C on each question.

| Model | ARC-Challenge ID | Input tokens | Reordered projections | Attention output | K × N | Changed column |
|---|---|---:|---:|---:|---|---:|
| Qwen2.5 | Mercury_7175875 | 66 | 115 → 116 of 168 | layer 16 | 896 × 896 | 490 |
| Qwen3 | Mercury_SC_408547 | 73 | 101 → 102 of 196 | layer 14 | 2,048 × 1,024 | 35 |

[The prefix search](arc_prefix.py) keeps the Gather nodes and tables fixed,
uses reordered operands for the first `k` signed projections and restores
the original operands for the rest. Both endpoint vocabulary rows must
match the initial runs byte for byte. Bisection keeps one endpoint with
the original answer and one with a different answer, without assuming
monotonicity. At adjacent prefixes, restoring just the activation input
and weight tensor of one `MatMulInteger` must make both protobufs equal.

For each graph a diagnostic run exposes that node's activation, activation
zero point and int32 output. Removing those extra outputs restores the exact
graph hash. The diagnostic must preserve every final vocabulary byte.
A centered int32 product plus the sum of adjacent-pair saturation errors
reproduced all **59,136** and **74,752** measured cells respectively.
The Qwen2.5 projection clipped 78 times, changing 51 cells. Qwen3 clipped
110 times, changing 73 cells. All changes occurred in the column shown
above. Both reordered projections matched the centered product.

[The next test](arc_exchange.py) finds disjoint swaps, one per unsafe
pair. A pair is unsafe if its two signed weights sum outside [−128, 128]
in at least one column. Each swap repairs both affected pairs across all columns. For every
pair that clipped in this run, it tries both retaining and repairing the
pair. Pairs with a static risk but no observed clipping remain repaired.
Retaining all active pairs and retaining none reproduced both neighboring
prefix vocabulary rows byte for byte.

| Model | Retained pair starts, in packed record order | Answers |
|---|---|---|
| Qwen2.5 | ∅, 676, 868, {676,868} | B A B A |
| Qwen3 | ∅, 1558, 1570, 1658, {1558,1570}, {1558,1658}, {1570,1658}, {1558,1570,1658} | B B A A A A A A |

Each of the following comparisons starts with just one unsafe pair and
repairs it. The two graphs differ only at two Gather indices and two
weight rows. The last two columns show positive winner margins, rounded
to six decimal places. All layer, column and channel indices start at zero.

| Model | Channels swapped | Pair start | Signed weights | Changed cells | A − B before | B − A after |
|---|---|---:|---|---:|---:|---:|
| Qwen2.5 | 675 ↔ 676 | 676 | −122, −110 | 44 | 0.120426 | 0.288641 |
| Qwen3 | 1571 ↔ 1576 | 1570 | 108, 123 | 73 | 0.862995 | 0.281965 |
| Qwen3 | 1657 ↔ 1658 | 1658 | −108, −55 | 36 | 3.836813 | 0.281965 |

For example, the Qwen3 pair at 1570 receives bytes 200 and 198 on
token row 0. Its raw sum is 45,954. Clipping to 32,767 subtracts 13,187
from output column 35 even though the activation zero point is 200.

### What Lean establishes

- [Order.lean](../../Quantization/Pair/Order.lean) checks the full
  signed matrix and the new order. [OnePair.lean](OnePair.lean) also
  checks the sole unsafe pair and column. For any input byte row, valid
  activation zero point, zero weight zero point and any permutations of
  the widened accumulation terms, the old integer output minus the new
  is zero outside that column. Inside it the difference equals exactly
  `clamp(s, −32768, 32767) − s`, where `s` is that pair's uncentered dot.
  Equality holds exactly when the sum fits int16. Any safe permutation
  must move at least two channels. Each displayed swap attains that bound.
- [Projection.lean](Projection.lean) checks the captured activations,
  weights, permutation and both output columns on **every row** of the
  affected column. [Choices.lean](Choices.lean) checks the final selection.
  The two proofs apply at different points in the graph.

The graph interventions establish conditional effects for these fixed
surrounding layouts and prompts. Other changed answers can have different
causes. Tokenization, graph construction, ORT dispatch, floating-point
propagation through the remaining layers and QEMU execution remain
empirical. The results supply no hardware timing claim.

In the packed exchange section, all twelve selections survive independent
integer score perturbations of up to ±1/32 on the 2⁻¹⁴⁹ lattice. This
statement concerns the final four answer scores of every layout tested.

## One correction changed a wrong answer to the right one

`--gain` selects the first gain among the original 32 questions.
Both models selected ARC-Challenge row 3, `Mercury_407327`.
Each switched A → D in a pair of neighboring projection layouts.
In one fixed layout, an extra standard int32 Add removed the measured
errors in order of position, column and pair. The endpoint checks
compared every vocabulary byte with the two original layouts.
Bisection then found neighboring correction counts with different
answers. The last two calls repeated the high count then the low count.

| Model | Reordered projections | Corrections | One changed cell | Before | After |
|---|---:|---:|---|---:|---:|
| Qwen2.5 | 27 → 28 | 23 → 24 of 90 | [24, 62] | 1,134 | 0 |
| Qwen3 | 101 → 102 | 130 → 131 of 175 | [67, 35] | −5,691 | 10,670 |

For Qwen2.5, all 4,864 codes of row 24 equal the zero point.
[Replay the full captured tensors](MERCURY.md) including the unrestricted
A → D change. For Qwen3 the activation row is nonzero. Its layer 14
attention output has 175 clipping events in 91 cells. The additional
correction comes from channel 1570 paired with 1571. Their uncentered
sum 218 × 108 + 208 × 123 = 49,128 exceeds 32,767 by 16,361.

[Correction.lean](Correction.lean) checks the whole tensor for a
single change by exactly the pair defect. It also bounds arbitrary
partial corrections in int32. For a centered zero row it additionally
recomputes every column with the original weights and proves the result
for every ordering of the widened partial sums.
The `gain` score records compare the two prefixes, then the two
neighboring corrections, then each retained subset to the local safe
layout. These investigations reuse one question, so their repeated
measurements do not increase the sample size.

## The same adjacent swap in two graph layouts

`--adjacent` compares the original Qwen2.5 graph and a graph with
the other 167 projections reordered. In each, the same two-channel
swap **2247 ↔ 2248** is applied to layer 3's MLP down projection.
[The graph check](arc_factor.py) restores both source files byte for
byte after undoing that edit.

| Other 167 projections | No swap | With swap | Answers changed | Gained | Lost |
|---|---:|---:|---:|---:|---:|
| Original | 5 / 32 | 13 / 32 | 17 | 8 | 0 |
| Reordered | 4 / 32 | 15 / 32 | 26 | 13 | 2 |

All 4,861,952 words from the combined edits equal `perm`.
For individual questions, the two interventions can interact.

| ARC-Challenge row | Gold | Original | Swap only | Others only | Both |
|---|:---:|:---:|:---:|:---:|:---:|
| 2 | C | A | **C** | A | B |
| 3 | D | A | A | A | **D** |
| 4 | D | C | C | **D** | C |
| 14 | C | B | **C** | **C** | D |

[Layouts.lean](Layouts.lean) proves these patterns of correctness,
including independent score changes of ±1/32 for rows 2–4 and
±1/128 for row 14. Each edit alone gives the right answer on row 14,
while combining the edits gives the wrong one.

## Attribution

The questions and answer keys come from Allen Institute for AI,
[Clark et al., 2018](https://arxiv.org/abs/1803.05457).
The ARC-derived data in `arc.json`, `arc-qwen25.bin` and `arc-qwen3.bin`
are provided under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
We selected test prefixes, mapped labels to option indices and added
model scores and predictions. The files include no question text or
model files. See [model sources and terms](../deploy/README.md#model-sources).
