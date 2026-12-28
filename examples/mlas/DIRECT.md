# One integer changed the answer in the original channel layout

[简体中文](DIRECT.zh-CN.md) · [ARC protocol](ARC.md) · [Separate prefix intervention](MERCURY.md) · [Automatic corrections](GUARD.md)

On the 62-token question **Mercury_7250058**, the published signed
Qwen2.5-0.5B-Instruct graph chose **A**. In a diagnostic copy, changing
**one of 55,552 integers** from **1,000 to 0** changed both the
four-choice answer and the unrestricted vocabulary winner to the
correct **B**. All original channel orders, weights and other integers
at this projection stayed fixed. No earlier correction was applied.

## Check the captured bytes

Use Python 3.13 and the repository Lean toolchain from the repository root.

```bash
python3 examples/mlas/direct.py
```

The offline check needs no model, NumPy, ORT or QEMU. It reads all five
[activation and integer captures](direct/manifest.json) and six full
vocabulary rows. [Direct.lean](Direct.lean) checks the following three
comparisons. All indices start at zero. Positions index the input tokens.
Each case uses its own original graph output as the baseline.

| ARC sample | ID | Tokens | Only changed cell | Old → new | Four choices | Full vocabulary | Radius |
|---|---|---:|---|---:|:---:|:---:|---:|
| 10 | Mercury_7250058 | 62 | [44, 62] | 1,000 → 0 | A → **B** | 362 → **425** | 1/8 |
| 14 | Mercury_7212993 | 39 | [12, 62] | 1,000 → 0 | B → **C** | 425 → **356** | 1/8 |
| 3 | Mercury_407327 | 91 | [78, 62] | 1,134 → 0 | A → **D** | 330 → **422** | 1/32 |

Each of the **151,936 scores** in each row can move independently
by up to the displayed radius without changing the unrestricted or
four-choice winner. The proof uses integer units of 2⁻¹⁴⁹. Both
signs of zero compare equally and all scores must be finite.
Token 330 falls outside the four options. The other five vocabulary
winners in this table coincide with the indicated letters.

The smallest gap between the two highest vocabulary scores in the
sample 10 comparison is 0.35340404510498047. The first two choices
were A and C at baseline. At the corrected output B beats A by
1.471409797668457. The minimum vocabulary gap on sample 14 is
0.29757213592529297. Both comparisons survive an independent ±1/8
change in each score, including non-answer tokens.

```bash
python3 examples/mlas/direct.py --proof
python3 examples/mlas/test_direct.py
```

The first command also regenerates the 84 four-choice comparisons
below with [the ARC proof generator](../arc/prove.py) and runs
`leanchecker`, `leanexport` and `nanoda_bin` under `lake env`.
Within each route the record order is 3, 10, 14, 21, 24 with rows
sorted by position inside each sample. Baseline scores repeat once
per intervention. The second command tests corrupt or missing bytes,
a second cell change, a non-finite logit and an insufficient margin.
[check_proof.py](check_proof.py) independently checks the generic
theorems and the three fixed choice records.

## What changed

In layer 3's MLP down projection, each selected row has **4,864**
activation bytes equal to its zero point. The exact centered dot
product with any column is zero. The signed weights in column 62 at
K indices 2246 and 2247 are −7 and −127. The AVX2 path clips the pair
sum before subtracting the zero-point contribution. For a zero point
of 252, the uncentered sum −33,768 becomes −32,768 and leaves **+1,000**.
For 253, the corresponding residual is **+1,134**. All other 895
columns of the selected row are zero.

We used the unmodified ONNX Runtime 1.24.4 CPU provider on QEMU
Haswell-v2 with graph optimizations disabled. The [instrumentation](direct_run.py)
adds a standard int32 Add after that projection and exposes the
activation, zero point, original and adjusted outputs. Undoing the
change restores the serialized source graph byte for byte. A zero
adjustment reproduces the uninstrumented graph's complete final
vocabulary row. Each trial changes a single tensor entry. It uses an
input-specific measured correction to diagnose a causal effect in
this execution. It is not a general inference algorithm.

Each [session](direct_worker.py) starts with zero adjustment, runs
each individual edit in its group, repeats them in reverse order,
then finishes with zero adjustment. Every repeat reproduced the
entire vocabulary row, activation and integer tensors byte for byte.
The intervention sites were selected after looking at the data.

## The control matters

| Sample | Gold | Original | Swap 2247 ↔ 2248 only | Other 167 projections only | Both | Single cell above |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| 10 | B | A | C | A | D | **B** |
| 14 | C | B | **C** | **C** | D | **C** |
| 3 | D | A | A | A | **D** | **D** |

On sample 10 only the scalar intervention in this table answers
correctly. On sample 14 each permutation edit alone answers correctly
but combining the edits produces D. The two-edit vocabulary rows
match the full signed two-table permutation byte for byte on all
32 [ARC prompts](ARC.md). These comparisons concern the effect on
model answers. Correct integer arithmetic need not improve a benchmark
answer on every question.

For sample 3, correcting **position 24 alone** in the original
layout still answers A. The [other experiment](MERCURY.md) fixes
the first 27 projection permutations and 23 other corrections.
Changing position 24 in that different context gives D.

## All 42 positions, including negative results

A native AVX2 control first screened centered rows of the 27 guest
errors. The follow-up retained the first stock-to-permutation gain
(sample 3) and every guest error whose original unrestricted winner
was an offered letter (10, 14, 21 and 24). Every centered zero row
on these five prompts was tested individually in both environments.
The first 16 samples are ARC-Challenge and the rest are ARC-Easy.

| Sample | ID | Zero rows | Guest correct after one edit | Guest full winner is gold | Native AVX2 correct after one edit |
|---|---|---:|---:|---:|---:|
| 3 | Mercury_407327 | 15 | 6 | 1 | 7 |
| 10 | Mercury_7250058 | 10 | 3 | 2 | 4 |
| 14 | Mercury_7212993 | 8 | 6 | 2 | 6 |
| 21 | CSZ20679 | 7 | 0 | 0 | 1 |
| 24 | MCAS_2001_5_19 | 2 | 0 | 0 | 0 |

On the guest, the correct unrestricted token won at sample 3 position
78, sample 10 positions 20 and 44, and sample 14 positions 12 and 37.
These are **42 interventions on five selected questions**. They cannot
estimate accuracy. The native AVX2 control uses the [PairRaw implementation](../avx2/kernel.cc)
on the EPYC host, keeping the other ORT operators native. Its sample
10 baseline already answers B. All five activation matrices and all
47 projection snapshots matched the guest exactly. Of the 47 vocabulary
rows, 43 differed bytewise and eight gave different four-choice answers.

## Reproduce inference

After the [ARC setup](ARC.md#reproduce), run

```bash
"$PY" examples/mlas/arc.py --family qwen25 --cache "$CACHE" --output "$QOUT" \
  --qemu "$QEMU" --jobs 4 --direct --custom --library "$QOUT/kernel.so"
```

`--direct` includes the adjacent-swap controls. Use `--guest-only`
and omit `--custom --library "$QOUT/kernel.so"` for standard ORT
alone. `--resume` reuses completed files. `--replay` verifies existing
captures without inference. The live run verifies the question selection,
hashes, all repeat calls and the full projection outputs. For the three
highlighted cells [Correction.lean](Correction.lean) additionally checks
the actual weight matrix, all 896 columns on the selected row and
arbitrary orderings of widened partial sums. [Choices.lean](Choices.lean)
and [qgreedy](../../Quantization/Greedy.lean) verify every route's
offered words and vocabulary winners.

Each `*-integers.xz` file holds the uint8 activation matrix, the raw
int32 output and all single-edit int32 outputs in increasing order of
position. The `*-stock.xz` and numbered score files store the original
and selected intervention's final FP32 logit rows. All arrays are
row-major and little-endian. The [manifest](direct/manifest.json)
binds these to model, input and vocabulary hashes. Index `-1` denotes
the unmodified baseline. The proof covers the captured bytes and
their stated arithmetic. Graph construction, tokenization, QEMU and
the intervening floating-point computation remain empirical.

[ARC attribution](ARC.md#attribution) applies to this selection,
derived scores and tensors under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
The bundle contains no question text or model files.
