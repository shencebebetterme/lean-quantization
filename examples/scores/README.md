# Replaying the first maximum of every BANKING77 score row

[简体中文](README.zh-CN.md)

The MiniLM AVX2 experiment produced two 3,080 × 77 matrices of binary64
cosine scores. Lean checks **474,320 finite scores and 6,160 decisions**.
The proof covers the first maximum in every row, both prediction arrays,
the labels and the ordered list of every transition. Nanoda independently
checks the exported proof.

| From the exact integer lowering (`recode`) to the saturating AVX2 path (`raw`) | Rows |
| --- | ---: |
| Different first maximum | 54 |
| Correct → incorrect | 15 |
| Incorrect → correct | 19 |
| Incorrect → different incorrect | 20 |
| Correct predictions | 2,606 → 2,610 |

[banking77.json](banking77.json) records every zero-based test ID in each
category, both correct counts and the five input hashes. A net gain of four
correct predictions hides fifteen regressions. This is a result on a fixed
test set and frozen centroids.

## Run the checks

From the repository root, use the pinned Lean toolchain and Python 3.10+
with its standard library. The replay needs `leanchecker`, `leanexport`
and `nanoda_bin` under `lake env`. No model or network is needed for the
offline checks once the toolchain is installed.

```sh
python3 examples/scores/check.py
SCORE_STRESS=1 python3 examples/scores/check.py ReplayTest.test_dense
```

[Four observed rows](sample.json) cover unchanged, corrected, regressed and
different incorrect predictions. The offline proof uses positions 0–3 in
this subset. Full replay with matching hashes checks the four rows against
original IDs 1, 3, 93 and 138. Other tests reject late ties, nonfinite
losers, incorrect labels outside the class range, truncated buffers,
extra bytes and changes to even a single low bit of a losing score in
the file compared with an existing proof. The optional stress case uses
3,080 nonpositive rows per matrix, including signed zeros, with a change
at every position.

For the full proof, `OUT` is the output directory of the
[AVX2 experiment](../avx2/run.py). To generate it on an AVX2 Linux host
with a C++17 compiler and a CPython 3.13 virtual environment, run the first
three lines below. Skip the installation and experiment if the files
already exist.

```sh
OUT=.work/avx2/run
python3 -m pip install -r examples/avx2/requirements.txt
python3 examples/avx2/run.py all --output "$OUT"
python3 examples/scores/replay.py "$OUT" --banking77 > "$OUT/scores.json"
```

* `--banking77` requires the recorded labels, both prediction arrays,
  both correct counts and the exact ID lists. BLAS or platform differences
  can change score bits. The report includes all five SHA-256 values
  and `banking77AllBytesMatch`.
* `--exact-bytes` additionally requires both recorded score hashes.
* Without either option the same proof works on a new cohort. Supply
  `--classes N` for 1–256 classes, default 77.
* `--keep NEW_DIR` retains the generated `ScoreReplay.lean`, the exact
  `export.jsonl` checked by Nanoda and `nanoda.json`. All contain or
  accompany the original data. Use a new directory outside source control.

One local run on the five recorded files took 39 seconds with a peak
resident size of about 1 GiB. This excludes model inference. Compilation
and checking use two Lean threads. The generated module and proof stream
are temporary by default.

## What the proof reads

Each file is headerless. The number of rows equals the nonzero byte
length of `labels.bin`. Both matrices use the same test and class order.

| File | Layout |
| --- | --- |
| `recode.scores.bin`, `raw.scores.bin` | Row-major IEEE-754 binary64, little-endian, 8 × rows × classes bytes each |
| `recode.pred.bin`, `raw.pred.bin` | One unsigned byte per row, zero-based class index |
| `labels.bin` | One unsigned byte per row, zero-based true class |

[Score.lean](../../Quantization/Score.lean) decodes each finite word as
an integer in units of 2⁻¹⁰⁷⁴. The signed magnitude of its bit pattern is
an order-preserving key. Both zero encodings have key zero.
[ScorePacked.lean](../../Quantization/ScorePacked.lean) proves that four
packed comparisons are necessary and sufficient for the given in-range
index to be first. One excludes all infinities and NaNs. Two compare
the unsigned ranks `max(k, 0)` and `2^63 - 1 + min(k, 0)` of every key
against the candidate. The last enforces a strict comparison at every
earlier index. A guard bit in each 64-bit lane prevents cross-lane
borrowing. The resulting `accept_iff` concerns exact decoded integers.

[ScoreCohort.lean](../../Quantization/ScoreCohort.lean) relates these checks
to `ArgMax.first` over successive eight-byte reads. Each proof block holds
up to 40 rows as little-endian integer literals. `by decide +kernel`
checks the supplied indices, labels, widths and proposed summary.
`Checked.append` forces consecutive offsets. The seven exported roots
include equality of all recomputed predictions, the exact summary after
recomputation, an iff for membership in the change list, distinct IDs,
transition accounting and all totals.

The [export reader](score_export.py) follows the type of
`ScoreReplay.checked` through the actual block list, reconstructs the
five buffers and compares every byte and every summary field before
passing the same stream to Nanoda. This check always runs, even when the
snapshot is disabled. The byte comparison and input provenance are
external to Lean. The theorems start at observed score words and labels.
They leave tokenization, model execution, centroid training and
floating-point arithmetic upstream of those words outside their scope.
