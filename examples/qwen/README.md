# When two quantized zeros change Qwen's answer

[简体中文](README.zh-CN.md) · [Full results](qwen.json) · [Reproduce](#reproduce) · [Kernel theorem](../../Quantization/Pair/Zero.lean) · [Unmodified ORT](../mlas/QWEN.md) · [oneDNN register trace](../onednn/Qwen.md)

> What is the capital of France?

| CPU path | Greedy output with a 16-token budget |
|---|---|
| Direct signed AVX2 dot | The capital of France is the capital of France is the capital of France is the |
| Same weights in a checked channel order | The capital of France is Paris. *(stop)* |
| Original graph on the measured VNNI host | The capital of France is Paris. *(stop)* |

The first change is **token six**, ID 12095 (` Paris`) becoming 279 (` the`).
Both the original and the reordered standard ONNX graphs exhibit this contrast
on the **unmodified ONNX Runtime 1.24.4 CPU provider** under
[QEMU Haswell-v2](../mlas/QWEN.md) with optimizations disabled.
An independently compiled AVX2 kernel and oneDNN on real x86 hardware
give the same sequences. Floating-point bytes differ across instruction sets.

The experiment uses the complete
[Qwen2.5-0.5B-Instruct INT8 export](https://huggingface.co/onnx-community/Qwen2.5-0.5B-Instruct/blob/22942cb7d7ba4cc81bb4673549ca4d4614469b5e/onnx/model_int8.onnx).
All 24 layers execute. Decoding copies the 48 returned KV tensors into
the next invocation. The repair gathers activation bytes along K and
reorders signed weight rows offline. It adds no matrix multiplies and
changes no scales or zero points. The source graph has 3,264 nodes,
the portable repair 3,360.

## How far does the repair generalize?

The reference shifts every S8 weight **and its zero point** by 128 and
uses U8×U8 integer matmul. Every centered product is preserved. The
original signed export running on a VNNI-capable EPYC 9654 gives the same
bytes as this independently constructed reference in the controlled run.

| Path | Changed generations / 128 | Stopped by token 16 | Correct next tokens / 299,077 | Perplexity |
|---|---:|---:|---:|---:|
| Recode, stock VNNI or standard reordered graph | 0 | 59 | 79,547 | 102.534 |
| Direct AVX2 or capped oneDNN | 128 | 5 | 33,457 | 1,962.747 |
| Reordered AVX2 or reordered oneDNN | 0 | 59 | 79,547 | 102.534 |
| Sparse correction | 0 | 59 | — | — |
| Correct only site 167 on the direct path | 92 | 58 | — | — |
| Only site 167 allowed to saturate | 128 | 3 | — | — |
| Correct only layer 21 output channel 490 | 128 | 5 | — | — |
| Only that channel allowed to saturate | 51 | 55 | — | — |

**Generation.** One fixed question and 127 public BANKING77 test requests
with the same summarization instruction. We select one request per intent
in class order, then a second for each of the first 50 classes. The
[tokenizer and prompt template](decode.py) are fixed. We use first-index
greedy selection, one request at a time, no sampling or penalties. End IDs
151643 and 151645 count towards the budget. Exact token equality measures
reproducibility, not answer quality. The direct path first diverges at
steps 1, 2, 3, 4 and 6 on 107, 14, 4, 2 and 1 requests respectively.
We also digest every logit and KV tensor at every step, including prefill.

**Teacher forcing.** We join all rows of the unfiltered
[WikiText-2 raw test split](https://huggingface.co/datasets/Salesforce/wikitext/tree/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1),
including empty rows, with two newlines. No chat template or special
tokens. 299,078 IDs yield 299,077 predictions in 2,337 windows, including
the final 69 positions. Reset the cache after each 128 inputs. Every
position predicts the actual next token, so both paths see identical
prefixes. Compute the log-sum-exp in binary64 and exponentiate the mean
negative log likelihood. These numbers depend on this exact serialization
and context policy.

* The direct path changed 234,614 top IDs (78.45%). It lost 52,320
  correct answers and gained 6,230. Its mean loss was higher in all
  2,337 windows, with a per-window median increase of 2.958 nats.
* Original VNNI, U8 recode and all three ordered paths have the same
  logit stream digest. Capped oneDNN and the AVX2 plugin have the same
  different digest. Each digest covers **45,440,563,072** f32 values.
* [Compiled Lean](../../Quantization/Greedy.lean) checks actual selected
  tokens against all finite f32 vocabulary values, treating signed zeros
  as equal. The generation check enforces the stopping rule. The
  teacher-forced row check has no stopping rule. Each of `raw`, `recode`
  and `safe` passed for every request and all 299,077 predictions.
  The [report](qwen.json) records per-path coverage, input revisions
  and output digests. Other paths have a checked first request.

## Locate the discrepancy

The standalone question has 26 input tokens. At layer 3 (zero-based),
the down projection in the feed-forward block has one risky pair in its
entire 4864 × 896 matrix. K positions 2246 and 2247 have signed weights
−7 and −127 in output column 62. The two activation bytes are both 253,
also the activation zero point. Their exact centered contribution is 0.

```text
uncompensated pair   253 × (−7 − 127)   = −33,902
saturated to i16                         = −32,768
after compensation   −32,768 − (−33,902) =  +1,134
```

The [Lean theorem](../../Quantization/Pair/Zero.lean) gives a sharp
threshold. All pairs of signed weights preserve two zeros if and only
if the unsigned zero point is at most 128. For this particular pair
the defect is `max(0, 134z − 32768)`. The [concrete proof](zero.py)
checks all 4,864 bytes of each of two rows and their shared column.
It identifies the only exposed pair and proves both centered references
and both direct i32 results for any order of reduction after widening.

| Prefill row | Centered dot | Direct dot | First winner after injecting only this error |
|---|---:|---:|---|
| 16 | 2 | 1,136 | 785 → 49000 |
| 25 | 6 | 1,140 | 785 → 290 |

At row 25, exactly one of the 4,864 codes differs from 253. A debugger
[observes oneDNN writing 1,140](../onednn/Qwen.md) at this output.
We also run the [intervention graph](isolate.py) with exactly one
event enabled at a time. Of 405 reachable events on the reference
trajectory up to and including decision six, only these two changed a
winner in this window. With all errors enabled the **first** winner
is unchanged. Errors interact downstream.

Frequency alone is a poor guide here. Layer 21 channel 490 accounts for
343 of the 405 events, yet fixing this channel in every invocation still
leaves all 128 sequences changed. Conversely, correcting only the single
pair in layer 3 restores Paris, and still leaves 92 changes. These are
post hoc ablations of this model and cohort.

## Lowering contract

The [adjacent-pair kernel](../avx2/kernel.cc) multiplies unsigned by
signed bytes, saturates each two-product sum to i16, widens, and applies
zero-point compensation. [The pair is exact](../../Quantization/Pair/Scalar.lean)
for **every** U8 input iff `−128 ≤ b + c ≤ 128`. Standard U8×U8 recoding
and an [explicit sparse repair](../../Quantization/Pair/Repair.lean) give
two alternatives. Check this contract against the actual backend. A
different K packing, tiling or epilogue requires separate review.

| Input width | Matrices | Output columns | Unsafe pairs before → after | Table entries moved |
|---:|---:|---:|---:|---:|
| 896 | 144 | 282,624 | 696 → 0 | 335 |
| 4,864 | 24 | 21,504 | 19 → 0 | 19 |

The original 715 unsafe pairs among 178,913,280 touch 539 output columns
in 123 of the 168 matrices. The checked transformation uses just **two**
shared index tables (46,080 bytes of i64 data) for 96 activation gathers.
Each original slot pair with any unsafe column must move at least one
slot. The two tables meet this lower bound. Therefore **354 moved table
entries are minimal** under the one-table-per-width policy, even against
permutations that can move both parities. This is not a latency optimum.

[layout.py](layout.py) checks the edited graph against the deterministic
rewrite, extracts both Gather tables and concatenates corresponding weight
columns. [qorder](../../Quantization/Pair/Order.lean) checks the actual
357,826,560 signed bytes on each side, the permutation, pair safety and
minimality. The theorem relates each accepted byte-level dot to the source
under a K-matched gather. The checked-in orders can also be regenerated
with a SciPy assignment. Solver optimality is unnecessary for soundness.

## Reproduce

From the repository root on x86-64 Linux with AVX2, Python 3.13, Lean,
GCC with C++17 and GNU binutils. Allow at least 10 GiB free disk space
and 16 GiB RAM for serial replay. No Python code runs from the model hub.
[Input files](../avx2/assets.json) are pinned by revision, size and SHA-256.
Only load native libraries and prepared graphs from trusted directories.

```sh
python3.13 -m venv .venv
. .venv/bin/activate
python -m pip install --only-binary=:all: -r examples/avx2/requirements.txt
export CACHE="$PWD/.work/avx2/cache" OUT="$PWD/.work/qwen"
python examples/qwen/run.py prepare --cache "$CACHE" --output "$OUT"
python examples/qwen/run.py generate --cache "$CACHE" --output "$OUT"
python examples/qwen/run.py wiki --cache "$CACHE" --output "$OUT" --wiki-blocks 1
python examples/qwen/run.py wiki-check --cache "$CACHE" --output "$OUT"
python examples/qwen/report.py --cache "$CACHE" --output "$OUT" "$OUT/quick.json"
```

`generate` defaults to the fixed question. `wiki` defaults to the entire
split. `wiki-check` re-executes three paths, verifies each logit block's
digest, then checks its winners in Lean. A temporary 78 MB file is reused.
Supply `--tmp /dev/shm` to use RAM-backed storage. To replay a single mode
append `--modes raw` to the corresponding command.

The full study below uses the [oneDNN build](../onednn/README.md),
starts in a new output directory and takes hours on CPU. After `fetch`,
the model and dataset steps accept `--offline`. The diagnostic re-runs
two controls and hundreds of single interventions. The optional `--workers`
sets the number of concurrent interventions.

```sh
export OUT="$PWD/.work/qwen-full"
JOBS=4 examples/onednn/build.sh
qwen_replay() { python examples/qwen/run.py "$@" --cache "$CACHE" --output "$OUT"; }
qwen_replay fetch
qwen_replay prepare --regenerate --onednn-prefix .work/onednn-3.15/install
qwen_replay generate --prompts 128 --modes recode raw safe --check-all
qwen_replay generate --prompts 128 --modes stock perm sparse dnnl dnnl-safe
qwen_replay diagnose --workers 4
python3 examples/qwen/zero.py "$OUT"
qwen_replay ablate --prompts 128
qwen_replay wiki
qwen_replay wiki-check
python examples/qwen/report.py --full --cache "$CACHE" --output "$OUT" "$OUT/report.json"
```

The zero proof uses `leanchecker` and Nanoda on a locally generated
Lean module containing model data. Keep the run directory private.
`--full` checks cohort size, controls, the column proof and all three
complete Lean replays. A single logit or KV mismatch in a required repair
fails the report. The original ORT CPU provider can dispatch differently
on different machines.

### Recheck IDs across Parquet row groups

The generated files deliberately reverse the candidate rows and store
17 examples per Parquet row group. In a checkout of
[lean-apache-arrow](https://github.com/shencebebetterme/lean-apache-arrow) using its
Python environment, keep the same absolute `OUT` and run the following.
The proof reconstructs list values by key and checks the first differing
token, even across different list lengths.

```sh
python scripts/generation_demo.py --input "$OUT" --trace --certify --output "$OUT/arrow-proof"
```

The expected difference counts are 128 for `raw` and 0 for `repaired`.

## Limits and attribution

The proof covers a specified byte-level kernel, layout check and captured
decisions. It assumes the extracted tensors, the graph-to-kernel mapping,
and the checker I/O. It does not prove the model's floating-point operators,
tokenizer, graph parser, runtime, compiler, JIT or hardware. The diagnostic
graph uses standard ONNX arithmetic to toggle saturation events. Sampling
alone gives no general guarantee about other prompts or other models.
The [optimized ORT experiment](../mlas/QWEN.md) has a separate numerical
baseline. Changing fusion, ISA or batching can change results.

[Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)
is marked Apache-2.0. [BANKING77](https://huggingface.co/datasets/PolyAI/banking77)
by PolyAI is [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
[WikiText](https://huggingface.co/datasets/Salesforce/wikitext)
by Merity et al. derives from Wikipedia and is
[CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/).
We select, tokenize, window and score the data locally. Only measurements,
small diagnostics, code and channel indices are published here. No original
utterances, corpus text, model weights or captured rows are bundled.
