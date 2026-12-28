# Greedy Qwen2.5 generation on the unmodified ORT CPU provider

[简体中文](QWEN.zh-CN.md) · [Qwen3](QWEN3.md) · [ARC choices](ARC.md) · [MiniLM experiment and environment](README.md) · [A zero row](MERCURY.md) · [Original layout](DIRECT.md) · [Automatic corrections](GUARD.md)

We asked the [ONNX Community Qwen2.5-0.5B-Instruct INT8 export](https://huggingface.co/onnx-community/Qwen2.5-0.5B-Instruct)
“What is the capital of France?” on an emulated Haswell-v2 CPU.
The original graph repeated the question fragment. The graph with
two shared channel permutations returned “The capital of France is Paris.”
Both used signed weights and entered an AVX2 U8×S8 block in the unmodified
ORT 1.24.4 wheel. The original graph on the native AVX-512 VNNI host
also returned Paris.

## Run

Use the pinned environment and QEMU binary from the
[setup instructions](README.md#reproduce). MiniLM preparation can be skipped.
Run from the repository root. The [Qwen preparation step](../qwen/)
uses a separate output directory and the [pinned public files](../avx2/assets.json).

```bash
QOUT="$T/qwen"
"$PY" examples/qwen/run.py fetch --cache "$CACHE" --output "$QOUT"
"$PY" examples/qwen/run.py prepare --cache "$CACHE" --output "$QOUT" --offline
OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false "$PY" examples/mlas/qwen.py \
  --cache "$CACHE" --output "$QOUT" --qemu "$QEMU" --jobs 3 --custom --switch --wiki
```

The [driver](qwen.py) runs the three standard graphs `stock`, `perm` and
`recode`. Add `--guest-only` to skip the native comparison. Use `--jobs 1`
for one process at a time. Each process loads a roughly 512 MB model,
uses four intra-op threads, one inter-op thread, no intra-op spinning
and disabled graph optimizations. The optional `--custom` adds local
AVX2 controls in separate processes. The `stock`, `perm` and `recode`
runs never load the custom library.

For dynamic instruction evidence, run the following command separately
to avoid tracing the extra WikiText pass. It writes a fresh report.

```bash
"$PY" examples/mlas/qwen.py --cache "$CACHE" --output "$QOUT" --qemu "$QEMU" \
  --guest-only --exec-trace --jobs 3
```

QEMU logs match translated instruction bytes and an observed block entry
for U8×S8 on both `stock` and `perm`, and U8×U8 on `recode`. This witnesses
the kernel family. It does not count every instruction or prove its semantics.

## Token decisions and cache

The [26 prompt IDs and output hashes](qwen.json) fix the input including
the system message, role markers and final assistant prefix. Greedy
decoding uses the final row of each logit tensor, a budget of 16 and stop
IDs 151643 and 151645. There is no sampling, temperature or penalty.
Prefill processes all prompt tokens together. Each following invocation
consumes the previous winner and all 48 returned key and value tensors.

| Guest route | Generated IDs including any stop ID |
|---|---|
| `stock`, `raw` | `785 6722 315 9625 374 279 6722 315 9625 374 279 6722 315 9625 374 279` |
| `perm`, `recode`, `safe`, `sparse` | `785 6722 315 9625 374 12095 13 151645` |

The sixth decision is the first changed token. On the guest the stock
scores for ` the` and ` Paris` are 15.45148 and 12.49669. The permuted
scores are 11.84575 and 20.81867. The outputs within each table row
agree byte for byte across **every logit and KV tensor**, including
the 26 prefill positions. Native and guest outputs have different
floating-point hashes even where their generated tokens agree.

`--switch` holds the first token (785) and prefill cache fixed while
changing the decoder used for the remaining steps. Original prefill and
permuted decoding still repeat. Permuted prefill and original decoding
still answer Paris. The subsequent logits and KV tensors differ from
their respective unswitched runs. This isolates a dependence of the
token sequence on the prefill state for this prompt.

The report is `$QOUT/mlas-qwen/trace.json`. It includes the input IDs,
token IDs, five highest logits and SHA-256 of the token, logits and cache
at each step. Token bytes are little-endian int64. Logits and KV values
are row-major little-endian float32, with key then value per layer from
0 to 23. Aggregate hashes concatenate complete steps in order. The
driver also checks finiteness and bitwise preservation of the old cache prefix.

## Isolating one pair

```bash
"$PY" examples/mlas/qwen.py --cache "$CACHE" --output "$QOUT" --qemu "$QEMU" \
  --jobs 3 --guest-only --adjacent --audit
```

`--adjacent` tests two more standard ONNX graphs with graph optimization
disabled. Swapping only channels **2247 and 2248** of layer 3's MLP down
projection (zero-based) restores the Paris answer. The complementary
experiment applies the shared tables to the other 167 projections and
leaves this one untouched. Repetition returns. This comparison concerns
the generated tokens for one prompt. The logit and KV hashes differ
from the respective global runs.

[qproj.py](qproj.py) reads the actual Gather indices and signed weights
from the single-swap graph. [qorder](../../OrderMain.lean) certifies one
unsafe pair before and none after. The two moved indices attain the
minimum for this 4864 × 896 matrix. This is a bound on changed positions
under a permutation, independent of the prompt.

`--audit` exposes 96 quantized activation tensors, 96 zero points and
168 integer projection outputs in diagnostic copies. It confirms that
all original logits and KV tensors are bitwise preserved before checking
every captured int32 cell against the centered dot plus the signed pair
clipping correction. The two runs have different lengths.

| Guest graph | Integer outputs | Clipped pairs | Cells with nonzero correction |
|---|---:|---:|---:|
| Original prefill | 7,907,328 | 218 | 71 |
| Original subsequent steps | 4,561,920 | 318 | 105 |
| Permuted, all steps | 10,036,224 | 0 | 0 |

In the original prefill at positions 16 and 25, column 62 of the affected
projection reads four activation bytes equal to the zero point 253.
The weights are `[-7, -127, 3, 0]`. The first raw pair clips from −33,902
to −32,768 even though the ideal centered four-term dot is zero. The
full column gives 1,136 and 1,141 in place of 2 and 7 on these same inputs.
[Adjacent.lean](Adjacent.lean) proves the local change of 1,134 with
arbitrary surrounding pairs. It does not assume that earlier layers
produce the same inputs when the entire graph is permuted.

## Exact greedy check

[Greedy.lean](../../Quantization/Greedy.lean) proves that acceptance is
equivalent to a well-sized trace, finite binary32 rows, earliest maxima
and stopping exactly at the first stop ID or budget. It proves uniqueness
for fixed bytes. The driver saves the final vocabulary row from every
step and runs `qgreedy` on the full 151,936 scores per decision.

```bash
lake --wfail build qgreedy
python3 examples/mlas/test_greedy.py
.lake/build/bin/qgreedy "$QOUT/mlas-qwen/perm.logits.f32" 785 6722 315 9625 374 12095 13 151645
```

The proof starts at the captured logits. Correct execution of ORT, the
KV handoff, file capture and model conversion are empirical checks.

## Fixed WikiText block

`--wiki` tokenizes the [WikiText-2 raw test split](https://huggingface.co/datasets/Salesforce/wikitext/tree/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1)
joined with two newlines between rows and no added special tokens.
The first 128 inputs predict tokens 1 through 128 with a fresh cache.
Cross-entropy uses float64 arithmetic after reading the FP32 logits.

| CPU | Graphs | Top-1 matches out of 128 | Perplexity |
|---|---|---:|---:|
| Guest | `stock`, `raw` | 23 | 767.92 |
| Guest | `perm`, `recode`, `safe`, `sparse` | 46 | 47.53 |
| Native | `raw` | 25 | 807.60 |
| Native | `stock`, `perm`, `recode`, `safe`, `sparse` | 50 | 44.55 |

These are single-block measurements. They do not estimate whole-corpus
quality or performance on physical Haswell hardware.

## Default ORT graph optimizations

```bash
"$PY" examples/mlas/qwen.py --cache "$CACHE" --output "$QOUT" --qemu "$QEMU" \
  --jobs 3 --wiki --optimized --adjacent
```

`--optimized` adds sessions using ORT's [default optimization level](https://onnxruntime.ai/docs/performance/model-optimizations/graph-optimizations.html).
The driver checks that a fresh session selects `ORT_ENABLE_ALL`, keeping the
same CPU provider, inputs and thread settings. For each graph it repeats
the run in a separate session with graph export enabled. Every logit,
KV byte and token must match the session without export. Temporary
hardware-specific ONNX files require about 650 MB per optimized graph
and are removed after inspection.

The optimized original on the guest starts with token 2610 and produces
“You're a helpful assistant, but you're not a helpful assistant. I'm”.
Both repairs and the single swap answer Paris. With only the other 167
projections permuted, the output begins “You are a Python program.”
All three standard graphs answer Paris on the native CPU. On each CPU
the optimized `perm` and `recode` agree byte for byte throughout the
prompt, generation and fixed WikiText block.

| Guest graph | Nodes before → after | MatMulIntegerToFloat | DynamicQuantizeMatMul | WikiText hits / 128 | Perplexity |
|---|---:|---:|---:|---:|---:|
| `stock` | 3,264 → 2,237 | 118 | 48 | 25 | 687.92 |
| `recode` | 3,264 → 2,237 | 118 | 48 | 46 | 51.12 |
| `perm` | 3,360 → 2,381 | 166 | 0 | 46 | 51.12 |
| `adjacent` | 3,265 → 2,239 | 119 | 47 | 51 | 37.15 |
| `except` | 3,359 → 2,379 | 165 | 1 | 25 | 661.14 |

The remaining two `MatMulInteger` nodes in every row are the gate and up
projections in layer 14. They share the product of the quantization
scales in the optimized graphs. The three native standard runs agree
at 49 hits and perplexity 59.54. The figures describe one 128-token
block and must not be used to rank repairs for other inputs.

[qfusion.py](qfusion.py) matches every projection by node name, traces its
activation back to the float input, and compares its source tensor name,
Gather indices and axis, weight, scale and zero point with the original.
It checks constant shapes, data types and content hashes. The `optimized`
section of `trace.json` lists every projection's operator and all operator
counts. These graph checks do not establish the layout of packed weights
inside a kernel or attribute a floating-point change to a specific fusion.
Add `--exec-trace` for guest instruction evidence. The integer-cell audit
above remains specific to the unfused graphs.

## Streaming teacher-forced predictions

The same executable checks independent decisions without a stop rule.
Supply a row-major file of little-endian binary32 logits, followed by a
file of the claimed **predictions** as little-endian signed int32 values.
These IDs are the model's choices, separate from the reference next tokens.

```bash
.lake/build/bin/qgreedy --rows "$LOGITS" "$PREDICTIONS" 151936 128
```

The last two arguments are optional. They default to 151,936 columns and
128 rows per block, or 77,791,232 logit bytes. A shorter final block is
allowed. The driver rejects empty inputs, extra bytes and truncated files.
It returns 0 on success, 1 for rejected data or 2 on usage or I/O errors.
The JSON fields `rows` and `blocks` count fully accepted blocks and their rows.

For each block, `Quantization.Greedy.Rows.check_iff` proves equivalence to
the byte extents, finiteness of every cell and exact agreement with
`ArgMax.first`. The native loop loads four bytes into a bounded word.
Both signs of zero have the same key, ties favor the earliest index, and
negative or out-of-range IDs fail. The proof links this comparison to
integer values scaled by 2⁻¹⁴⁹. The theorem `stream` extends this contract
to the ordered concatenation of all accepted blocks. `stream_unique`
shows that different partitions of identical logit bytes cannot yield
different accepted predictions. The `--wiki` run checks all 128 choices
and writes the ID files alongside the trace. File I/O, reference-token
alignment and perplexity remain outside the proof.
