# A deployment gate for signed ONNX decoders

[简体中文](README.zh-CN.md) · [Check your own model](#check-a-local-export) · [What is optimal?](../assignment/ORDER.md) · [Qwen on stock ORT](../mlas/QWEN3.md)

Which CPU exports can use a saturating U8×S8 dot without changing the
integer result? The answer depends on the **actual pairs of weights in each
output column**. The procedure checks the serialized graph, its external data
and the transformed operands. It requires no calibration data.

| Community INT8 export | Projections | Signed weight bytes | Unsafe pair/column positions | Tables | Moved entries |
|---|---:|---:|---:|---:|---:|
| [Qwen2.5-0.5B-Instruct](../qwen/README.md) | 168 | 357,826,560 | 715 | 2 | 354 |
| [Qwen3-0.6B](evidence/qwen3.json) | 196 | 440,401,920 | 2,283 | 4 | 639 |
| [Helium-1-preview-2B](evidence/helium.json) | 169 | 2,049,638,400 | 526 | 3 | 382 |
| [Granite-3.0-2B-Instruct](evidence/granite.json) | 280 | 2,432,696,320 | 0 | 0 | 0 |

The last two exports have external weights. All four signed results have
**zero remaining risks** under the adjacent-pair contract. Granite needs
no graph change. Each count of moved entries charges a shared table once,
including all projections consuming the same activation as one group. The
[global certificates](../assignment/ORDER.md) compare against every partition
of these groups. A moved entry counts a displaced K index. Dense Gather
traffic and measured inference latency are different quantities.

## Check a local export

Use a trusted, immutable local directory. Run these commands from the project
root in a Python 3.13 environment with the pinned Lean toolchain.

```sh
python -m pip install -r requirements-model.txt
lake --wfail build qorder qserve
export MODEL=/path/to/decoder.onnx
export OUT="$PWD/.work/repaired"
python examples/deploy/check.py inspect "$MODEL" --require-all
python examples/deploy/check.py direct "$MODEL" --require-all
```

`inspect` measures exposure. `direct` returns nonzero if any covered pair
fails the universal test. In a release job, require success for the exact
artifact you will serve. For a vulnerable model, use a new output directory.

```sh
python examples/deploy/check.py repair "$MODEL" --candidate "$OUT" --require-all
python examples/deploy/check.py verify "$MODEL" --candidate "$OUT" --require-all
```

`repair` writes `model.onnx`, any external files and `report.json` only
after successful checking. `verify` rebuilds into a temporary directory,
compares whole-file sizes and SHA-256 digests, then checks the supplied
candidate's actual bytes again, without trusting its report. Supply the
same options to both commands. Use `--tmp DIR` for local scratch.

| Method | Behavior |
|---|---|
| `auto` (default) | Keep clean activation groups in the original order. Recode all projections sharing a risky activation to U8. No added Gather. |
| `recode` | Recode every signed weight and zero point using XOR 128. Use an exact U8×U8 backend. |
| `order --plan FILE` | Apply one certified order per group. Preserve signed weights and gather the quantized activation along the final axis. |
| `hybrid --plan FILE` | Recode complete groups omitted by a partial order plan. |
| `direct` | Require a clean identity order for all groups. |

Select a method with `--method`. A plan lists graph node indices and one
permutation for each group of indices. The checker accepts solver output
or the [compact plans](plans/). It checks coverage, actual Gather inputs,
zero points and complete matrices, including every unchanged row.

Without a plan, `auto` keeps 26 of 168 [Qwen2.5 projections](evidence/qwen-auto.json),
20 of 196 on Qwen3 and 35 of 169 on Helium signed. Some individually
safe projections follow a sibling into the unsigned route because
the policy keeps the whole activation group together.

## Verify the graph pair without a plan

```sh
python examples/deploy/chain.py "$MODEL" "$OUT/model.onnx" --output plan-check.json
```

For Qwen3, install `onnxruntime==1.24.4` and pass `--ort-extensions`.
Use private local scratch with space for both sets of projection operands.
The checker needs every MatMulInteger to have a supported static weight.
It reads both graphs without a stored report or solver file.

* [Python](chain.py) compares graph signatures, unrelated constants and
  external data including padding. It permits private single-use names
  for inline operands and inlines added private last-axis Gather nodes.
* [qserve](../../ServingMain.lean) compares normalized node payloads
  and wires in order, requires exactly one descriptor per projection
  and checks its physical operands. The [12 accepted plans](evidence/chains.json)
  include both Helium orders. Counting each source once gives 12,104 nodes,
  813 projections, 5,280,563,200 weights and 942,613 zero-point bytes.
* [Site.correct](../../Quantization/Deployment.lean) covers signed
  paired execution and recoded U8 tiles. [generate_eq](../../Quantization/Serving.lean)
  lifts this to any token budget, including early stop and final cache
  contents, **if the remaining computation and sampling state are the
  same**. Batch size, activations and zero points can vary every step.
  A [two-projection example](../../tests/Serving.lean) changes the branch
  when the original unsafe order is allowed through.

The general proofs replay in the kernel. The large plans run through
compiled Lean. Parsing, normalization, file I/O and actual backend behavior
remain trusted or tested separately. A compiler changing floating-point
expressions can violate the common-context premise. Measure this on the
[optimized runtime](../onednn/README.md) before deploying.

## Why a single table can be impossible

For signed weights `b` and `c`, every independent U8 pair has an exact
i16 partial sum iff `−128 ≤ b + c ≤ 128`. The proof accounts for later
zero-point compensation, i32 accumulation and arbitrary order after
widening. It also constructs a two-hot distinguishing input for a
violation at **any fixed** activation zero point.

* At K = 1024 in Qwen3, row 271 has **1,023** possible partners. Each
  partner is ruled out by some column in the join of 140 matrices.
* At K = 2560 in Helium, row 1278 has **2,559** incompatible partners
  across 145 matrices. One simple three-table plan moves 387 slots.
  The best plan moves 382. Its main table needs 373 moves even though
  only 372 original row pairs are unsafe there.

[Isolated.lean](../../Quantization/Pair/Isolated.lean) proves that a
permutation must pair that row with another one. The compiled checker reads
one six-byte record per candidate, including an unused self-entry, and
compares both bytes at the indicated column to the full matrix. A local
Lean module proves that these records exclude all orders of a matrix bound
to them. `leanchecker` and Nanoda independently replay the conditional
theorem. [Order.lean](../../Quantization/Pair/Order.lean) proves exactness
for each accepted repair. [ByteShift.lean](../../Quantization/Pair/ByteShift.lean)
proves the centered product identity for the unsigned route.

## Reproduce all three additional decoders

Install [the test environment](../avx2/requirements.txt) for the full runs
and [the independent checker tools](../../README.md). Use a new directory
per model. Cache files are streamed, length checked and SHA-256 checked
against [revision pins](assets.json). No remote code is imported.

```sh
python -m pip install -r examples/avx2/requirements.txt
export CACHE="$PWD/.work/avx2/cache" RUN="$PWD/.work/decoder-study"
python examples/deploy/run.py prepare qwen3 --cache "$CACHE" --output "$RUN/qwen3" --controls --auto
python examples/deploy/run.py prepare helium --cache "$CACHE" --output "$RUN/helium" --controls --auto --baseline
python examples/deploy/run.py prepare granite --cache "$CACHE" --output "$RUN/granite" --controls
```

Use `fetch` instead of `prepare` to populate a cache only, then `--offline`.
The hardware-independent outputs are `perm/model.onnx`, `recode/model.onnx`
and, if requested, `auto/model.onnx`. Granite uses the source graph directly.
`--baseline` adds the original Helium candidate. `--controls` adds diagnostic
graphs requiring the [AVX2 custom library](../avx2/kernel.cc). The raw and
sparse controls carry no layout approval. Plan for 45 GiB of disk to run
the commands sequentially, including temporary matrices. The checker loads
both joined byte arrays, so memory usage scales with the largest table.
Use this minimal command to repeat the Qwen3 obstruction independently.

```sh
python examples/deploy/check.py obstruction "$CACHE/Qwen3-0.6B-ONNX/onnx/model_int8.onnx" \
  --ort-extensions --pivot 1024 271
```

### Supported boundary

`check.py` accepts a flat graph at opset 13 or later. The supported
`MatMulInteger` sites consume a paired activation and zero point from one
`DynamicQuantizeLinear`. We require private constant signed K×N matrices,
an explicit all-zero signed scalar or per-column zero point, positive K
divisible by 4 up to 16,384 and positive N divisible by 16. The profile
rejects subgraphs, functions, sparse initializers, aliased operands and
external tensors that overlap or refer outside a simple local filename.
Runtime weights are reported as excluded unless `--require-all` is set.

The default uses ONNX's model checker. The Qwen3 export uses
`SimplifiedLayerNormalization` outside this standard schema. For this
specific ORT profile, `--ort-extensions` requires a successful ORT CPU
session load and accepts a small list of Microsoft extension names.

The guarantee applies to extracted projections under the stated pair
layout. Protobuf parsing, extraction, deterministic graph construction,
I/O, hashing, compiler passes and ISA dispatch remain trusted. An unknown
kernel may pair different lanes. Revalidate if a compiler changes the
layout, fusion, scales, or quantization scope. The checker cannot infer
which activation values a trained network reaches, or certify accuracy
from a static risk count.

### Model sources

We analyze the [Qwen3](https://huggingface.co/onnx-community/Qwen3-0.6B-ONNX/tree/79346d370dfae34801d26993fda9ae2372900fd0),
[Kyutai Helium](https://huggingface.co/onnx-community/helium-1-preview-2b-ONNX/tree/5b88bc7be2c5c27399bf340fd52a0cf9f4cb2d0e)
and [IBM Granite](https://huggingface.co/onnx-community/granite-3.0-2b-instruct/tree/866e8f6898560676ec315f05143765391c2e50b7)
community exports at these revisions. Check the respective model terms
before use. [Helium](https://huggingface.co/kyutai/helium-1-preview-2b)
by Kyutai is [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The local experiment reorders or recodes quantized tensors. This repository
contains index plans and measurements. Keep downloaded weights, edited
models and source modules containing weight values local.
