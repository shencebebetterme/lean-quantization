# Recover every Qwen2.5 answer with two disabled ORT passes

[中文](PASSES.zh-CN.md) · [Evidence](evidence/passes-1.24.4/policies.json) · [Lean witness](Policy.lean) · [Protocol](README.md)

Run the same 512,096,557-byte Qwen2.5-0.5B-Instruct INT8 file on the same
AMD EPYC 9654 CPU. Change only the ORT 1.24.4 graph optimization policy.
Correct answers move from **1,200 to 1,196 out of 3,548**. But **1,860**
decisions change. 550 are lost, 546 gained, and 764 move between wrong options.

The following policy reproduced the unoptimized outputs byte for byte
at every final vocabulary position while retaining 166 of 168 fused
quantized projections. The evidence covers this exact binary, CPU,
export and workload. Test new deployments separately.

```python
import onnxruntime as ort

options = ort.SessionOptions()
options.intra_op_num_threads = 4
options.inter_op_num_threads = 1
options.add_session_config_entry("session.intra_op.allow_spinning", "0")
options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
decoder = ort.InferenceSession(
    "model_int8.onnx", options, providers=["CPUExecutionProvider"],
    disabled_optimizers={"DivMulFusion", "MatMulScaleFusion"},
)
```

## What is minimal?

Hold all other settings at ENABLE_ALL. Toggle `DivMulFusion` (D),
`MatMulScaleFusion` (S) and `SimplifiedLayerNormFusion` (N). Count a change
in any of the 3,548 × 151,936 binary32 final logits as a mismatch.
Each prompt starts with an empty KV cache. Decisions use the earliest
maximum over only eligible answer tokens, following the
[forced-letter protocol](README.md).

| Disabled | Different logit words | Choices changed | Correct | Lost | Gained | Wrong → wrong |
|---|---:|---:|---:|---:|---:|---:|
| none | 539,068,888 | 1,860 | 1,196 | 550 | 546 | 764 |
| N | 538,844,120 | 1,746 | 1,168 | 520 | 488 | 738 |
| S | 539,068,864 | 1,628 | 1,238 | 458 | 496 | 674 |
| D | 538,255,023 | 1,725 | 1,182 | 513 | 495 | 717 |
| N + S | 535,670,803 | 1,161 | 1,171 | 350 | 321 | 490 |
| N + D | 538,255,023 | 1,725 | 1,182 | 513 | 495 | 717 |
| **S + D** | **0** | **0** | **1,200** | **0** | **0** | **0** |
| N + S + D | 0 | 0 | 1,200 | 0 | 0 | 0 |

The minimum concerns this three-pass family. It does not exclude other
ways to recover outputs. Maximizing accuracy would answer a different
question. S alone scored higher while changing 1,628 decisions.

We inspected the actual serialized graphs. The 49 original Div numerators
are all scalar float32 ones over square roots. Neither of the
[integer and rank counterexamples](../divmul/) applies. The default plan
has 48 SimplifiedLayerNormalization and 24 FusedMatMul nodes. Disabling D
also stops those 48 normalization fusions. The S+D plan has 2,598 nodes
versus 3,267 in the unoptimized model, with 48 DynamicQuantizeMatMul and
118 MatMulIntegerToFloat nodes. [The comparison](policy_graph.py) checks
the activation source, weight, scale, zero point and channel order at
all 168 projections. This isolates a configuration effect. The data do
not identify a single floating-point instruction responsible for every change.

## Replay without weights

```sh
python3 -S examples/arc/policy.py
lake --wfail build Quantization.Choice
lake env lean -DwarningAsError=true examples/arc/Policy.lean
python3 examples/arc/prove.py examples/arc/evidence/passes-1.24.4/stock-on.bin
```

Six distinct pairs of score streams cover all eight policies and the
controls. Each 44-byte record carries the answer count minus one, gold,
left/right indices and two padded rows of five raw scores. In this
comparison the common field names `recode/raw` mean baseline/test.
[policy.py](policy.py) checks score and selection bytes, run settings,
transition totals and the exact literals in [Policy.lean](Policy.lean).
[Proof records](evidence/passes-1.24.4/proofs.json) document full runs of
the kernel, leanchecker and Nanoda, with an exported-statement check.

Two diagnostic questions were selected after examining the full results.
Both have answer key A. The baseline chooses A on Challenge 616
(`TIMSS_2003_4_pg82`) and B on Easy 2301 (`Mercury_7176103`).
Every failing policy chooses C and A respectively. The two policies
that preserve the entire vocabulary keep A and B. Either way the score
on these two questions is one out of two. `robust` proves this pattern
for arbitrary independent perturbations of **±1/4** to every candidate
score. `minimum` proves the unique smallest disabling choice on the pair.

## Repeat the experiment

Use the [ARC environment and model preparation](README.md#run-the-models).
`--input` is a new local capture directory for the first command and
the same directory for the second. Allow about 25 GB for the nine
stock runs. Add `--limit 10` to both for a small trial, and omit
`--expect-two` for exploratory use on another machine.

```sh
python examples/arc/passes.py capture --cache "$CACHE" --input "$RUN/stock"
python examples/arc/passes.py check --cache "$CACHE" --input "$RUN/stock" \
  --output "$RUN/checked" --expect-two
for f in "$RUN"/checked/*.bin; do
  python examples/arc/prove.py "$f"
done
```

For all 16 runs, add `--controls --qwen "$QWEN" --deploy "$MODELS"`
to capture and `--controls` to check. The two-pass policy also reproduced
the full baseline on the reordered and mixed signed/unsigned models.
Disabling the broader Level1 rule group together with N and S matched
on all three layouts. Only the three individual passes enter the minimum.

[passes.py](passes.py) rechecks tokenization, the model and compiled graph
digests, Parquet metadata, every selected score against the full vocabulary
with Lean, and all 539,068,928 output words for each execution. Large
models and full vocabulary captures stay local. The compact archive
contains all answer scores, with digests and counts for the full outputs.
Lean proves decisions and perturbations given those scores. Establishing
the provenance of full outputs requires repeating the measurement.

ARC-derived records and literals use the [same attribution and
CC BY-SA terms](README.md#run-the-models) as the primary experiment.
