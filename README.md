# Lean Quantization

Check INT8 rounding and ONNX graph rewrites, then trace a changed code to the model’s output.

[中文说明](README.zh-CN.md) · [Per-axis QDQ guide](examples/axis/README.md) · [Interactive lab](examples/pipeline/showcase/README.md) · [Hexagon paper](https://hexagonmath.org/2612.12388v1) · [BibTeX](#citation) · [LeanFactory](https://github.com/shencebebetterme/LeanFactory)

> **Omitting the axis after a transpose changed 12 of 18 INT8 codes. Every dequantized calibration value still matched.**

Before moving ONNX quantization and dequantization (QDQ) past `Transpose`, check that each output still uses the intended channel’s scale and zero point. In this example, a second input exposes seven changed dequantized values.

## Check which channel owns a scale after Transpose

Run from the repository root with [Lean 4.35.0](lean-toolchain) and Python 3.10+. Replay runs offline with the Python standard library and needs no ONNX installation.

```sh
lake --wfail build Quantization.QAxis
python3 -S scripts/qdq_axis.py examples/axis/nchw.json

# Counterexample, expected exit 1
python3 -S scripts/qdq_axis.py examples/axis/omitted.json
```

| [Checker](scripts/qdq_axis.py) input | Changed calibration codes | Changed calibration values | Changed probe values | Exit |
| --- | ---: | ---: | ---: | --- |
| [Explicit `axis=-1`](examples/axis/nchw.json) | 0 | 0 | 0 | `0` |
| [Destination axis omitted](examples/axis/omitted.json) | 12 | 0 | 7 | `1` · `axis_mismatch` |

The transpose takes NCHW `[1,3,3,2]` to NHWC `[1,3,2,3]`. Height and channel count are both 3, so the default axis 1 selects height and still passes shape checking. **Set `axis=-1` (axis 3) on both `QuantizeLinear` and `DequantizeLinear`** in the destination graph.

Both reports show `runtime_mismatches` of 0. ONNX ReferenceEvaluator and ONNX Runtime CPU with optimizations off and on matched each graph’s own predictions. At probe index 1, the source rounds 1/8 to 0 with a step of 1/4. The wrong axis selects a step of 1/8 and preserves the input.

For an accepted rewrite, [Lean](Quantization/QAxis.lean#L194) uses [axis and parameter alignment](Quantization/QAxis.lean#L41) to prove a bijection of addresses and identical codes and values for every input on the 1/16 grid. Save and replay the passing certificate with a fresh path.

```sh
out=$(mktemp -d)
python3 -S scripts/qdq_axis.py examples/axis/nchw.json --write "$out/Axis.lean"
python3 -S scripts/qdq_axis.py examples/axis/nchw.json --verify "$out/Axis.lean"
```

This bounded L5 check covers static ranks 2–6, at most 64 elements and specified power-of-two scales. It trusts graph construction, parsing and capture. Exit `2` indicates an input error, certificate mismatch or failed kernel replay.

[Replay the refusal or capture your own graphs](examples/axis/README.md#replay-offline) · [Project proof replays](https://github.com/shencebebetterme/LeanFactory/blob/main/PROJECTS.md#lean-quantization)

## Three ways to reproduce a Qwen discrepancy

[Check a deployment](examples/deploy/README.md) · [Trace a single changed integer](examples/mlas/DIRECT.md) · [Replay the ARC evidence](examples/arc/README.md)

| What changed | What stayed fixed | Observed effect and recovery |
|---|---|---|
| [Weight conversion](examples/reciprocal/README.md) | BF16 source, scales, decoder and ORT policy | OpenVINO CPU conversion changed **102 of 357,826,560** Qwen2.5 projection bytes. 1,967 of 3,548 choices changed. A 16-byte table and the BF16 source restored the entire ONNX file. |
| [Graph optimization](examples/arc/PASSES.md) | Published Qwen2.5 INT8 file and CPU | ORT 1.24.4 full optimization changed **1,860 choices**. Disabling two passes restored all 539,068,928 final-position vocabulary scores bit for bit on this workload. |
| [Integer accumulation](examples/onednn/Qwen3.md) | Qwen3 weights, questions and scoring | Controlled oneDNN AVX2 pair saturation changed **1,607 of 3,548** choices. A checked channel order restored all final-position scores. [Explore 970 single-site interventions offline](examples/onednn/index.html). |

The three comparisons use different controls. The [ARC protocol](examples/arc/README.md) scores one answer token per question. Lean proves arithmetic and graph contracts under stated assumptions and checks decisions from recorded scores. Model execution, floating-point propagation, compiler dispatch and file I/O are measured separately. These counts describe the pinned configurations.

### Replay without downloading a model

```sh
python3 -S examples/reciprocal/check.py
lake --wfail build Quantization.Choice
lake env lean -DwarningAsError=true examples/arc/Example.lean
python3 examples/arc/prove.py examples/arc/evidence/q3.bin --split easy
```

The first command needs only the Python standard library. The last command regenerates a proof from 2,376 score pairs and checks the exported theorem with Nanoda.

### Deployment and compiler work

- [Inspect four ONNX exports](examples/deploy/README.md) and [probe an installed CPU kernel](examples/census/README.md). The checked plans cover 813 projections across Qwen2.5, Qwen3, Helium and Granite. [Removing 60 of 305 Gather sites](examples/assignment/ELISION.md) preserved all 1,248,441,856 captured scores on the three affected models.
- [Reproduce integer division and broadcast regressions](examples/divmul/README.md) in 13 tested ORT versions. A [local patch and native regression tests](examples/divmul/NATIVE.md) target ORT 1.32.0. [Follow a Qwen decoder through the KV cache](examples/qwen/README.md).
- [Whisper](examples/asr/repair/README.md) tests a two-projection correction on 160 held-out utterances. [MobileNetV2](examples/litert/imagenetv2/README.md) shows 293 changed predictions at identical 73.45% top-1 on ImageNetV2 TopImages. [Open the offline comparison](examples/litert/imagenetv2/index.html).
- Independent companion checks cover [Safetensors source bytes](https://github.com/shencebebetterme/lean-safetensors/blob/9adc444ac367dd80419fa2e6f6e7a7c6ed957d66/docs/int8.md), [StableHLO through XLA and IREE](https://github.com/shencebebetterme/lean-stablehlo/blob/db64c80055ae6ef6361fcb1b1563423958df63a0/docs/weights.md) and [Arrow rollout decisions](https://github.com/shencebebetterme/lean-apache-arrow/tree/3ca003cc149aeb91192aa7f0e026bbb938b7e6cb/examples/ort). Each project builds separately.

## Equal accuracy, different answers

**Would your model pass a release check while changing 44% of its answers?** Two CPU paths for Qwen3-0.6B both answered 918 of 2,376 ARC-Easy questions correctly. They disagreed on **1,052** questions. A check of aggregate accuracy missed 334 lost answers, 334 gains and 384 changes between errors.

## Start with the smallest rounding example

**Can a compiler replace a signed int8 dequantize–quantize pair with a single TOSA rescale?** At an exact scale ratio of 1/2 and zero offsets, the direct lowering changes **64 of 256** input codes. A corrected [TOSA graph](examples/tosa/half.mlir) restores all 256 outputs using a two-bit test on the original input. Lean proves the count and the arithmetic of the repair. The Arm reference model checks the serialized graph.

![Half-scale rounding differs at −3 and 1. The pair (1, 2) changes the winner from index 1 to index 0, then correction restores index 1.](docs/rounding-and-argmax.svg)

| Input | ONNX nearest even | TOSA single round | With correction |
|---:|---:|---:|---:|
| −3 | −2 | −1 | −2 |
| −1 | 0 | 0 | 0 |
| 0 | 0 | 0 | 0 |
| 1 | 0 | 1 | 0 |
| 2 | 1 | 1 | 1 |
| 3 | 2 | 2 | 2 |
| 5 | 2 | 3 | 2 |

**Can a different multiplier avoid the extra operations?** For 1/2, [three inputs rule out every single-round RESCALE](Quantization/Obstruction.lean), even allowing different zero points. For 3/256, [increasing the multiplier by one](docs/Fit.md) fixes the only differing input while keeping a single operation.

The two standards make different choices at a tie. The 25% figure counts distinct input codes in this example. Quantifying a model's accuracy impact requires that model's activation distribution and evaluation data.

**Can one code change a decision?** For `[1, 2]`, the [first-index ArgMax](examples/argmax/README.md) changes from 1 to 0. Lean proves that exactly **191 of 65,536 ordered pairs** change. ONNX Runtime and the Arm TOSA reference model agree with the full witness list. The corrected graph preserves every decision.

**Would an accuracy gate notice?** On [1,797 labeled handwritten digits](examples/digits/README.md), the direct graph gets 12 more right overall while changing **40** predictions. It fixes 24 errors, breaks 12 correct predictions and switches between wrong classes 4 times. The repaired graph matches ONNX on every score and prediction. [Replay the cohort proof](examples/digits/Cohort.lean) offline from the quantized scores and labels, or regenerate the model and run both graph runtimes.

[Trace a changed byte across four libraries](examples/pipeline/README.md) from a Safetensors checkpoint through an Arrow slice and a StableHLO rewrite to an integer output. This optional experiment requires the three sibling repositories. The main package builds independently.

In the [four-project experiment](examples/digits/README.md#from-checkpoint-bytes-to-a-decision), Lean recomputes **17,970 quantized scores** from 115,008 test features and 2,600 parameter bytes. It checks i32 accumulator bounds, connects every labeled row to the original dot and proves that the correction restores every score and winner. [Test row 154](examples/pipeline/Regression.lean) shows a 4 changing to 1 and back to 4.

**Could the results be attached to the wrong test rows?** Swapping predictions 69 and 275 in every output column leaves both accuracy figures and the entire 40-row difference list unchanged. The [model-to-column proof](examples/digits/README.md#matching-the-saved-columns-to-the-model) rejects the swap by checking the logical values of all Arrow buffers against the ordered model predictions.

## Try it

Install [Elan](https://github.com/leanprover/elan) and use the pinned Lean 4.35.0 toolchain. The Lean package has no external dependencies.

```sh
lake build
.lake/build/bin/qaudit
.lake/build/bin/qaudit scan 1073741824 31 0 0
.lake/build/bin/qaudit rows 1073741824 31 0 0 > /tmp/half.csv
```

Arguments are `M SHIFT INPUT_ZP OUTPUT_ZP`. Use the exact ratio of the input and output scales, `M / 2^SHIFT`. The first witness in ascending signed-byte order is `x = -127`, giving −64 versus −63. The JSON includes every differing input, corrections, RVV comparisons and the number of differences hidden by saturation.

### Use it as a compiler gate

```sh
# Ratio 1 passes
.lake/build/bin/qaudit check 1073741824 30 0 0
# Ratio 1/2 fails with status 1
.lake/build/bin/qaudit check 1073741824 31 0 0
```

| Command | Output | Exit status |
|---|---|---|
| `scan` | JSON report | 0 on a legal profile |
| `check` | Same JSON | 0 on equivalence, 1 on a value mismatch |
| `check-rvv` | JSON with signed-byte and saturation-event witnesses | 0 on equivalence, 1 on a byte or flag mismatch |
| [`probes`](examples/rvv/README.md#two-inputs-suffice-for-an-exact-right-shift) | For a scale ratio 2⁻ᵏ, k ≥ 1, return witnesses from at most two inputs | Same verdict as `check-rvv`, 2 outside this family |
| [`argmax`](examples/argmax/README.md#check-your-own-rows) | Read score rows as JSON Lines, emit winners and robustness | 0 for matching winners on this stream, 1 on any changed winner |
| `rows` | CSV with 256 signed-byte rows | 0 on a legal profile |

All commands return 2 for invalid arguments or profiles. A legal profile has a positive signed-int32 multiplier, shift in 2…62, signed-byte zero points, and every centered input in the TOSA helper's interval `[-2^(s-1), 2^(s-1))`. For shift 8 only an input zero point of zero meets the last condition.

### Use two inputs for exact right shifts

```sh
.lake/build/bin/qaudit probes 1073741824 31 127 -127
```

This profile preserves **all 256 values**. A full sweep also ends with `vxsat=1` on both paths. Start with a clear flag and run just **124**. Both outputs are −128, but only RNE saturates. The command returns 1 and reports that input. [Lean proves](Quantization/Probes.lean) that for an exact ratio `1/(2h)` with positive integer `h` only `iz+h` and `iz−3h` need consideration, ignoring inputs outside int8. This shortcut applies to direct substitution with the given parameters. Use `check-rvv` for other ratios or for the full list of differences.

### Search for a single operation

```sh
# Arguments are exact numerator, denominator, input zero point, output zero point.
.lake/build/bin/qfit ratio 3 256 0 0    # m=1610612737, shift=37
.lake/build/bin/qfit ratio 1 2 0 0      # exits 1, no solution
```

[`qfit`](docs/Fit.md) returns all matching positive multiplier intervals across legal shifts. It can also take an observed 256-value table. The criterion is signed-byte equality at the given zero points. The represented ratio may change.

### Replay a complete ONNX and TOSA measurement

After `lake build`, replay the two [recorded probes](examples/measured/) with the Python standard library. Each run covers 512 positions, including a reverse sweep. In these examples the original ONNX file is also the isolated probe.

```sh
tmp=$(mktemp -d)
python3 -S scripts/replay_measured.py examples/measured/fit.json --certificate "$tmp/Fit.lean"
python3 -S scripts/replay_measured.py examples/measured/fit.json \
  --source examples/measured/fit.onnx --probe examples/measured/fit.onnx \
  --target examples/measured/fit.tosa --require-certificate "$tmp/Fit.lean"
python3 -S scripts/replay_measured.py examples/measured/conflict.json \
  --certificate "$tmp/Conflict.lean" || test "$?" = 1
```

Exit 0 certifies a fit. [Lean](Quantization/MeasuredTrace.lean) derives the 64-bit word result at every position for ONNX ReferenceEvaluator, both ORT CPU optimization modes and the TOSA reference model. Exit 1 reports a conflict or a concrete runtime discrepancy. Here the conflict rows −15 → −2 and 5 → 0 exclude every legal single RESCALE at the recorded zero points.

Exit 2 covers malformed records, replay failures and certificate mismatches. The verifier compares regenerated bytes, including the capture's SHA-256, and runs only locally generated Lean. Even an added newline invalidates a stored certificate. Optional artifact arguments check their digests. This [L5 evidence](docs/Measured.md#offline-certificates) covers complete measurements up to 2,048 positions and rank 32. It relies on extraction, hashing and truthful runtime capture. It gives no guarantee about other devices or graph fusions.

### From a graph to machine instructions

- **[Check a real ONNX model](docs/ONNX.md).** Extract direct opset 23 DQ→Q edges with exact binary32 intermediates and scalar or last-axis scales. Emit per-channel Lean proofs and replay them locally. In the six-channel example the direct lowering changes 171 of 1,536 values.
- **[Fit an observed runtime table](docs/Measured.md).** For a scalar edge outside the exact fragment, compare all 256 inputs across three ONNX executions. With float32 scales 0.1 and 16 the measured output at 80 is 0 while exact-ratio arithmetic gives 1. Lean checks a single RESCALE against the literal table. Runtime disagreement blocks the fit.
- **[Emit a corrected TOSA graph](examples/tosa/README.md).** The converter selects a direct rescale where safe. With `--fit` it can also retune individual channels. Otherwise it emits a nine-operation integer graph with a per-channel input mask, a validated FlatBuffer, MLIR, and a [Lean proof for the arithmetic](examples/tosa/Half.lean).
- **[Try the RVV probe](examples/rvv/README.md).** Run `.lake/build/bin/qaudit check-rvv 1073741824 38 -1 127`. Every output byte agrees, yet this command returns 1. Only RNU sets the sticky saturation flag at input 127. Two QEMU policies cover 41,472 signed results and 162 sticky flags across three vector lengths. A negative control exposes a masked-write error that a default run can miss.

## What the proofs buy

For an input `x`, input offset `iz`, output offset `oz`, multiplier `m` and shift `s`, write

```text
n = (x - iz) * m
d = 2^s
q = floor(n / d)
r = n - q*d
```

The signed int8 outputs differ **if and only if** all three conditions hold.

1. `2*r = d` (a tie).
2. `q` is even (the lower integer wins under nearest even).
3. `-128 ≤ q + oz < 127` (clipping preserves the difference).

In that case TOSA returns exactly one more. [The general theorem](Quantization/Rounding.lean) works for arbitrary positive denominators, signed inputs, zero points and clipping intervals. [The half-scale corollary](Quantization/Half.lean) yields `x mod 4 = 1` with both offsets zero. **Every** signed-byte input zero point still produces 64 mismatches when the output zero point is zero.

The low `s+1` bits of a 64-bit product suffice to spot the exceptional tie. On a wide signed lane, using a 64-bit unsigned mask,

```text
rounded = (n + (1 << (s - 1))) >> s
tie     = (n & ((1 << (s + 1)) - 1)) == (1 << (s - 1))
output  = clamp(rounded - int(tie) + oz, -128, 127)
```

Apply the adjustment **before clipping**. With `x=1, iz=0, oz=127` and ratio 1/2 the correct result is 127. Subtracting one after clipping yields 126.

| Lean result | Engineering use |
|---|---|
| [`Params.onnx_of_ratio`, `quantize_dequantize`](Quantization/Rescale.lean) | Change scale representation exactly and cancel matching DQ/Q operations |
| [`wordScale32_exact`, `result_bounds`](Quantization/Tosa.lean) | Justify the fixed-width signed multiply, bias and arithmetic shift, and bound the rounded result |
| [`evenTie_mask`, `roundoff_eq`](Quantization/Rvv.lean) | Derive the mask and relate RVV guard, sticky and retained bits to RNU and RNE |
| [`Params.repaired_eq`, `Params.rvv_rne`, `Params.rvv_rnu`](Quantization/Rescale.lean) | Restore the ONNX result or choose the RVV mode for the intended semantics |
| [`Params.accept_iff`, `Params.first_witness`, `Params.map_eq_iff`, `channels_safe`](Quantization/Audit.lean) | Decide equality on the full byte domain, produce counterexamples, or use a proven smaller input set and a shared channel mapping |
| [`RvvPipeline.policy_safe_iff`, `ma_witness`](Quantization/MaskPolicy.lean) | Prove the mask policy needed when an unmasked instruction consumes the result of a masked correction |
| [`ArgMax.changes_iff`, `ArgMax.robust_iff`, `ArgMax.repair_preserves`](Quantization/ArgMax.lean) | Decide whether a one-unit discrepancy can change an integer ArgMax and prove the repair preserves its winner |
| [`ArgMax.audit_spec`, `ArgMax.robust_same`](Quantization/Decisions.lean) | Relate the compiled linear scan to the first-index specification and interpret its robustness flag |
| [`Fit.solve_iff`, `Fit.candidate_none_iff`](Quantization/Fit.lean) | Find every feasible positive multiplier and shift, or prove that no such pair works |
| [`Measured.solution_of_table`, `Measured.conflict_sound`](Quantization/Measured.lean) | Replay a concrete byte table or rule out a single RESCALE from a small set of conflicting rows |
| [`MaskPlan.detects_tie`, `MaskPlan.lower_eq`](Quantization/MaskPlan.lean) | Use at most nine input bits to repair a TOSA graph without exposing the 64-bit product |
| [`RvvPipeline.lane_eq`, `repair_preserves_flag`, `accept_iff`](Quantization/RvvPipeline.lean) | Check staged narrowing, sticky saturation and replacement on any finite active input list |

## Check the evidence

```sh
./scripts/check.sh
python3 scripts/replay.py
```

The shell script builds with warnings treated as failures, checks regression examples and audits imported project declarations for axioms outside `propext`, `Classical.choice` and `Quot.sound`. Python 3.10+ independently compares the executable with `Fraction` and signed shift arithmetic for 66 profiles × 256 inputs, including both zero-point extremes and the maximum shift. Tests exercise the compiled program. The theorems cover definitions and proof terms, including the actual `Params.accept` gate. The separate replay script checks the public theorem roots and dependencies with Nanoda, an independent proof checker.

The [optional backend suite](docs/ONNX.md#run-three-independent-implementations) builds 13 ONNX graphs and the corresponding direct and repaired TOSA graphs. ONNX ReferenceEvaluator, ONNX Runtime CPU with optimizations on and off, and Arm’s TOSA reference model agreed with their respective Lean outputs across 5,376 signed inputs. There were 572 cross-standard differences in these deliberately selected cases. The repaired TOSA FlatBuffers removed all 572 in the reference model.

## Standards and scope

- [ONNX QuantizeLinear-23](https://onnx.ai/onnx/operators/onnx__QuantizeLinear.html#quantizelinear-23) rounds the quotient before adding the output zero point. [DequantizeLinear-23](https://onnx.ai/onnx/operators/onnx__DequantizeLinear.html#dequantizelinear-23) supplies the centered input and input scale. The source model assumes exact intermediate arithmetic. Floating-point approximation, subnormal handling and NaNs are outside the proofs.
- [TOSA 1.0.2 §§2.13.2 and 4.5.5](https://www.mlplatform.org/tosa/tosa_spec_1_0_2.html) specify RESCALE and its helpers. The target is signed int8→int8 with `scale32=true` and `SINGLE_ROUND`. We interpret the signed input extension in §2.13.2 as reading the tensor element `in_value`. The displayed pseudocode uses `value` before assignment in that branch. DOUBLE_ROUND, INEXACT_ROUND and other dtype combinations are outside this gate.
- [RISC-V V 1.0 §30.1.3.8, table 5](https://docs.riscv.org/reference/isa/v20260120/unpriv/v-st-ext.html) defines the rounding increments. The proofs compare signed active-lane values after the effective shift has been selected. Graph parsing, shape validation, compiler code generation and execution hardware are independent trust boundaries.

## Citation

Ce Shen. [Optimal Repairs for Saturating Byte Dot Products with lean-quantization and lean-quant-audit](https://hexagonmath.org/2612.12388v1). Hexagon, 2026.

[PDF](https://hexagonmath.org/pdf/2612.12388v1) · [Download BibTeX](https://hexagonmath.org/api/bibtex/2612.12388v1)

```bibtex
@misc{hexagon:2612.12388v1,
  title={{Optimal Repairs for Saturating Byte Dot Products
          with lean-quantization and lean-quant-audit}},
  author={{Ce Shen}},
  key={hexagon:2612.12388v1},
  howpublished={Hexagon preprint hexagon:2612.12388v1},
  year={2026},
  note={Contributor credit: Ce Shen. Text origin: Primarily AI-generated.
        All parts of this contribution have been checked and understood by a human.
        Declared AI tools: OpenAI generative AI tool (AI)},
  url={https://hexagonmath.org/2612.12388v1}
}
```
