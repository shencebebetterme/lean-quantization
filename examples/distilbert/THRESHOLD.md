# One binary32 step in ID 255 changes the prediction for ID 249

[中文说明](THRESHOLD.zh-CN.md) · [Trace and all four score batches](evidence/deploy/threshold.json) · [Threshold proof](Threshold.lean) · [Measurement](threshold.py)

The [optimized U8 export](DEPLOY.md) gives different winners on the
native EPYC 9654 and the Haswell-v2 guest for just one of 872 inputs.
The two ORT processes serialized **byte-identical optimized graphs**.
We repeated the batch of IDs 248–255 and exchanged one scalar before
the first attention output projection. Row 249 itself was untouched.

| CPU and input to projection | Negative score for 249 | Positive score for 249 | Prediction |
|---|---:|---:|---|
| Native | −0.135320 | 0.249373 | Positive |
| Native, one word from guest | 0.344529 | −0.266597 | Negative |
| Guest | 0.344529 | −0.266597 | Negative |
| Guest, one word from native | −0.160088 | 0.280379 | Positive |

The native intervention recovered **all 16 guest score words**. The
reverse intervention recovered the native class for ID 249 with different
logits. Both experiments changed that single decision. The other seven
decisions, including ID 255's, remained unchanged.

## Where the step lands

Numbers below are zero-based in the recorded optimized graph. All 30
exposed outputs before the first Softmax agree bit for bit. At node 28
the same input gives 16,992 different values among 393,216, with maximum
absolute difference 2⁻²². At the input of node 36, dynamic quantization
leaves just **one** different code among 393,216. It belongs to ID 255,
non-padding position 23, channel 138.

| Source | Activation word | Exact activation / scale | Nearest binary32 | U8 with zero point 96 |
|---|---|---|---|---:|
| Native | `0x3f4cd8a4` | 214796864 / 9990553 | `0x41abffff` | 117 |
| Guest | `0x3f4cd8a5` | 214796880 / 9990553 | `0x41ac0000` | 118 |

The scale is `0x3d187199`. Both exact ratios are below 21.5 and both
would round directly to 21. Rounding the guest ratio to binary32 lands
exactly on 21.5. Round-to-nearest-even then chooses 22.

At node 36 only ID 255's projection changes. At node 72, just before
the second block's feed-forward output projection, the other seven rows
still agree. ID 255 supplies the maximum for dynamic quantization on
both CPUs. The scale changes from 0.14348808 to 0.14281851. Although ID
249 has identical float inputs here, 360 of its codes change and the
projection at node 73 differs for **every** row.

## Check the evidence

Follow [the main setup](README.md#reproduce-from-the-repository-root).
Replay needs no weights. Fresh measurement requires a native VNNI host,
the [tested QEMU build](DEPLOY.md) and a prepared export.

```sh
python examples/distilbert/threshold.py replay
python examples/distilbert/run.py prepare
python examples/distilbert/threshold.py measure --qemu qemu-x86_64
```

The probe reloads ORT's private optimized snapshot with further optimization
disabled. It exposes outputs and checks the original logits are unchanged.
Alongside each fused projection at 36 and 73, a separate DynamicQuantizeLinear
and MatMulIntegerToFloat pair matches every projection word. Feeding
back the unmodified activation at 36 must preserve every observed output
of the control graph. Exchanging one scalar must reproduce the other CPU's
projection at 36 in both directions. The snapshots use ORT-specific operator
schemas and live only in the temporary directory.

Lean checks both nearest binary32 values against **all** finite candidates
using exact integers. It also checks the rounded-reciprocal multiplication
alternative, direct rational rounding, the two codes, first-index ArgMax,
both sets of changed IDs and equality of the native intervention with
the guest batch. Add `--nanoda` for independent checking. The graph
execution, instrumentation and attribution to specific tensors are
measurements. Neither rounding model identifies the instructions inside
a fused operator. This case uses U8×U8 throughout the learned projections.
