# One untouched sentence changes class

[中文说明](BATCH.zh-CN.md) · [Batch logits](evidence/context/logits.csv) · [First quantizer differences](evidence/context/capture.json) · [Pair logits](evidence/pair/logits.csv) · [Integer witnesses](evidence/pair/capture.json)

**ID 527 changes from negative to positive when two other inputs trade
places.** Start with the [standard U8 export](README.md), the 872 SST-2
validation IDs in order and eight sentences per inference. Swap IDs 0 and
520 and change nothing else. The target stays in slot 7. Its token IDs
and attention mask are identical. Both evaluations use the same unmodified
ORT 1.24.4 CPU session settings, with graph optimization off.

| Run | Score for negative | Score for positive | Winner for 527 |
|---|---:|---:|---|
| Ordered | 0.10394036 | −0.03042774 | Negative, correct |
| Swap 0 and 520 | −0.38753647 | 0.44782606 | Positive |
| Original batch with one diagnostic defect in ID 522 | −0.42716697 | 0.47405273 | Positive |

Only 527 changes class in each intervention. The swap changes both logit
words for every row of the two touched batches and no others. FP32 gives
identical words on all 872 rows before and after the swap.

## Where the batch matters

[DynamicQuantizeLinear](https://onnx.ai/onnx/operators/onnx__DynamicQuantizeLinear.html)
uses one scale and zero point for the entire input. [context.py](context.py)
exposes all 26 boundaries and checks that the extra outputs preserve the
observed logits. The first changed parameters in graph order are as follows.

| Intervention | Quantizer input | Original scale | New scale | Zero point | Changed codes in 527 |
|---|---|---:|---:|---|---:|
| Swap | Embedding LayerNorm | 0.044524003 | 0.044166479 | 191 → 190 | 48,035 / 49,152 |
| Isolated defect in 522 | Block 1 attention reshape | 0.025934283 | 0.025934329 | 126 → 126 | 0 / 49,152 |

In both cases the target's floating input at that boundary is unchanged.
In the second case even its U8 codes agree. The scale is also used to
rescale the integer matrix product. A comparison of codes alone can miss
a difference.

A diagnostic graph replaces each dynamic quantizer with `QuantizeLinear`
using the original eight sentences' 26 recorded scale and zero-point
pairs. The graph reproduces the original batch exactly. In each trial,
all seven untouched rows then retain every logit bit. This control
isolates the shared parameters for these trials. Those constants are
specific to this batch and are unsuitable for a production export.

## How one pair can affect a different sentence

[pair.py](pair.py) starts from the widened U8 graph. At node 236, block
0's first feed-forward projection, it adds a selected signed pair's
saturation error to **one integer cell** before the original float cast.
K indices are 702 and 703. The output column is 3,050. Both observed
activation zero points are 240. All indices start at zero.

| Source, token | Uncentered pair | Saturated | Exact dot | One pair saturated | All pairs use direct AVX2 | Changed winner |
|---|---:|---:|---:|---:|---:|---|
| 249, 4 | 60,143 | 32,767 | 2,603 | −24,773 | −29,776 | 249, positive → negative |
| 522, 3 | 59,768 | 32,767 | −4,092 | −31,093 | −36,056 | 527, negative → positive |

The controlled graph uses the same pair formula as a direct AVX2 dot,
`clip_i16(x*b + y*c) − (x*b + y*c)`, with uncentered activation bytes
and original signed weights. Each original column would saturate twice
on the captured row. This experiment deliberately isolates one occurrence.
Stock signed kernels can saturate many pairs in many projections.

These are selected examples. ID 249 had the smallest clean logit gap
among the 451 changed winners in the main experiment. We selected the
largest absolute defect among its 231,611 non-padding saturation events
in this projection, with ties in token, K and column order. To test
neighbors we held that weight pair fixed and applied it to all 64 token
positions of one sentence per batch, trying every source sentence.
There were 16 changes in 872 source decisions and **67 in 6,104 peer
decisions**, spread over 29 distinct peers. ID 527 was a low-margin peer.
For source 522 the first non-padding token that alone changed 527 was
token 3. The controlled swap uses the first validation example.

For `offset-d` in the batch CSV, the source slot for a target in slot j
is `(j+d) % 8`. Each column combines observations from eight source
choices per batch. Results are restored to validation ID order. Applying
the same pair to all 55,808 positions in the pair CSV changes 13 winners
with 3 losses and 10 gains. Applying it only to the 21,943 non-padding
positions gives identical scores. Padding alone preserves all baseline
scores in this experiment.

## Replay and boundary

Use the [main setup](README.md#reproduce-from-the-repository-root).
The first two commands need only the pinned Parquet table and Lean.
For fresh measurement prepare the models once with `run.py prepare` or
`run.py all`. All four commands support `--cache DIR --offline --out DIR`
and optional `--nanoda`. Use the recorded host profile to reproduce the
specific low-margin selections. The checks reject different selections.

```sh
python examples/distilbert/pair.py replay
python examples/distilbert/context.py replay
python examples/distilbert/pair.py measure
python examples/distilbert/context.py measure
```

- [Logits.lean](Logits.lean) checks both complete score tables, first-index
  winners, confusion matrices, paired changes, losses and gains. Replay
  also checks row identities and consistency of the scalar records in Python.
- [Single.lean](Single.lean) proves the algebraic replacement of a single
  pair and signed 32-bit safety for every 768-byte activation row and
  signed column with a U8 activation zero point. `pair.py measure` embeds
  each actual row and column in a local Lean certificate. The kernel
  recomputes both full dots, the selected pair, its adjustment, the two
  saturation counts and the target's two observed winners. Keep the
  generated proofs local because they contain weights.
- Inference, capture provenance, intervention wiring, the DQL trace and
  frozen-parameter controls are empirical. The integer and logit checks
  do not prove a floating-point network evaluation. In deployment tests,
  record batch membership along with graph, backend and tokenization.
