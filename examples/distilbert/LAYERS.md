# Which projections change the sentiment decision?

[中文说明](LAYERS.zh-CN.md) · [Scores](evidence/layers/logits.csv) · [Comparisons](evidence/layers/decisions.json) · [Projection names and hashes](evidence/layers/capture.json)

**A single projection can collapse this classifier to one class.** With
direct saturating AVX2 only at the first feed-forward projection of block
2, all 872 predictions are negative. Choosing that projection in block 3
instead gives 872 positives. Every other projection uses the same widened
AVX2 implementation.

[localize.py](localize.py) changes only the custom operator type at selected
nodes. All 52 graphs use the same signed weights, four threads, fixed
ordered eights and identical tokenized inputs as the [main case](README.md).
The baseline `split` has 787 correct answers. The `raw` endpoint uses the
direct pair instruction everywhere and gets 428 right.

## Decision changes relative to the widened baseline

The six projection columns each show a separate intervention in that
zero-based block. Q, K, V and O are attention projections. FF1 expands
768 features to 3,072 and FF2 projects back to 768. The last two columns
show the effect of switching all six projections of a block together.

| Block | Q | K | V | O | FF1 | FF2 | Direct only in this block | Widen only this block |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 15 | 18 | 24 | 2 | 394 | 0 | 382 | 457 |
| 1 | 20 | 15 | 21 | 10 | 414 | 0 | 415 | 457 |
| 2 | 23 | 10 | 25 | 0 | 457 | 0 | 457 | 415 |
| 3 | 8 | 4 | 18 | 2 | 415 | 0 | 415 | 455 |
| 4 | 23 | 5 | 24 | 0 | 41 | 0 | 78 | 458 |
| 5 | 5 | 1 | 7 | 0 | 0 | 0 | 7 | 457 |

The two remaining sites are in the trained head. Direct pre-classification
alone changes 1,742 of 1,744 score words and zero winners. Direct final
classification alone preserves all words. Combined effects can be
larger than any individual effect. Repairing only block 4 leaves 458 changed
decisions, compared with 451 for the fully direct model.

A static overflow guard answers a different question. Block 5 FF1 has
21,563 potentially unsafe weight pairs and no observed decision changes
when switched alone. Block 2 FF1 has 17,876 such pairs and changes 457
decisions. A zero count on this validation set cannot certify safe kernels.

## Reproduce

Use the [main setup](README.md#reproduce-from-the-repository-root).
Replay checks the recorded 52 score tables and 101 paired comparisons
with the Lean kernel. For fresh execution, first run `run.py prepare`
or `run.py all` and allow time for 5,668 batches. Both commands accept
`--cache DIR --offline --out DIR --nanoda`.

```sh
python examples/distilbert/localize.py replay
python examples/distilbert/localize.py measure
```

Each `site-N` uses graph node index N. `only-I` uses direct AVX2 only in
block I. `fix-I` uses it everywhere except block I, including the head.
The graph and plugin hashes identify the measured implementation. The
proof starts at the captured score bits and validation labels.
