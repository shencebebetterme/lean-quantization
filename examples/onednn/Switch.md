# Which individual integers can change an ARC answer?

[中文](Switch.zh-CN.md) · [Open the offline experiment](index.html) · [Qwen3 deployment](Qwen3.md) · [Two-question Lean example](../arc/Example.lean) · [Results](evidence/q3switch.json)

The two [Qwen3-0.6B INT8](Qwen3.md) runs both get one of two ARC-Easy questions right. They also predict the same number of As and Bs. **Both answers change.** The two items are Mercury_400752 and Mercury_7233345, test rows 1930 and 1931 in source order. Both gold labels are B. They were chosen to illustrate a trade, so counts below describe these trajectories only.

Open the downloaded [index.html](index.html) in a browser. Each square is one recorded experiment. Pick a square to see the changed integer, four logits, predicted answer and unrestricted next token. The **Checked example** button selects the first answer-changing trial with a single clipped pair. The file includes its own data, works offline and supports English and Chinese.

## One change, two directions

On Mercury_400752, layer 0's query projection sees activation bytes `175, 255` and signed weights `39, 112` at input channels 6 and 7. Their product sum 35,385 clips to 32,767. With the remaining 1,022 channels and zero point 138 included, that changes row 7, column 856 from 33,277 to 30,659. **Using the clipped result at just this position changes B to A.** On the other question the same two weights meet `173, 236` in row 58. The sum 33,179 clips to 32,767. One change from 32,844 to 32,432 takes A to D. On the all-direct trajectory, correcting that same position instead takes B to A.

The [instrumented graph](switch_sweep.py) evaluates two CPU branches on the same activation at each of 196 integer projections. The exact branch shifts each signed weight and its zero point by 128 and runs unsigned ONNX MatMulInteger. The direct branch routes the original signed operands through an actual oneDNN 3.15 primitive capped at AVX2. This is a controlled custom-operator experiment. It does not establish a defect in the default ONNX Runtime dispatch.

An ONNX Where mask chooses one branch at each output position. Start with one branch everywhere. Flip one mask bit, run the whole question, reset it and repeat. At that site each trial checks that the activation, zero point and both candidate tensors are unchanged, while the selected int32 tensor differs at exactly one coordinate. Later activations and quantization parameters can change freely. The two starting trajectories may have different sets of candidates.

| ARC-Easy row | One switch | Differing cells | Answer changed | Of those, one clipped pair | Answers A / B / C / D |
|---|---|---:|---:|---:|---|
| 1930 | Exact → direct | 331 | 249 | 211 | 249 / 82 / 0 / 0 |
| 1930 | Direct → exact | 226 | 105 | 91 | 121 / 103 / 1 / 1 |
| 1931 | Exact → direct | 222 | 32 | 32 | 190 / 13 / 2 / 17 |
| 1931 | Direct → exact | 191 | 76 | 68 | 38 / 115 / 11 / 27 |

Among 970 trials, 372 changed both the forced answer and the unrestricted next token, 90 only the answer, 170 only the token and 338 neither. The [Lean argument](ChoiceScope.lean) proves that skipping equal candidates preserves the complete ordered list of changes for any deterministic continuation. It also proves that changing a decision requires an actual overflow in the adjacent-pair model. Multiple overflows can cancel in one dot.

## Checks and limits

* [Projection replay](q3dots.py) checks 47,136,768 int32 outputs **per path** across the two prompts. The original signed path has 247 and 245 clipped word sums, producing 226 and 191 changed outputs. Both [reordered paths](Qwen3.md) have zero. The replay compares every output to an independent centered dot plus the sum of individual clipping errors. It also aligns the intermediate channels of the two reordered graphs and compares their activations, zero points and outputs.
* The four baseline rows match the standalone graphs across all 151,936 final logits. [Removing intermediate outputs](switch_repeat.py) and rerunning every trial in reverse order reproduces every final binary32 word. Each repeat also switches an equal cell and checks the unchanged baseline before and after.
* [Lean](../mlas/Choices.lean) checks the answer selection from each complete final row, and [qgreedy](../../Quantization/Greedy.lean) checks its unrestricted winner. For the four highlighted trials, [the proof generator](q3switch.py) reconstructs the entire dot, counts one clipped pair, checks the before and after decisions and proves their exact joint tie-aware radius in units of 2⁻¹⁴⁹. Nanoda rechecks the exported proof terms. The CPU execution, graph capture and link from these operands to the measured logits remain empirical.
* [q3switch.bin](evidence/q3switch.bin) contains 970 little-endian 36-byte records in table order. Each holds four uint16 fields for site, row, column and clipped-pair count, two int32 results, four binary32 answer logits and one int32 vocabulary winner. Sites follow the model order Q, K, V, O, gate, up, down in each layer. The [standard-library replay](switch_records.py) recomputes all four-way decisions and the highlighted arithmetic and margins. It reads the baseline logits from [the original ARC records](../arc/evidence/q3.bin). Regenerating the complete vocabulary checks requires the local full outputs.

## Reproduce

Run the compact replay from the repository root using only Python’s standard library.

```sh
python3 -S examples/onednn/switch_records.py
python3 -S examples/onednn/switch_site.py
```

With the pinned versions of Lean, leanexport and Nanoda, run `python3 -S examples/onednn/paired_proof.py switch --lean`. This requires neither a model nor an inference runtime. The [paired proof](evidence/switch-proof.json) covers all 970 comparisons and rechecks the 42,680 input bytes and 462 changed positions in the export. Among these changes 325 lost a correct answer, 116 gained one and 21 switched to another wrong answer. The proof format labels the baseline and the intervention `recode` and `raw`, respectively.

For the real model, first build the graphs and the plugin as in [Qwen3](Qwen3.md#reproduce-inference-and-timing) and cache the [ARC inputs](../arc/README.md). Use fresh output directories. The second command writes about 3 GiB plus verbose logs. Each worker loads the complete hybrid graph. Use one worker on memory-limited hosts.

```sh
python examples/onednn/q3dots.py --cache .work/qwen-cache --graphs .work/q3-fold \
  --output .work/q3-dots
python examples/onednn/q3switch.py --cache .work/qwen-cache --graphs .work/q3-fold \
  --output .work/q3-switch --dots .work/q3-dots/q3dots.json --jobs 2 --repeat
python3 -S examples/onednn/switch_records.py --directory .work/q3-switch
```

With a complete [seven-session replay](Qwen3.md#arc-test-with-seven-independent-sessions), add `--captures .work/q3-arc` to the first command to compare tapped and untapped logits directly. Add `--verify-only` to the second to recheck the saved sweep and execute just the highlighted transitions. The [ARC attribution and license](../arc/README.md#attribution-and-scope) apply to these derived results.
