# One changed value, two reads, a different word decision

[中文](CELL.zh-CN.md) · [Experiment](README.md) · [Lean](Cell.lean) · [Evidence](cell-evidence/result.json)

LibriSpeech utterance `5639-40744-0032` has 56 normalized reference words. The
full oneDNN AVX2 run and the full unsigned recode give the same token sequence
and six word errors. A controlled change inside the decoder produces seven.
This is an exploratory intervention on the recoded model. It shows how an
end-to-end comparison alone can miss a sensitivity in the cache.

## Reproduce the certificate without a model

From the repository root, use the pinned Lean toolchain and Python 3.13.

```sh
lake --wfail build Quantization.Pair.Scalar Quantization.Pair.Head
python3 examples/asr/proof.py --evidence examples/asr/cell-evidence
```

Add `--nanoda` if `leanexport` and `nanoda_bin` are on the Lake path. The
[recorded check](cell-evidence/verified.json) covered 2,246 declarations.
For live replay after the [model conversion](README.md#reproduce), run

```sh
python examples/asr/run.py cell --locate 5639-40744-0032
python examples/asr/run.py cell
```

## How a dot product changed

After a common prefill, Whisper retains four encoder-attention K/V pairs. The
probe projects **the very same recoded encoder state** using both the recoded
and the saturating kernels. Trace the value tensor at layer 1, head 5, frame
147, lane 23 (zero based). Its weight column is 343. [The probe](probe.py)
exposes the U8 activation, zero point and i32 output in the ONNX graph,
then reconstructs the projection including the bias and verifies the full
observed tensor against the uninstrumented run.

| Stage | Recode | Direct AVX2 and oneDNN AVX2 |
|---|---:|---:|
| Adjacent pair 190, channels 380 and 381 | 33,487 | 32,767 |
| Sum of all 192 pairs | 12,000 | 11,280 |
| Subtract activation zero point × column sum | −(129 × −86) | −(129 × −86) |
| Integer result | 23,094 | 22,374 |
| Stored binary32 value | 1.363739729 | 1.319602132 |

Only one pair clips. [Lean](Cell.lean) checks the 192 captured pre-saturation
sums, compensation and exact 720-count difference. The operand extraction,
cache addressing, scaling and bias operations are checked experimentally.

## How the change propagated

Step 0 chooses the first token from the two-token prompt. Steps 1–64 run the
cached decoder, ending with EOS. Each scheduled call reads the alternate V
cell for that call only. Every other cache input follows normal greedy
decoding, including the evolving self-attention history.

| What the decoder reads | First changed step | Minimum word edits |
|---|---:|---:|
| Recode throughout | — | 6 |
| The alternate cell on any one of 64 calls, tested separately | — | 6 |
| The alternate cell on calls 12 and 13 only | 15 | 7 |
| The same two calls, then restore self K/V after call 13 | — | 6 |
| The alternate cell on all cached calls | 15 | 7 |
| All 1,915 changed V cells | 15 | 7 |
| All those cells except this one | 15 | 7 |

The final row matters. Changing this cell suffices to increase the cost in
the recoded context. Other perturbations can do so without it.

At step 15 both paths still have the same input tokens. The original winner
beats its rival **15.529245 to 15.493003**. After the two perturbed reads the
rival wins **15.598236 to 15.549459**. Resetting the self cache at step 13
preserves all logits through that step. It replaces 3,072 changed words in
layers 2 and 3. All subsequent logits match the recoded baseline byte for byte.

[Cell.MinimumTwo](Cell.lean) quantifies over every response function matching
the observed costs for the empty schedule, all singleton schedules and that
pair. It proves the minimum number of reads needed to increase the word edit
count within this one-cell experiment is two. It assumes neither monotonicity
nor a unique triggering pair. It makes no claim about other inputs or cells.
The 70 trajectories contributed 4,550 full-vocabulary decisions to the live
Lean checker. The portable proof checks their relabeled sequences and the
four binary32 scores above. Re-run inference to check every score again.

## Selection

We used the first sampled utterance where switching only the V tensors
increased edit cost. [Bisection](cell-evidence/location.json) over C-order
prefixes of the 1,915 changed entries separated prefixes of lengths 1,025
and 1,026. Each round retained endpoints on opposite sides of the baseline
cost, so no monotonicity was required. We then tested that differing cell
alone and selected the two-read schedule during exploration. The test is a
reproducible case study, separate from the preselected 320-utterance results.
