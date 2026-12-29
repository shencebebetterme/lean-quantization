# A compiler change can raise accuracy while changing individual predictions

A fixed-point nearest-centroid classifier gets **1,589** of 1,797 held-out digits right in ONNX. Replacing its last dequantize–quantize edge with a direct TOSA rescale raises that figure to **1,601**. A release gate based only on total accuracy could approve a change that breaks **12 previously correct predictions**.

| Result on the same rows | ONNX | Direct TOSA head | Corrected TOSA head |
|---|---:|---:|---:|
| Correct predictions | 1,589 | 1,601 | 1,589 |
| Accuracy | 88.43% | 89.09% | 88.43% |
| Score codes different from ONNX, out of 17,970 | 0 | 4,411 | 0 |
| Rows with any changed score | 0 | 1,677 | 0 |
| Decisions different from ONNX | 0 | 40 | 0 |

Of those 40 changes, **24** fix a mistake, **12** introduce a mistake and **4** switch between two wrong answers. The correction restores the source semantics, including its mistakes. The measurement describes this classifier and this test split only.

## Recheck the decision counts offline

Run in the lean-quantization root with Elan and Lean 4.35.0.

```sh
lake build
lake env lean -DwarningAsError=true examples/digits/Cohort.lean
# Alternatively, run Lean, leanchecker and an independent Nanoda replay.
python3 examples/digits/replay_cohort.py
```

[The generated certificate](Cohort.lean) contains all 1,797 rows of **ten input codes and a label**, in official test order. There are no model weights or raw input images in the file. It computes both first-index winners and the robustness test for each row with `decide +kernel`, then proves the combined result by [`tally_append`](../../Quantization/Impact.lean). The equation for `Optdigits.checked` has the form

```lean
tally (half 0 0) cohort = ⟨1797, 1589, 1601, 40, 24, 12, 4, 1587⟩
```

These entries count rows, ONNX correct, direct correct, changed, improved, regressed, changed to another wrong answer and robust, in that order. For arbitrary legal parameters and labeled rows, `tally_balanced` proves the accuracy accounting identities, the partition of changes and the bound from robust rows. [`audit_spec`](../../Quantization/Decisions.lean) proves the arithmetic repair preserves the winner for every row. Of the 210 rows outside the stronger independent 0/+1 margin guarantee, 40 actually change.

## Inspect a regression

At test index **154** the label is 4. Class 1 rounds from 26.5 to 26 under nearest even and to 27 under single rounding. Class 4 gets 27 on both paths. The first index wins a tie.

| Class | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Input codes | 25 | **53** | 22 | 31 | **54** | 33 | 32 | 37 | 40 | 34 |
| ONNX and corrected | 12 | 26 | 11 | 16 | **27** | 16 | 16 | 18 | 20 | 17 |
| Direct TOSA | 13 | **27** | 11 | 16 | **27** | 17 | 16 | 19 | 20 | 17 |

```sh
# Exits 1 because the winner changes from 4 to 1.
printf '[25,53,22,31,54,33,32,37,40,34]\n' | .lake/build/bin/qaudit argmax 1073741824 31 0 0
```

## Regenerate the model and proofs

Use Linux x86-64, CPython 3.13, the built Lean executables and a fresh output path. The dataset download is opt-in and checked against the archive hash in [NOTICE.txt](NOTICE.txt). To use a local copy, replace `--download` with `--archive /path/to/optdigits.zip`.

```sh
python3.13 -m venv .venv/quant
.venv/quant/bin/python -m pip install --only-binary=:all: -r requirements-backends.txt
PATH="$PWD/.venv/quant/bin:$PATH" .venv/quant/bin/python examples/digits/run.py \
  --download --output /tmp/digit-audit
```

The [training code](dataset.py) reads `optdigits.tra` and `optdigits.tes` separately. UCI used 30 writers for training and 13 others for testing. Each 8 × 8 input has integer features in [0, 16]. For class `j`, let `C[j]` be 16 times the mean of its training examples, rounded to the nearest integer with half ties up. We use the following score, omitting the input norm shared across classes.

```text
W[j] = 32 × C[j]
b[j] = −sum(C[j]²)
score[j] = x · W[j] + b[j]
```

The smallest power-of-two scale covering the training score magnitudes within 127 codes is 16,384. Neither centroids nor calibration use test labels. The second scale is twice the first, giving the motivating ratio 1/2. Both zero points are zero. The [ONNX graph](model.py) uses opset 23 and exports scores, first-stage codes, final codes and winners. The sum of absolute products and bias stays below 2²⁴ for every allowed input, so integer partial sums are exact in binary32. The script checks the ONNX reference evaluator and ONNX Runtime CPU with optimizations on and off against an independent integer computation.

Only the final DQ → Q edge and ArgMax are translated. The Arm TOSA reference model executes direct and corrected PRO-INT FlatBuffers, with and without ArgMax, on the same codes from ONNX Runtime. Each file passes MLIR validation. The script checks every output code and decision, compares the compiled Lean gate on every row and regenerates `Cohort.lean`. It rechecks the proof with Lean and Nanoda. A byte comparison against the checked-in certificate detects changes to the input rows even if all aggregate counts stay equal.

| Artifact | What to inspect |
|---|---|
| `classifier.onnx` | Full classifier, including both quantizers and the first-index ArgMax |
| `lowered/` | Exact parameters, arithmetic proofs, corrected rescale and validated MLIR |
| `direct.tosa`, `*_argmax.tosa` | Direct rescale and the two decision paths |
| `scores.jsonl`, `decisions.jsonl` | Input to `qaudit argmax` and its row-level output |
| `changed.csv`, `report.json` | All changes, original labels and totals |
| `io.npz` | Intermediate arrays for the optional cross-project replay |

## Reuse the same run across all four projects

With the [sibling checkouts](../pipeline/README.md), one command runs their full tests and this experiment. The classifier is fitted once.

```sh
python3.13 examples/pipeline/verify.py --all --digits --output /tmp/digit-suite
```

The [integration script](../pipeline/digits.py) checks all 650 weights and biases against Rust Safetensors and the file ranges reported by Lean. It exports a JAX StableHLO dot, obtains a kernel-checked proof for folding the RHS transpose across 1,150,080 ordered products, and executes both MLIR programs with the reference interpreter. Adding the bias reproduces all 17,970 scores.

It saves predictions as Parquet. Lean Arrow compares a sliced 15-chunk reference to the 8-chunk file columns. The first original/direct discrepancy is row 5 (3 → 9, true label 5). The comparison checks all 40 changed indices, then confirms the corrected column matches every row. Run `audit.sql` in DuckDB from the generated `digits/pipeline` directory to recompute the counts. The independent [array check](records.py) also rejects changes that preserve the first discrepancy and every summary count.

### Matching the saved columns to the model

The two [Arrow certificates](https://github.com/shencebebetterme/lean-apache-arrow/blob/main/docs/protocol.md#comparison-certificates)
in `direct-proof/` and `corrected-proof/` recheck the literal buffers after
the Parquet read, the validity of every view, the source slice and the complete
difference lists. The [joint proof](../pipeline/PredictionAudit.lean) goes further.
It binds all three logical columns to their respective computations on the
original test features and file parameters. This includes positions where all
three predictions agree.

| Test row | Label | Reference | Direct | Corrected |
| ---: | ---: | ---: | ---: | ---: |
| 69 | 9 | 8 | 8 | 8 |
| 275 | 9 | 7 | 7 | 7 |

Swap these two predictions in **every** column while keeping row IDs fixed.
Both accuracy figures, all 40 differing positions and both comparison verdicts
survive. In the [test](../pipeline/check_alignment.py) the modified comparison
certificates still compile. Lean then rejects the claims that the saved reference
and direct values are the predictions for these inputs. The test uses temporary
copies. The original evidence is preserved.

### From checkpoint bytes to a decision

The joint run writes the proof sources to `digits/pipeline/` and reuses the exact `digits/Cohort.lean` checked above. Lean, leanchecker and Nanoda each check the proof chain. The larger check takes several minutes and uses several GiB of memory. The single-repository command above remains available for just the score and label audit.

| Source | What it establishes |
|---|---|
| `Checked.lean` | A certificate for the rewrite extracted from the actual JAX dot |
| [Classifier.lean](../pipeline/Classifier.lean) | The two signed I32 readers agree on in-bounds words. For arbitrary images and complete parameter rows of this shape, the corrected decision equals the original dot's first winner under the same exact integer evaluator. |
| `Observed.lean` | The 64 features of image 154 and the 2,600 bytes of weights and biases emitted by the [witness generator](../pipeline/classifier_proof.py) |
| [Regression.lean](../pipeline/Regression.lean) | Lean recomputes ten scores and codes from this witness. For every batch matching image 154 at that index the original, direct and corrected winners are 4, 1 and 4. |
| [Batch.lean](../pipeline/Batch.lean) | A recursive dot over naturals gives the same first-quantizer codes as the original ordered integer dot and the file decoder, provided the cached coefficients match the selected bytes. |
| [BatchBounds.lean](../pipeline/BatchBounds.lean) | Each product, every sum of at most 64 terms and the biased output fit in i32 under explicit activation and parameter bounds. |
| `BatchInputs.lean` | [Generated](../pipeline/batch_inputs.py) from the 2,600 payload bytes and all 115,008 test features with 1,797 labels. Lean checks the 650 cached words against the signed byte reader and checks the bounds and code table in 113 blocks. |
| [AllRows.lean](../pipeline/AllRows.lean) | The original integer dot and the computation using selected I32 rows both produce the complete labeled cohort. All 17,970 corrected final scores and all 1,797 first-index winners match the reference. |
| `Predictions.lean` and `PredictionViews.lean` | [Generated](../pipeline/prediction_inputs.py) decision pairs and the two Arrow proofs in separate namespaces. Lean recomputes each pair from its ten scores and validates the chunk buffers. |
| [PredictionAudit.lean](../pipeline/PredictionAudit.lean) | The model and the two physical comparisons agree at every row. `DigitAudit.Output.differences` identifies the same changed positions, and `corrected_matches` proves equality with the original reference. |

To isolate the two competing classes, the script uses `safetensors-check --tensor weight --rows 1 1` and the corresponding queries for class 4 and both biases. Reading 2 × (256 + 4) bytes of the payload suffices to recover scores 862,231 and 881,269. The full ten-class proof checks every row of the parameter matrix. `audit.json` retains the file ranges, comparison results and proof roots.

The standalone cohort theorem begins with the listed codes and labels. In the joint proof, `DigitAudit.Batch.original_scores` and `file_scores` derive that very list from the test features, labels, parameter bytes and checked dot request. `accumulators` bounds every partial sum by 8,388,608 and proves it and its biased value round-trip through signed 32-bit words. These checks use integer arithmetic. Data acquisition, fitting, ONNX execution, file I/O and MLIR translation are checked by separate experiments. The proofs make no prediction about accuracy on other data.

**Dataset attribution.** E. Alpaydin & C. Kaynak (1998), [Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49), UCI Machine Learning Repository, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). This experiment fits a classifier and derives quantized scores and predictions from the published splits. See [NOTICE.txt](NOTICE.txt).
