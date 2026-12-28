# Exact orders with fewer activation gathers

[简体中文](ELISION.zh-CN.md) · [Movement certificates](ORDER.md) · [Sparse proofs](WITNESS.md)

[elision.py](elision.py) takes an exported decoder and a reference ARC
capture. It computes a plan, proves three minima, installs and checks
the plan in ONNX, then compares every final vocabulary row under CPU
ONNX Runtime. The script needs no matching solver.

| Model | Activation sites | Gathers after elision | Nonidentity tables | Moved entries | Omitted U8 elements per row |
|---|---:|---:|---:|---:|---:|
| Qwen2.5-0.5B-Instruct | 96 | 76 | 2 | 354 | 61,568 |
| Qwen3-0.6B | 112 | 97 | 4 | 639 | 35,840 |
| Helium-1-preview-2B | 97 | 72 | 3 | 382 | 140,160 |

The original plans use a nonidentity permutation at every site. Elision
keeps each site's original order whenever that order is already exact.
Every semantically exact candidate in this model must reorder all the
remaining sites. This is a **pointwise** minimum and also minimizes the
sum of the widths of all reordered sites. The final column counts the
elements omitted if an explicit gather writes one U8 row at each site.
The model allows one common permutation for all consumers of a shared
activation. Compiler fusion, alternative arithmetic and latency are
outside this objective.

## Measurements on ARC

On the three graphs combined, 60 of 305 explicit activation gathers
were removed. We ran all 3,548 pinned ARC questions per model on
CPU ONNX Runtime 1.24.4 with four threads, graph optimizations disabled
and no plugin, on an AMD EPYC 9654. Each model's recoded graph was
the reference. The links contain model, plan and output digests.

| Model | Final FP32 vocabulary values | Different bytes | ARC-Challenge correct / 1,172 | ARC-Easy correct / 2,376 |
|---|---:|---:|---:|---:|
| [Qwen2.5](evidence/elision-qwen.json) | 539,068,928 | 0 | 355 | 845 |
| [Qwen3](evidence/elision-q3.json) | 539,068,928 | 0 | 346 | 918 |
| [Helium](evidence/elision-he.json) | 170,304,000 | 0 | 434 | 1,152 |

The checks covered **1,248,441,856 FP32 values** and 10,644 answers.
The full captures were compared byte for byte, including unselected
tokens and signed zeros. The runs used `--reuse` to check separately
generated models and captures. The [integer proofs](WITNESS.md)
cover arbitrary U8 activation rows within their contract. The FP32
agreement is an observation for these prompts and this runtime.

## Reproduce the complete check

Use the [ARC setup](../arc/README.md#run-the-models), its pinned
dependencies, the project's Lean toolchain, lean4export and Nanoda.
Prepare the reference recode model and tokenizer first. Here is an
example with Qwen3. Use a fresh output directory. Vocabulary captures
alone use about 2 GiB per Qwen run.

```sh
export CACHE="$PWD/.work/avx2/cache" RUN="$PWD/.work/elision"
export QWEN="$RUN/qwen-models" MODELS="$RUN/models"
lake --wfail build qgreedy
python examples/deploy/run.py prepare qwen3 --cache "$CACHE" --output "$MODELS/qwen3"
python examples/arc/suite.py q3 --cache "$CACHE" --qwen "$QWEN" --deploy "$MODELS" \
  --modes recode --capture --output "$RUN/reference"
python examples/assignment/elision.py q3 "$CACHE" "$RUN/reference/q3/recode" "$RUN/elided-q3"
```

For Helium replace `qwen3` with `helium` and `q3` with `he`. For
Qwen2.5 use `qwen` as the family and prepare the reference with
`python examples/qwen/run.py prepare --cache "$CACHE" --output "$QWEN"`.
An existing unoptimized reference capture from the full ARC suite can
be reused directly. The elision command uses the local cache offline.

* Add `--layouts 2` to independently replay all columns under the
  installed orders using two workers. This part can take hours.
* Add `--reuse ORDERED_DIRECTORY CAPTURE_DIRECTORY` to recheck a
  previous deployment and its measured results. The checker still
  regenerates the plan, proofs and graph. It skips candidate inference.
* To exercise rejection of changed models, metadata and vocabulary
  bytes without running the models, use
  `python examples/assignment/check_elision.py -v`.

## What ties the proofs to the run?

1. [ordercover.py](ordercover.py) assigns identity at clean sites and
   passes all signed matrices to the compiled `qorderdual --cover`
   checker. [witness.py](witness.py) reconstructs the same orders from
   the archive and checks each plan entry, including both weight digests.
   Lean, leanchecker and Nanoda verify the lower bounds on movement,
   nonidentity tables and changed sites. With `--layouts` they also
   verify all selected matrix panels.
2. [The deployment checker](../deploy/check.py) regenerates the graph
   from the original weights and the plan. It compares the graph and
   any external data with the installed files and checks the actual
   activation and weight operands. Both reports bind the same plan hash.
3. [The ARC reader](../arc/report.py) binds the reference to the
   pinned graph, tokenizer and prompts. Lean re-extracts all answer
   choices from the reference vocabulary rows. The script compares
   their exact scores and first winners to the [published evidence](../arc/evidence).
4. The model files named by the measured run must match the deployment.
   The script compares every captured FP32 byte, including scores for
   tokens outside the answers, plus the selected scores, winners and
   per-question metadata. These are checks of the measured executions.
   Input preparation, file binding and ORT execution remain external.

Keep model files, generated proof inputs and vocabulary captures local.
Only compact measurements are needed for the public record.
