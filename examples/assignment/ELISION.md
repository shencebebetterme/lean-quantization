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

## Direct Qwen2.5 CPU timings

[Raw timings and model hashes](evidence/latency-qwen.json) cover
1,152 measured calls to `InferenceSession.run`. The table reports
the median in ms with the empirical 10th–90th percentile range.
The final two columns divide each time by the original `perm` time
in the **same round**, then take the median of the 144 ratios.

| Deployment | Prefill 64 | Decode one, past 64 | Prefill ratio | Decode ratio |
|---|---:|---:|---:|---:|
| Original `perm` | 242.15 [224.01, 311.10] | 128.03 [115.68, 150.35] | 1 | 1 |
| `elide` | 232.69 [213.82, 288.01] | 128.56 [115.60, 149.44] | 0.956 | 0.991 |
| `auto` | 201.59 [180.72, 249.95] | 127.96 [116.10, 148.00] | 0.818 | 0.990 |
| `recode` | 200.73 [183.66, 250.34] | 127.92 [115.24, 147.25] | 0.820 | 0.987 |

`elide` was faster in 119 of 144 prefill rounds and 76 of 144
decode rounds. Its paired 10th–90th percentile ratios were
[0.884, 1.026] and [0.922, 1.085]. The decoder measurements do
not establish a consistent advantage. Medians of paired ratios can
differ from ratios of medians. These ranges describe one shared host,
without a guarantee of speedup. The one-minute load average changed
from 116.79 to 96.38 and the four sibling hardware threads were busy
5.9–11.9% of the time.

[latency.py](latency.py) selected all six ARC questions encoded as
exactly 64 tokens by **all three** tokenizers. Each graph kept an
independent CPU session with graph optimization and thread spinning
disabled. The caller and three workers were pinned separately to
logical CPUs 94, 91, 93 and 95 on four physical cores sharing one
L3 cache. We warmed all methods on every prompt and stage. Each
prompt and stage then used all 24 permutations of the four methods
in seeded, interleaved rounds. The timer covers a batch-one call
returning all logits and all key/value tensors. Session construction,
input preparation, output comparison and token selection are outside
the timer. Every decode received the same reference prefill cache
and its full-vocabulary greedy token. The compiled Lean `qgreedy`
checker verified both greedy decisions for every prompt. We compared
all returned tensors byte for byte with the recoded reference after
each round.

Only Qwen2.5 has measured latency in this record. The same script
accepts `q3` and `he`. After preparing the [ARC models](../arc/README.md#run-the-models)
and the ordered graph below, choose four available physical cores
on a Linux host. The Qwen2.5 process used about 7.1 GiB at peak.

```sh
# Use this preparation step if the Qwen auto graph does not already exist.
python examples/deploy/check.py repair "$CACHE/qwen05/onnx/model_int8.onnx" \
  --require-all --candidate "$MODELS/qwen/auto"
python examples/assignment/latency.py qwen --cpus 94 91 93 95 \
  --cache "$CACHE" --qwen "$QWEN" --deploy "$MODELS" \
  --elided "$RUN/elided-qwen/ordered" --output "$RUN/timing.json"
python examples/assignment/check_latency.py -v
```

The tests recompute all published timing summaries from the raw rounds.
Set `ORDER_MODELS="$CACHE"` for the test command to recompute the
common-length prompt set from all three tokenizers and the corpus.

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
