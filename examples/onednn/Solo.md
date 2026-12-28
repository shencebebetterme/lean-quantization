# How can a zero row change an ARC answer?

[中文](Solo.zh-CN.md) · [MLAS experiment](../mlas/DIRECT.md) · [Qwen2.5 deployment](Deployment.md) · [oneDNN captures](evidence/solo.json) · [Lean theorems](ChoiceScope.lean)

At layer 3's down projection in [Qwen2.5-0.5B-Instruct INT8](https://huggingface.co/onnx-community/Qwen2.5-0.5B-Instruct/blob/22942cb7d7ba4cc81bb4673549ca4d4614469b5e/onnx/model_int8.onnx), **all 4,864 activation bytes** in one token row equal the activation zero point. Every centered product is zero. With the original weight order and an AVX2 cap, the measured oneDNN output row contains 895 zeros and a single 1,000 in column 62. Changing just this integer to zero makes Mercury_7212993 switch from B to the correct C. Both choices of token row, 12 and 37, work independently. Each also changes the unrestricted winner from token 425 to 356.

The [MLAS test under QEMU Haswell](../mlas/DIRECT.md) observed a second change on Mercury_7250058. The host oneDNN run already answers B on this question and stays at B after the correction. The local integer tensors match across the two systems. They can still have different final logits. This experiment preserves the observed discrepancy without attributing it to a particular floating-point operator.

| Item in the 32-question slice | Gold | Token row | MLAS guest | oneDNN AVX2 | Local swap | Full layout | Native VNNI with reverse switch |
|---|---|---:|---|---|---|---|---|
| 3 · Mercury_407327 | D | 78 | A → D | A → D | A | D | D → A |
| 10 · Mercury_7250058 | B | 44 | A → B | B → B | C | D | D → C |
| 14 · Mercury_7212993 | C | 12 | B → C | B → C | C | D | D → D |
| 14 · Mercury_7212993 | C | 37 | B → C | B → C | C | D | D → D |
| 21 · CSZ20679 | C | 34 | A → A | A → C | A | B | B → A |
| 24 · MCAS_2001_5_19 | C | 8 | B → A | B → A | B | B | B → D |

Rows and columns start from zero. The slice takes 16 questions per [ARC test split](../mlas/ARC.md), Challenge first. The five selected questions and individual positions are diagnostic examples. The **local swap** and **full layout** columns are separate AVX2 runs without an added integer correction. An arithmetically exact projection does not guarantee a correct answer.

## Where the nonzero output comes from

At input channels 2246 and 2247, the weights in column 62 are −7 and −127. This is the only unsafe pair in the 4,864 × 896 matrix. For an activation zero point `z`, the uncentered pair sum is `−134z`. If it clips to −32,768 before zero-point compensation, the corrected dot equals `max(0, 134z − 32768)`. [Lean proves](ChoiceScope.lean) this formula and the threshold **245** for arbitrary safe pairs before and after these two weights. It gives 1,000 for 252 and 1,134 for 253. The [JIT watchpoint](Qwen.md) follows the same pair on a separate French-capital prompt.

* The [builder](solo.py) reproduces the MLAS diagnostic graph byte for byte. It changes only the registration of the 168 integer projections to the [oneDNN kernel](kernel.hpp). ONNX Runtime 1.24.4 CPU runs the rest with four threads and graph optimizations disabled. This is a controlled route with custom operators. A standard Add after the target projection accepts a single nonzero int32 correction.
* The [worker](solo_capture.py) checks all 235,648 target outputs per ISA against independently computed dots. For each of the 42 centered-zero rows in these five prompts, it verifies that the source bytes and zero point agree across both paths, and the two actual output rows differ at exactly one column. A forward trial uses the native value at that column. The reverse trial puts the AVX2 value into the native path. Other rows and later computations are free to differ between paths. Every trial is repeated in reverse order. Each unmodified baseline matches its standalone graph across the entire vocabulary.
* There were **18,312** oneDNN 3.15 matmuls on each path. The AVX2 run dispatched `gemm:jit` and the uncapped run dispatched `brg_matmul:avx512_core_vnni`. The local swap exchanges channels 2247 and 2248 of this single projection. Lean's `qorder` checker verifies the entire matrix against the actual Gather, including the lower bound of two moved channels. The full layout uses the [deployment plan](Deployment.md). Its AVX2 output, the three native layouts and the independent unsigned ORT recode agree in all 151,936 final scores on every prompt.
* The five AVX2 activation tensors, original outputs and single corrections reconstruct **11,769,600 bytes** of the [MLAS guest archives](../mlas/direct/) exactly. All 47 AVX2 vocabulary hashes, answer logits and winners also match the independent host `PairRaw` run. Eight of those forced answers differ from the guest. Across the 42 single changes, 23 answers change on AVX2 and 26 on VNNI. The same 1,000 correction at row 26 of question 14 gives A, at row 33 it gives D, and at row 12 it gives C. The [position theorem](ChoiceScope.lean) shows why a continuation invariant under exchanging those positions could not produce these differences.

## Reproduce

From the repository root, these two commands use the checked-in [6,708-byte table](evidence/solo.bin) and Python's standard library. The second additionally uses the pinned Lean toolchain, leanexport and Nanoda.

```sh
python3 -S examples/onednn/solo_replay.py
python3 -S examples/onednn/paired_proof.py solo --lean
```

The [paired proof](evidence/solo-proof.json) covers all 84 before/after comparisons in AVX2 then VNNI order. The export reader compares every input byte and every changed position with the compact records before Nanoda checks the proof. The sharp common radius for these four-way decisions is 0.0000743865966796875 logit units. It applies to independent changes of the **answer scores**. The unrestricted winners are checked from the full vocabulary during capture. The columns named `recode` and `raw` in this reusable proof format stand for baseline and single change, respectively.

For the physical CPU run, first prepare the [oneDNN deployment plugin](Deployment.md) at `.work/dnnl-deploy/kernel.so` and the [ARC cache](../arc/README.md). Use a fresh output directory. This reproduction expects an AVX-512 VNNI host with the oneDNN build described in [the setup](README.md).

```sh
python examples/onednn/solo.py --cache .work/qwen-cache --graphs .work/dnnl-deploy \
  --output .work/qwen-solo
python3 -S examples/onednn/solo_replay.py --directory .work/qwen-solo
```

The full run constructs Lean witnesses from both complete 4,864-element dots. It checks all answer selections and full-vocabulary winners and sends the exported terms to Nanoda. The graph execution and provenance of the captured bytes remain empirical. The [ARC attribution and license](../arc/README.md#attribution-and-scope) apply.
