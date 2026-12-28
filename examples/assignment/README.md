# Minimum-cost even/odd row pairing

[简体中文](README.zh-CN.md)

For a row-major `K × N` matrix of signed bytes, put `m = K / 2`. Keep row
`2i` in the first lane of each pair and choose row `2π(i)+1` for its partner.
The cost of pairing `i` with `j` is the number of columns `t` for which
`abs(W[2i,t] + W[2j+1,t]) > 128`. Both endpoints ±128 are free. A single
permutation is shared by all columns. The identity gives consecutive pairs.

## Reproduce the 64-byte MiniLM example

Run from the repository root with the pinned Lean toolchain.

```sh
lake --wfail build qassign
lake env lean -DwarningAsError=true --run examples/assignment/MiniLM.lean .work/pair
.lake/build/bin/qassign .work/pair/weights.bin .work/pair/certificate.txt
python3 examples/assignment/check.py
```

The Lean kernel checks the slice and the proof of the minimum before
exporting the exact bytes and vectors to the two files. The CLI returns

```json
{"cost":1,"dual":1,"identity_cost":3,"k":8,"n":8,"optimal":true}
```

The four lines of `certificate.txt` are `K N`, the zero-based permutation
π, and integer potentials u and v. Each vector has exactly m entries.
`weights.bin` contains exactly K·N bytes, in two's complement with no
header or padding. Exit 1 means a certificate check failed. Exit 2 means
an input, shape or file error.

```text
8 8
0 2 3 1
1 1 0 1
0 -1 -1 0
```

The example is an intentionally small slice with a nontrivial obstruction.
Every row and every column of the cost matrix has a zero. Rows 0, 1 and 3
can only use columns 1 and 2 at zero cost, so at least one correction is
unavoidable. The certificate attains this lower bound.

```text
1 0 0 1
1 0 0 1
0 0 0 0
1 0 1 2
```

The same weights permit the unrestricted pairs (0,2), (1,7), (3,5), (4,6)
with cost **zero**. [MiniLM.lean](MiniLM.lean) also proves this counterexample
to extending the even/odd optimum to arbitrary pairings.

## What Lean checks

[Assignment.lean](../../Quantization/Assignment.lean) proves
`optimal_of_certificate` for arbitrary natural costs. For every edge
`u[i] + v[j] ≤ C[i,j]`, with equality on selected edges. Each matching sums
each potential once, so `sum(u) + sum(v)` bounds every total from below.
`Permutation.order_perm` shows that interleaving the pairs still visits every
K index once. Apply that order to both activations and weights.

`accept_iff` connects the executable check to the signed-byte definition,
shape, permutation, equality and all inequalities. It sign-extends the
bytes before addition, counts selected edges exactly and stops scanning
other edges when the required lower bound is reached. A nonpositive
bound is immediate. Neither a supplied cost matrix nor a solver is needed.
`accept_optimal` and `accept_totals` prove minimality and the reported
equalities for accepted data. The objective counts corrections. It
does not model packing, memory traffic or wall time.

The kernel proof uses the embedded bytes. Reading ONNX, parsing the text
certificate, printing JSON and running the compiled CLI are outside the
kernel proof. [check.py](check.py) tests those boundaries, including
mutations that keep *all selected edges tight*, exhaustive permutations
through m = 6, all 65,536 signed-byte pairs and a 1536 × 384 stress test.

## Verify provenance against a local model

The example uses [all-MiniLM-L6-v2 at revision 1110a243](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/blob/1110a243fdf4706b3f48f1d95db1a4f5529b4d41/onnx/model_qint8_avx512_vnni.onnx),
initializer `onnx::MatMul_977_quantized`, slice `[0:8, 260:268]` with zero-based
half-open indices. The optional test checks the file SHA-256, tensor type
and shape, then compares each of the 64 source bytes with the Lean export.
No model download is needed for the default tests.

```sh
python3 -m pip install -r requirements-model.txt
python3 examples/assignment/check.py --onnx /path/to/model_qint8_avx512_vnni.onnx
```
