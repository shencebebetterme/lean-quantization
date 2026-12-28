# Local ONNX Runtime guard for integer division and broadcast rank

[Examples and proof](README.md) · [Tests](regression.patch) · [Guard](guard.patch) · [Output](evidence/guarded.json)

The patches target [v1.32.0 at fab30a4](https://github.com/microsoft/onnxruntime/tree/fab30a46491a40f5e4c968b80e8a59acbbb91b53).
This repository contains a local candidate fix. No upstream change is implied.
See [Microsoft's MIT license](ORT-LICENSE) for the upstream material in the patches.

## Reproduce

Use the [isolated Python environment](README.md#reproduce-in-one-minute),
a C++ build toolchain, Git, and a new scratch path. This downloads and
builds ONNX Runtime and its dependencies. Run from the project root.

```sh
python -m pip install cmake==3.31.10 ninja==1.13.2 setuptools wheel
JOBS=8 examples/divmul/build.sh .work/local-ort
```

[build.sh](build.sh) applies the test patch first. It requires the two
specific regression failures and compares the locally built Python extension
against the CPU wheel trace. The guard is then applied to that checkout
and the targets are rebuilt. [native.py](native.py) rejects a fallback to
the installed Python package. The extension and test binary both changed
in the measured run. A source build may warn about missing wheel packaging
metadata. The version, commit and resolved native module path are checked
separately.

## What the guard does

1. Remove INT32 and INT64 from the type allowlist for this rewrite.
   Their quotients truncate before multiplication. The [Lean condition](../../Quantization/DivMul.lean)
   also permits a future, narrower optimization for proven unit divisors.
2. With a nonscalar one-element numerator, require at least one surviving
   input to have known rank no smaller than the initializer's rank. Otherwise
   leave both operators in place. Scalars need no extra shape test.
3. Retain the upstream floating-point comparisons and other eligibility checks.
   The compiler's current floating reassociation still changes the last bit
   on `5/3`. Strict floating reproducibility requires a separate policy.

The existing [five-pair test model](https://github.com/microsoft/onnxruntime/blob/fab30a46491a40f5e4c968b80e8a59acbbb91b53/onnxruntime/test/testdata/transform/fusion/div_mul.py)
contains an INT64 pair. Its old assertion expected three fusions, so that
assertion failed with the type guard. The updated test checks the three
specific surviving multiplications by name. The two floating-point pairs
still fuse. The new tests exercise both Mul operand orders, INT32, INT64,
scalar one and rank-one/rank-two singleton tensors.

## Observed results on Linux x86-64

| Check | Before | With guard |
|---|---:|---:|
| Targeted `*DivMulFusion*` | 4 passed, 2 failed | 6 passed |
| Changed integer lanes, BASIC | 516,112 / 1,044,480 | 0 / 1,044,480 |
| Changed ArgMax decisions, BASIC | 16 / 16 | 0 / 16 |
| Dropped ranks, BASIC | 56 / 56 | 0 / 56 |
| Eligible float fusions, BASIC | 144 / 144 | 144 / 144 |
| Changed one-ulp cases, BASIC | 8 / 8 | 8 / 8 |

ALL had the same counts. The sweep repeats the same 65,280 pairs over two
widths, two operand orders and four opsets. Results for OFF and selective
disable were unchanged. The baseline matrix from source matched
[the 13 wheel runs](evidence/wheels.json), including the exact trace hash.

The following suites were also run from the original guarded Release build.
The two test filters in the first two rows overlap. The last row uses a
different binary. No row had a failure.

| Test command | Passed | Skipped | Ran |
|---|---:|---:|---:|
| `./onnxruntime_test_all --gtest_filter='GraphTransformationTests.*'` | 468 | 42 | 510 |
| `./onnxruntime_test_all` | 2,898 | 45 | 2,943 |
| `./onnxruntime_provider_test --gtest_filter='*Div*:*MulTest*'` | 25 | 3 | 28 |

The build used GCC 11.5, CMake 3.31.10, Ninja 1.13.2 and Python 3.13.2.
The system GNU assembler 2.35.2 rejected VEX-encoded AVX-VNNI instructions.
The reproduction command sets `MLAS_COMPILER_SUPPORTS_AVXVNNI=OFF`.
This affects MLAS kernel availability. The two-node reproductions contain
no matrix multiplication. No CUDA execution, other providers or universal
claim about all optimizer combinations is included.
