# Trace a changed int8 result back to its checkpoint byte

Output coordinate **[7, 13]** reads file byte **259** (zero-based). Its signed value is −3. The reference returns −2, a direct TOSA rescale returns −1 and the repaired vector path returns −2. This example checks that chain at every coordinate and proves a general statement about the transformation.

[Download the bilingual offline lab](showcase/README.md) to follow a selected byte through the four libraries and try the individual counterexamples.

[Try the same four projects on a labeled classifier](../digits/README.md) to check weight ranges, a JAX transpose fold, ONNX and TOSA decisions and the saved Parquet predictions. The cohort proof covers all 1,797 rows, including the 12 previously correct predictions lost under direct lowering.

The classifier also has a [proof starting from the model bytes](Classifier.lean). For any batch of this shape, the same ordered integer dot and the same row bytes, `DigitAudit.deploy_from_file` relates signed little-endian decoding, the original StableHLO dot and the corrected first-index winner. The [row 154 regression](Regression.lean) fixes one image and the checkpoint bytes while leaving the other 1,796 images arbitrary. The [full batch](AllRows.lean) instantiates all 1,797 images, verifies every score code and proves that each partial sum fits in i32. The `--all --digits` run generates the input literals and checks the [complete chain](../digits/README.md#from-checkpoint-bytes-to-a-decision).

## Run the four libraries together

Place this repository next to [lean-safetensors](https://github.com/shencebebetterme/lean-safetensors), [lean-apache-arrow](https://github.com/shencebebetterme/lean-apache-arrow) and [lean-stablehlo](https://github.com/shencebebetterme/lean-stablehlo). Access to each checkout is required. They share Lean 4.35.0. This optional example adds no cross-repository dependency to the main Lake package or CI.

From the lean-quantization root on Linux with Elan and Python installed, run

```sh
python3 examples/pipeline/demo.py
```

Use `--output run-1` to keep the generated checkpoint, a truncated negative control, the Arrow snapshot, Lean certificate and `trace.csv` in a new directory. Use `--workspace DIR` when the three other checkouts are under a different parent. No model download is needed.

| Step | What happens to coordinate [7, 13] |
|---|---|
| Safetensors | A 120-byte padded header puts the payload at file offset 128. A scalar occupies four bytes. The I8 tensor covers payload bytes [4, 264). |
| Arrow | Two slices select [6, 262). Logical row 125 reads payload byte 131. Its file offset is 128 + 131 = 259. |
| StableHLO | A 4 × 8 × 8 input goes through two inverse transposes and a reshape. Removing both transposes preserves the 16 × 16 result. Row-major index 7 × 16 + 13 = 125. |
| Quantization | −3 divided by 2 is halfway between −2 and −1. The correction restores the even neighbor before narrowing. |

The test sweeps all 256 signed codes. It finds 64 differences before correction and zero after. It generates the StableHLO certificate from [layout.json](layout.json), disables the fallback scan, and rechecks both the certificate and the [cross-library proof](Pipeline.lean) with Lean and Nanoda. The [Lean executor](Execute.lean) and four separate CLIs are compared with an independent Python calculation.

## What generalizes

- `Deployment.Source.accepted` and `decode_eq` give a well-formed flat Arrow view of an I8 tensor and prove slicing equals materialization, including nonzero offsets.
- `address` proves that every indexed byte lies inside the tensor and its backing buffer once the selected length matches the input shape.
- `deployment` covers arbitrary accepted layout rewrites, slice plans and shared legal parameters per output coordinate. The optimized computation uses the fixed-width RVV lane model. Its signed result equals the original exact ONNX value.
- `trace_mismatch` identifies the physical source byte of each uncorrected discrepancy, even when several outputs read one broadcast value.

The proof starts with a checked layout, a corresponding immutable payload and declared shapes and parameters. It assumes the same file version between reads, and the same channel mapping at each output position. It compares final codes. It does not verify parsers, system calls, floating-point edge cases or native binaries. [The RVV example](../rvv/README.md) additionally checks saturation flags.

## Repeat with upstream implementations

Install the optional dependencies in separate environments to respect the TOSA and JAX NumPy pins. Use a fresh output directory. These commands were tested on Linux x86-64.

```sh
python3 examples/pipeline/demo.py --output run-1
python3.13 -m venv .venv/data
python3.13 -m venv .venv/quant
.venv/data/bin/python -m pip install --only-binary=:all: \
  -r ../lean-safetensors/tests/requirements.txt \
  -r ../lean-apache-arrow/requirements-pyarrow.txt \
  -r ../lean-stablehlo/requirements-mlir.txt
.venv/quant/bin/python -m pip install --only-binary=:all: -r requirements-backends.txt
.venv/data/bin/python examples/pipeline/runtimes.py run-1 --quant-python .venv/quant/bin/python
```

The [runtime test](runtimes.py) reads the same fixture with Rust-backed Safetensors and PyArrow, checks buffer addresses after each slice, and executes both [before](before.mlir) and [after](after.mlir) in the StableHLO reference interpreter. It feeds the resulting bytes to ONNX Runtime and the Arm reference model for both a direct and a repaired TOSA 1.0.2 graph. The Arm tool may print a version compatibility warning. The test requires `TOSA_VALID` and equality to the appropriate trace column on all 256 inputs. This is a differential test of the concrete example.

## Run all four test suites together

With all four checkouts present, the following command builds every project, checks its tests and axiom policy, independently replays its theorem exports and runs the shared case. The default path uses Bash, Python 3.10+, Elan and the pinned Lean toolchain. Once Lean is installed it works offline.

```sh
python3 examples/pipeline/verify.py
```

On Linux x86-64 with CPython 3.13 use the following for the backend comparisons, RISC-V emulator, DuckDB and live model metadata. Choose a new directory for each saved run.

```sh
python3.13 examples/pipeline/verify.py --all --digits --hub --output /tmp/lean-standards-run
```

- `--all` builds isolated Python environments under `$XDG_CACHE_HOME/lean-portfolio/ai-standards` (default `~/.cache/lean-portfolio/ai-standards`). The first run downloads wheels and requires Python venv support. It prefers existing RISC-V binutils and QEMU. Otherwise it uses `ar`, GNU tar and xz to unpack [checksum-pinned Debian amd64 packages](runtime_env.py) in the cache. This fallback assumes a compatible Linux runtime with glibc 2.34+, libjansson4, zlib and libzstd. No root access is used. Pass `--cache DIR` to change the location.
- `--hub` separately enables the [Qwen2.5-7B-Instruct metadata check](https://github.com/shencebebetterme/lean-safetensors/blob/main/docs/hub.md). It records the index, four prefixes and headers plus the reported file sizes in `qwen.headers.json`, checks the recording digest and recomputes the range of embedding row 42 offline. No weights are requested. On a later run, replace `--hub` with `--hub-capture /path/to/qwen.headers.json` to repeat both checks without contacting the Hub.
- Either Hub option also verifies a [concrete shard certificate](https://github.com/shencebebetterme/lean-safetensors/blob/main/docs/certificates.md) with Lean and Nanoda. See `qwen/Checkpoint.lean` for the 339 bindings and `qwen/QwenRows.lean` for ownership and minimality over all 152,064 embedding rows.
- `--digits` requires `--all`. It downloads the checksum-pinned [UCI archive](https://doi.org/10.24432/C50P49), or uses a local ZIP with `--archive FILE`. It trains the classifier, checks its graphs, replays the labeled score certificate and checks the same run across the four projects. Models, reports and replayable evidence are retained under `digits/` when `--output` is set. Without `--digits`, `--all` replays the checked-in cohort proof offline using Lean and Nanoda.
- `--output DIR` retains per-step logs, source revisions and the fixture under `trace/`. With `--all` it also writes the [ArgMax graphs and 191 changed decisions](../argmax/README.md) under `argmax/`. The completion report is written only after all requested steps pass. Existing output directories are never overwritten.

### Review a saved backend run

With `--all --output DIR` the [export step](exports.py) keeps the following additional cases.
They use synthetic inputs and require no model download.

| Output under DIR | What to check |
| --- | --- |
| `tables/float/rows.csv` and `Proof.lean` | The observed float32 path with scales 0.1 and 16 returns 0 at −80 and 80. The exact stored ratio would give −1 and 1. The fitted TOSA model agrees with all 256 observed entries. |
| `tables/conflict/report.json` | With scales 0.1 and 1, two observed entries rule out every legal single RESCALE at the fixed zero points. |
| `tables/disagree/report.json` | The pinned reference evaluator and CPU runtime disagree at 64 inputs on an extreme scale. The tool withholds the target and issues no certificate. See [the measurement boundary](../../docs/Measured.md). |
| `rewrites/convolution/` and `rewrites/reduction/` | Compare the actual `before.mlir`, `after.mlir` and `Checked.lean` side by side. The first eliminates three transposes and the second passes 512 local sums to a merge tree. These are logical graph sizes. |
| `dictionary/stale.json` and `dictionary/report.json` | A dictionary replacement changes the interpretation of identical indices. Reusing the first dictionary changes rows 4, 5 and 6 of the eight-row slice. The remapped IPC and decoded Parquet columns both pass. |
| `dictionary/{stale,remapped,decoded}-proof/Proof.lean` | Three physical buffer certificates establish those exact differences or their absence. The CLI, Lean kernel, leanchecker and Nanoda recheck each result. |

Replay an individual artifact from a sibling checkout after building it.

```sh
run=/tmp/lean-standards-run
lake env lean "$run/tables/float/Proof.lean"
(cd ../lean-stablehlo && lake env lean "$run/rewrites/convolution/Checked.lean")
(cd ../lean-apache-arrow && lake env lean "$run/dictionary/stale-proof/Proof.lean")
# Expected exit 1 on the stale dictionary, with the first three differing indices
../lean-apache-arrow/.lake/build/bin/arrow-slice --diff-limit 3 --trace < "$run/dictionary/stale.json"
```

With `--digits`, inspect `digits/pipeline/direct-proof/Proof.lean` and
`digits/pipeline/corrected-proof/Proof.lean` for the 1,797 prediction rows.
The [model-to-column proof](PredictionAudit.lean) checks that the two
comparisons use the same source and that every position agrees with its
model computation. A [negative control](check_alignment.py) swaps two
predictions in all three columns. The full list of differences stays
unchanged. The proof catches the broken correspondence to the test inputs.
See the [experiment](../digits/README.md#matching-the-saved-columns-to-the-model).
