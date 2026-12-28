# Trace a changed int8 result back to its checkpoint byte

Output coordinate **[7, 13]** reads file byte **259** (zero-based). Its signed value is −3. The reference returns −2, a direct TOSA rescale returns −1 and the repaired vector path returns −2. This example checks that chain at every coordinate and proves a general statement about the transformation.

[Download the bilingual offline lab](showcase/README.md) to follow a selected byte through the four libraries and try the individual counterexamples.

[Try the same four projects on a labeled classifier](../digits/README.md) to check weight ranges, a JAX transpose fold, ONNX and TOSA decisions and the saved Parquet predictions. The cohort proof covers all 1,797 rows, including the 12 previously correct predictions lost under direct lowering.

## Run the four libraries together

Place this repository next to [lean-safetensors](https://github.com/shencebebetterme/lean-safetensors), [lean-arrow](https://github.com/shencebebetterme/lean-arrow) and [lean-stablehlo](https://github.com/shencebebetterme/lean-stablehlo). Access to each checkout is required. They share Lean 4.35.0. This optional example adds no cross-repository dependency to the main Lake package or CI.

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
  -r ../lean-arrow/requirements-pyarrow.txt \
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

- `--all` builds isolated Python environments under `$XDG_CACHE_HOME/lean-factory/ai-standards` (default `~/.cache/lean-factory/ai-standards`). The first run downloads wheels and requires Python venv support. It prefers existing RISC-V binutils and QEMU. Otherwise it uses `ar`, GNU tar and xz to unpack [checksum-pinned Debian amd64 packages](runtime_env.py) in the cache. This fallback assumes a compatible Linux runtime with glibc 2.34+, libjansson4, zlib and libzstd. No root access is used. Pass `--cache DIR` to change the location.
- `--hub` separately enables the [Qwen2.5-7B-Instruct metadata check](https://github.com/shencebebetterme/lean-safetensors/blob/main/docs/hub.md). No weights are requested. Omit the switch when offline.
- `--digits` requires `--all`. It downloads the checksum-pinned [UCI archive](https://doi.org/10.24432/C50P49), or uses a local ZIP with `--archive FILE`. It trains the classifier, checks its graphs, replays the labeled score certificate and checks the same run across the four projects. Models, reports and replayable evidence are retained under `digits/` when `--output` is set. Without `--digits`, `--all` replays the checked-in cohort proof offline using Lean and Nanoda.
- `--output DIR` retains per-step logs, source revisions and the fixture under `trace/`. With `--all` it also writes the [ArgMax graphs and 191 changed decisions](../argmax/README.md) under `argmax/`. The completion report is written only after all requested steps pass. Existing output directories are never overwritten.
