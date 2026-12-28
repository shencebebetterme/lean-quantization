# Trace a changed int8 result back to its checkpoint byte

Output coordinate **[7, 13]** reads file byte **259** (zero-based). Its signed value is −3. The reference returns −2, a direct TOSA rescale returns −1 and the repaired vector path returns −2. This example checks that chain at every coordinate and proves a general statement about the transformation.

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
