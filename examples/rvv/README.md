# Same bytes, different saturation flag

A compiler can preserve every int8 output and still change a status register. Try an exact scale ratio of 1/256 with signed input zero point −1 and output zero point 127.

```sh
lake build qaudit
.lake/build/bin/qaudit check     1073741824 38 -1 127   # exits 0
.lake/build/bin/qaudit check-rvv 1073741824 38 -1 127   # exits 1
```

The first command checks ONNX/TOSA **values**. The second checks whether the modeled RVV RNE and RNU paths are interchangeable on **every** active input list with either incoming saturation flag. It compares each singleton starting with a clear flag. The [Lean proof](../../Quantization/RvvPipeline.lean) shows why this finite check suffices. Both commands exit 2 on invalid arguments.

| Input | Exact scaled value | After RNE + 127 | After RNU + 127 | Bytes | Saturation events |
|---|---:|---:|---:|---|---|
| −128 through 126 | −127/256 through 127/256 | 127 | 127 | 127 and 127 | neither |
| 127 | 128/256 | 127 | 128 | 127 and 127 | RNU only |

The last lane ties at 0.5. RNU rounds it to 1. After adding 127 the final signed narrowing clips 128 back to 127 and sets `vxsat`. If the flag was already set, a run can mask the difference. Even a sweep starting from zero may mask it if some other lane saturates on both paths. Use `mismatch_inputs` in the report for the per-lane witnesses. The field `vxsat_after_sweep` describes just the complete −128…127 sweep starting from zero.

## Execute the RV64V probe

On Ubuntu 24.04 or Debian 12, from the repository root, run

```sh
sudo apt-get install binutils-riscv64-linux-gnu qemu-user
lake build qaudit
python3 examples/rvv/check.py
```

[check.py](check.py) builds [rescale.s](rescale.s) as a static RV64 Linux program with an embedded input table. A native RISC-V host, target libc and cross C compiler are unnecessary. The program executes three paths per parameter set and writes raw bytes to stdout. Python compares them against the Lean CLI and an independent exact rational calculation. Any mismatch fails the run.

| Probe dimension | Values |
|---|---|
| Vector length | 128, 256 and 512 bits |
| Legal profiles | 9 including shifts 9 and 62, both clipping endpoints, and the flag example |
| Paths | RNE, RNU, RNU with a masked decrement before narrowing |
| Observations | 20,736 signed results and 81 sticky flags |

The loop uses the actual `vl` and caps the requested length at 29 to exercise short tails at larger vector lengths. It sign-extends the byte, subtracts the input zero point, multiplies at SEW=64, and uses `vssra.vx` with the selected `vxrm`. In the third pass it detects a tie with an even lower neighbor using the product's low `s+1` bits. The masked addition subtracts one only there. After the output offset, three `vnclip.wi` instructions with shift zero narrow 64→32→16→8. Each pass clears `vxsat` once at the start. See the [RISC-V V specification](https://docs.riscv.org/reference/isa/unpriv/v-st-ext) for fixed-point rounding and narrowing.

## What the proofs cover

In [RvvPipeline.lean](../../Quantization/RvvPipeline.lean), `lane_eq` relates a fixed-width lane to exact integer arithmetic and `pack_eq` justifies staged narrowing. For a tie with even lower neighbor, write `y` for the lower neighbor plus the output offset. The two bytes differ precisely on −128 ≤ y < 127. When saturation is observable, `mismatch_with_flag` widens that interval to −129 ≤ y ≤ 127. The two endpoints contribute only flag differences.

`run_append` covers changing chunk boundaries. `repair_preserves_flag` proves equality for any finite list on the repaired path. `accept_iff` proves the flag-aware check and `flagCase_verdict` proves the two verdicts above.

The Lean model starts at active input lanes. Its claim includes result bytes and the sticky saturation flag. A caller remains responsible for restoring `vxrm` if required. Instruction decoding, loads, stores, mask scheduling, the assembler and QEMU are outside the proof. The probe supplies execution evidence for these cases. It gives no timing or silicon measurements.
