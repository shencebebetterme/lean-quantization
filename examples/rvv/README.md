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

## Two inputs suffice for an exact right shift

For a legal profile with `2^shift = 2 × h × multiplier` and integer `h > 0`,
the two nearest ties that round differently occur at `x = input_zp + h`
and `x = input_zp − 3h`. Their lower neighbours before bias are 0 and −2.
Further such ties in the same direction are farther from the input zero
point and move the output farther toward saturation. A candidate already
outside int8 or hidden by clipping rules out every farther tie on that side.

```sh
.lake/build/bin/qaudit probes 1073741824 31 127 -127  # exits 1, x=124
.lake/build/bin/qaudit probes 1073741824 31 127 -128  # exits 0
```

[`Probes.byte_accept` and `Probes.flag_accept`](../../Quantization/Probes.lean)
prove the same decisions as the two exhaustive checks. `probe_inputs` lists
the in-range test points. `byte_witness` and `rvv_witness` each contain
a distinguishing input when one exists. These witnesses need not be the
smallest. The exit status follows `check-rvv`. A ratio outside this family
returns 2. Use the exhaustive commands for arbitrary legal multipliers.

For `h = 1` (ratio 1/2), `half_bytes` and `half_flags` give a complete
classification of the 65,536 signed zero-point pairs. Only these five
preserve every output byte. The flags below are in RNE / RNU / repaired
order. Each run starts with `vxsat` clear.

| Input zero | Output zero | Flags after all 256 inputs | Isolated input | Output on all three paths at that input | Isolated flags |
|---:|---:|---|---:|---:|---|
| 127 | −128 | 1 / 1 / 1 | 124 | −128 | 1 / 1 / 1 |
| 127 | −127 | 1 / 1 / 1 | 124 | −128 | 1 / 0 / 1 |
| −128 | 127 | 1 / 1 / 1 | −127 | 127 | 0 / 1 / 0 |
| −127 | 127 | 1 / 1 / 1 | −126 | 127 | 0 / 1 / 0 |
| −126 | 127 | 1 / 1 / 1 | −125 | 127 | 0 / 1 / 0 |

Only the first pair also preserves the flag on every input list.
[The differential test](../../tests/probes.py) checks all pairs against
fraction arithmetic. The QEMU probe runs the five sweeps and five
singletons separately, with `COUNT=1` for the singleton assemblies.
These measurements are additional to the matrix below.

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
| Emulator choices | Default and explicit all-ones writes to agnostic mask and tail lanes |
| Main matrix | 41,472 signed results and 162 sticky flags, excluding the five offset pairs and negative control |

The loop uses the actual `vl` and caps the requested length at 29 to exercise short tails at larger vector lengths. It sign-extends the byte, subtracts the input zero point, multiplies at SEW=64, and uses `vssra.vx` with the selected `vxrm`. In the third pass it detects a tie with an even lower neighbor using the product's low `s+1` bits. The masked addition subtracts one only there. After the output offset, three `vnclip.wi` instructions with shift zero narrow 64→32→16→8. Each pass clears `vxsat` once at the start. See the [RISC-V V specification](https://docs.riscv.org/reference/isa/unpriv/v-st-ext) for fixed-point rounding and narrowing.

## Why one mask bit matters

In the corrected path `vadd.vi v16, v16, -1, v0.t` decrements only selected ties. The **next unmasked add reads every body element** of `v16`. At `e64, m8` this requires the mask-undisturbed policy `mu`. Under `ma`, the [RVV mask policy](https://github.com/riscvarchive/riscv-v-spec/blob/master/v-spec.adoc#sec-agnostic) allows each inactive element to be retained or filled with ones. An all-ones 64-bit word is −1. The tail can be agnostic because these operations use the same active length and never consume the tail.

This mistake is easy to miss when an emulator leaves agnostic elements untouched. The probe also sets `rvv_ma_all_1s=true,rvv_ta_all_1s=true`. It includes a negative control that assembles a temporary copy with only `mu` changed to `ma`. For the half-scale profile at VLEN 128 the forced-fill run then changes 191 of 256 corrected **lane values**. At input zero, the mask is false and −1 replaces the required zero. This count concerns a deliberately broken program and a particular emulator choice. The [ArgMax experiment](../argmax/README.md) counts a different phenomenon on a different domain.

[MaskPolicy.lean](../../Quantization/MaskPolicy.lean) proves more than this example. For **every legal profile**, input `x = input_zp` makes the product zero, disabling the decrement. A permitted all-ones write changes the wide result after bias from `output_zp` to `output_zp − 1`. At `output_zp = −128` only the saturation event changes. The theorem `policy_safe_iff` shows that guaranteeing both observations for every allowed body write in this sequence requires and suffices to use `mu`.

## What the proofs cover

In [RvvPipeline.lean](../../Quantization/RvvPipeline.lean), `lane_eq` relates a fixed-width lane to exact integer arithmetic and `pack_eq` justifies staged narrowing. For a tie with even lower neighbor, write `y` for the lower neighbor plus the output offset. The two bytes differ precisely on −128 ≤ y < 127. When saturation is observable, `mismatch_with_flag` widens that interval to −129 ≤ y ≤ 127. The two endpoints contribute only flag differences.

`run_append` covers changing chunk boundaries. `repair_preserves_flag` proves equality for any finite list on the repaired path. `accept_iff` proves the flag-aware check and `flagCase_verdict` proves the two verdicts above.

The Lean model starts at active input lanes. Its claim includes result bytes and the sticky saturation flag. A caller remains responsible for restoring `vxrm` if required. Instruction decoding, loads, stores, instruction scheduling, the assembler and QEMU are outside the proof. The probe supplies execution evidence for these cases. It gives no timing or silicon measurements.
