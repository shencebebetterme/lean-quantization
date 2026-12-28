#!/usr/bin/env python3
"""Compare three executable RVV rescale paths with Lean and exact rational arithmetic."""
import csv
from fractions import Fraction
import io
import json
from math import floor
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
QAUDIT = HERE.parents[1] / ".lake/build/bin/qaudit"
# (scale32 multiplier, shift, input zero point, output zero point)
CASES = (
    (1 << 30, 31, 0, 0),             # x/2, 64 observable differences
    (1 << 30, 31, 0, 127),           # upper saturation hides some ties
    (1 << 30, 31, 0, -128),          # lower saturation hides others
    (3 << 29, 31, -5, 9),            # 3/4
    (7 << 28, 31, 121, 100),         # 7/8, negative products
    (1 << 30, 30, 35, -38),          # exact scale one
    (1 << 30, 38, -1, 127),          # identical output bytes, different vxsat
    ((1 << 31) - 1, 9, -128, 127),   # narrow through several widths
    ((1 << 31) - 1, 62, 127, -1),    # largest legal shift
)
VLENS = (128, 256, 512)
# A legal alternative to retaining the old contents of agnostic lanes.
FILL_ONES = ",rvv_ma_all_1s=true,rvv_ta_all_1s=true"
CONFIGS = ("", FILL_ONES)
INPUTS = range(-128, 128)
COLUMNS = ("x", "onnx", "tosa", "corrected", "rvv_rne", "rvv_rnu")
OUTPUTS = ("rvv_rne", "rvv_rnu", "corrected")


def run(args, cwd=None):
    return subprocess.run(args, cwd=cwd, check=True, stdout=subprocess.PIPE,
                          timeout=30).stdout


def reference(params):
    m, shift, iz, oz = params
    table, saturated = [], [False] * 3
    for x in INPUTS:
        f = Fraction((x - iz) * m, 1 << shift)
        rne = round(f) + oz
        rnu = floor(f + Fraction(1, 2)) + oz
        for j, y in enumerate((rne, rnu, rne)):
            saturated[j] |= not -128 <= y <= 127
        even, up = (max(-128, min(127, y)) for y in (rne, rnu))
        table.append((x, even, up, even, even, up))
    return table, saturated


def lean_table(params):
    raw = run([QAUDIT, "rows", *map(str, params)]).decode()
    reader = csv.reader(io.StringIO(raw))
    if tuple(next(reader, [])) != COLUMNS:
        raise ValueError("Unexpected qaudit CSV header")
    rows = [tuple(map(int, row)) for row in reader]
    expected, flags = reference(params)
    if len(rows) != len(expected):
        raise ValueError(f"Expected 256 rows for {params}, got {len(rows)}")
    for got, want in zip(rows, expected):
        if got != want:
            raise ValueError(f"Lean vs rational reference for {params}: {got} != {want}")
    audit = subprocess.run([QAUDIT, "check-rvv", *map(str, params)],
                           capture_output=True, text=True, timeout=30)
    if audit.returncode not in (0, 1):
        raise ValueError(f"check-rvv failed for {params}: {audit.stderr}")
    sweep = json.loads(audit.stdout)["vxsat_after_sweep"]
    if [sweep[k] for k in ("rne", "rnu", "repaired")] != flags:
        raise ValueError(f"Unexpected Lean saturation flags for {params}: {sweep}")
    return rows, flags


def assemble(tmp, params, source=HERE / "rescale.s", inputs=INPUTS):
    (tmp / "case.bin").write_bytes(struct.pack(f"<4q{len(inputs)}b", *params, *inputs))
    count = [] if len(inputs) == 256 else ["--defsym", f"COUNT={len(inputs)}"]
    run(["riscv64-linux-gnu-as", "-march=rv64gcv", "-mabi=lp64d", *count,
         source, "-o", "test.o"], cwd=tmp)
    run(["riscv64-linux-gnu-ld", "-static", "test.o", "-o", "probe"], cwd=tmp)


def compare(raw, rows, flags, case):
    if len(raw) != 257 * len(OUTPUTS):
        raise ValueError(f"Wrong reply length for {case}: {len(raw)}")
    for j, name in enumerate(OUTPUTS):
        flag, *actual = struct.unpack_from("<B256b", raw, j * 257)
        for row, got in zip(rows, actual):
            want = row[COLUMNS.index(name)]
            if got != want:
                raise ValueError(f"{case} {name} x={row[0]}: QEMU {got}, Lean {want}")
        if flag != flags[j]:
            raise ValueError(f"{case} {name}: vxsat={flag}, expected {int(flags[j])}")


def half_offsets(tmp, qemu):
    """The complete sweep sets vxsat on all paths. Isolate the flag witness."""
    cpu = f"rv64,v=true,vlen=128,elen=64,vext_spec=v1.0{FILL_ONES}"
    # input zero, output zero, singleton x, expected flags (RNE, RNU, repair)
    profiles = [(127, -128, 124, (1, 1, 1)), (127, -127, 124, (1, 0, 1)),
                *[(iz, 127, iz+1, (0, 1, 0)) for iz in (-128, -127, -126)]]
    for iz, oz, x, events in profiles:
        params = (1 << 30, 31, iz, oz)
        rows, flags = lean_table(params)
        if not all(flags) or any(row[1] != row[2] for row in rows):
            raise ValueError(f"Expected identical bytes and set sticky flags at {iz}, {oz}")
        assemble(tmp, params)
        compare(run([qemu, "-cpu", cpu, "./probe"], cwd=tmp), rows, flags, params)
        probe = subprocess.run([QAUDIT, "probes", *map(str, params)], timeout=30, capture_output=True)
        result = json.loads(probe.stdout)
        changed = events[0] != events[1]
        actual = result["rvv_witness"]
        if (probe.returncode != int(changed) or not result["byte_equivalent"] or
                result["equivalent"] != (not changed) or (actual is not None) != changed or
                (changed and (actual["x"], actual["rne_saturated"], actual["rnu_saturated"])
                 != (x, *events[:2]))):
            raise ValueError(f"Unexpected probe verdict at {iz}, {oz}")
        assemble(tmp, params, inputs=[x])
        one = run([qemu, "-cpu", cpu, "./probe"], cwd=tmp)
        if one != b"".join(struct.pack("<Bb", bit, rows[x+128][1]) for bit in events):
            raise ValueError(f"Singleton vxsat or byte mismatch at {iz}, {oz}")
        print(f"Half offsets {iz:4},{oz:4}  sweep 1/1/1  input {x:4}  flags "
              + "/".join(map(str, events)))


def negative_control(tmp, qemu):
    """Show that the strict run is sensitive to the mask policy."""
    src = (HERE / "rescale.s").read_text()
    policy = "e64, m8, ta, mu"
    if src.count(policy) != 1:
        raise ValueError("expected one mask-undisturbed 64-bit stage")
    broken = tmp / "agnostic.s"
    broken.write_text(src.replace(policy, "e64, m8, ta, ma"))
    assemble(tmp, CASES[0], broken)
    cpu = f"rv64,v=true,vlen=128,elen=64,vext_spec=v1.0{FILL_ONES}"
    raw = run([qemu, "-cpu", cpu, "./probe"], cwd=tmp)
    # x = 0 is in the body but is masked off for the decrement. Filling that
    # element with ones changes the subsequent unmasked output to -1.
    if len(raw) != 3 * 257:
        raise ValueError("wrong negative-control reply length")
    start = OUTPUTS.index("corrected") * 257
    flag, *actual = struct.unpack_from("<B256b", raw, start)
    expected = [round(x / 2) if x % 4 == 1 else -1 for x in INPUTS]
    wrong = sum(out != round(x / 2) for x, out in zip(INPUTS, actual))
    if flag or actual != expected or wrong != 191:
        raise ValueError("mask-agnostic negative control failed to expose clobbered lanes")
    print(f"Negative control: mu to ma changes {wrong} of 256 bytes, including x=0 from 0 to -1")


def main():
    qemu = shutil.which("qemu-riscv64") or shutil.which("qemu-riscv64-static")
    if not qemu or not all(shutil.which("riscv64-linux-gnu-" + t) for t in ("as", "ld")):
        raise SystemExit("Install qemu-user and binutils-riscv64-linux-gnu first.")
    if not QAUDIT.is_file():
        raise SystemExit("Run lake build qaudit first.")
    print(run([qemu, "--version"]).decode().splitlines()[0])
    with tempfile.TemporaryDirectory() as workspace:
        tmp = Path(workspace)
        for params in CASES:
            rows, flags = lean_table(params)
            assemble(tmp, params)
            for vlen in VLENS:
                cpu = f"rv64,v=true,vlen={vlen},elen=64,vext_spec=v1.0"
                for flags_mode in CONFIGS:
                    raw = run([qemu, "-cpu", cpu + flags_mode, "./probe"], cwd=tmp)
                    compare(raw, rows, flags, (params, vlen, flags_mode or "default"))
            delta = sum(r[1] != r[2] for r in rows)
            sticky = "/".join(str(int(flag)) for flag in flags)
            print(f"{params}  RNE vs RNU: {delta}/256, residual after correction: 0,"
                  f" vxsat (RNE/RNU/repaired): {sticky}")
        half_offsets(tmp, qemu)
        negative_control(tmp, qemu)
    runs = len(CASES) * len(VLENS) * len(OUTPUTS) * len(CONFIGS)
    print(f"PASS  {runs * len(INPUTS):,} lane results, {runs} sticky vxsat flags"
          " plus 5 half-scale sweeps and 5 isolated inputs")


if __name__ == "__main__":
    main()
