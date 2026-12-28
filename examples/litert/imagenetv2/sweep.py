"""Exercise every accumulator in the actual filter bounds through compiled rescale graphs."""

import argparse
from hashlib import sha256
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

import artifact
from audit import write
from corpus import check
from device import CACHE, version_check
from run_catalog import source


MODES = ("single", "mixed", "integer", "sparse")
SHAPE = (1, 112, 112, 32)
PIXELS = 112 * 112
REPORT = artifact.ROOT / "sweep.json"


def fragment(name):
    """Replace only the conv2d result with an int32 argument. Retain the rescale suffix."""
    lines = source(name).decode("ascii").splitlines(keepends=True)
    check(lines[7].startswith("    %5 = tosa.conv2d ") and
          all(lines[2+i].startswith(f"    %{i} = tosa.const ") for i in range(5)),
          "unexpected producer numbering")
    lines[1] = lines[1].replace("tensor<1x224x224x3xi8>", "tensor<1x112x112x32xi32>")
    tail = re.sub(r"%5\b", "%arg0", "".join(lines[8:]))
    check("%arg0" in tail and not re.search(r"%[1-5]\b", tail), "unexpected rescale edges")
    return ("".join(lines[:3]) + tail).encode("ascii")


def build(name, root, guest):
    from iree.runtime import load_vm_flatbuffer_file
    root.mkdir()
    mlir, module = root / "model.mlir", root / "model.vmfb"
    mlir.write_bytes(fragment(name))
    subprocess.run(["iree-compile", "--mlir-disable-threading", "--iree-input-type=tosa",
                    "--iree-hal-target-backends=llvm-cpu", "--iree-llvmcpu-target-cpu=generic",
                    mlir, "-o", module], check=True)
    host = load_vm_flatbuffer_file(str(module), driver="local-sync")
    if not guest:
        return host, None
    from aarch64 import compile_guest
    subprocess.run(["tosa-opt", "--tosa-validate=strict-op-spec-alignment validate-function-signature",
                    mlir, "-o", root / "checked.mlir"], check=True)
    binary = root / "model.tosa"
    subprocess.run(["tosa-translate", "--serialize", mlir, "-o", binary], check=True)
    compile_guest(root, guest)
    return host, binary.read_bytes()


def test_arm(inputs, expected, binary, root, guest):
    import numpy as np
    from tosa_tools import tosa_reference_model as arm
    values, status = arm.run(binary, [inputs])
    check(status == arm.GraphStatus.TOSA_VALID and len(values) == 1, "Arm rejected the suffix")
    np.testing.assert_array_equal(values[0], expected, strict=True, err_msg="Arm TOSA")
    # No convolution remains. Guest.invoke's MAC-site check belongs to
    # the original panel. These invocations compare only the output bytes.
    feed, out = root / "input.bin", root / "aarch64.bin"
    feed.write_bytes(inputs.tobytes())
    subprocess.run([*guest.command, guest.root / "iree-run-module", "--device=local-sync",
                    f"--module={root / 'aarch64.vmfb'}", "--function=main",
                    f"--input=1x112x112x32xi32=@{feed}", f"--output=@{out}"], check=True)
    check(out.read_bytes() == expected.tobytes(), "different emulated Cortex-A76 output")
    feed.unlink()
    out.unlink()


def vectors():
    import numpy as np
    _, rows, _ = artifact.inputs()
    scales = np.asarray(artifact.read(artifact.ROOT / "channels.json"), dtype=np.int64)
    bits, _, _, m, s, lo, hi = scales.T
    q = bits.astype(np.uint32).view(np.float32)
    n = int(np.max(hi - lo + 1))
    for start in range(0, n, PIXELS):
        raw = lo + np.arange(start, start + PIXELS, dtype=np.int64)[:, None]
        active = raw <= hi
        x = np.minimum(raw, hi)
        candidate = (x * m + (1 << (s - 1))) >> s
        single = np.clip(candidate - 128, -128, 127).astype(np.int8)
        rounded = np.rint(x.astype(np.float32) * q).astype(np.int32)
        mixed = np.clip(rounded - 128, -128, 127).astype(np.int8)
        # Also check the hardware conversions against exact integer boundaries.
        for i, thresholds in enumerate(rows):
            ranks = np.searchsorted(thresholds, x[:, i], side="right") - 129
            check(np.array_equal(ranks, mixed[:, i]), f"binary32 discrepancy on channel {i}")
        yield active, x.astype(np.int32).reshape(SHAPE), single.reshape(SHAPE), mixed.reshape(SHAPE)


def attainable():
    """Count sums of signed 27-tap patches, including any holes near the endpoints."""
    params, _, _ = artifact.inputs()
    for w, _, *_ in params:
        # Relative to the lowest sum, one tap adds |weight| times a byte in 0..255.
        # Each of its eight bits may be set independently. Bits in mask index sums.
        mask = 1
        for weight in w:
            for bit in range(8):
                mask |= mask << (abs(weight) << bit)
        yield mask.bit_count()


def measure(directory, guest):
    import numpy as np
    programs = {name: build(name, directory / name, guest) for name in MODES}
    digests = {name: sha256() for name in MODES}
    feed_hash = sha256()
    coverage = np.zeros(32, dtype=np.int64)
    changes = []
    for batches, (active, x, single, mixed) in enumerate(vectors(), 1):
        coverage += active.sum(0)
        feed_hash.update(x.reshape(-1, 32)[active].tobytes())
        for name, (host, binary) in programs.items():
            expected = single if name == "single" else mixed
            output = host.main(x).to_host()
            np.testing.assert_array_equal(output, expected, strict=True, err_msg=f"x86-64 {name}")
            if guest:
                test_arm(x, expected, binary, directory / name, guest)
            digests[name].update(output.reshape(-1, 32)[active].tobytes())
        hits = active & (single != mixed).reshape(-1, 32)
        for k, c in zip(*np.where(hits), strict=True):
            changes.append([int(c), int(x.reshape(-1, 32)[k, c]), int(mixed.reshape(-1, 32)[k, c]),
                            int(single.reshape(-1, 32)[k, c])])
        if batches % 10 == 0:
            print(f"Compared {batches} tensors.", flush=True)
    bounds = artifact.read(artifact.ROOT / "channels.json")
    check(coverage.tolist() == [h-l+1 for *_, l, h in bounds], "incomplete accumulator coverage")
    cases = artifact.read(artifact.ROOT / "catalog.json")["cases"]
    check(sorted(changes) == [[r["coordinate"][2], r["accumulator"], r["mixed"], r["single"]]
                              for r in cases], "exceptions do not match the reachable list")
    return {
        "coverage": coverage.tolist(), "distinct": int(coverage.sum()), "batches": batches,
        "attainable": list(attainable()),
        "with_padding": batches * PIXELS * 32, "input_sha256": feed_hash.hexdigest(),
        "mlir_sha256": {name: sha256(fragment(name)).hexdigest() for name in MODES},
        "output_sha256": {name: h.hexdigest() for name, h in digests.items()},
        "changes": sorted(changes),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", action="store_true", help="also run Arm TOSA and AArch64 under QEMU")
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--export", type=Path, required=True, help="fresh local directory")
    args = parser.parse_args()
    if args.export.exists():
        parser.error("use a new --export directory")
    version_check("iree-base-compiler", "iree-base-runtime", "numpy")
    args.export.mkdir(parents=True)
    with TemporaryDirectory() as tmp:
        guest = None
        if args.arm:
            from aarch64 import Guest
            version_check("tosa-tools")
            guest = Guest(Path(tmp) / "tools", args.cache / "aarch64", args.offline)
        report = measure(args.export, guest)
    write(args.export / "sweep.json", report)
    check(report == artifact.read(REPORT), "sweep differs from pinned coverage or outputs")
    print(f"Verified {report['distinct']:,} distinct channel/accumulator pairs, "
          f"{len(report['changes'])} exceptions.")


if __name__ == "__main__":
    main()
