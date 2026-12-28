"""Compile and execute the exhaustive first-layer probe without a dataset."""

import argparse
from hashlib import sha256
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import artifact
import catalog
import sparse_core
from corpus import check
from device import CACHE, version_check


SINGLE = "370cae16c2fb5f107fe50b5b052284a7bca589e9f90c08789ca2f06e2371ca53"


def source(name):
    if name == "sparse":
        return sparse_core.canonical()
    if name != "single":
        return artifact.canonical(name)
    # The first ten values of the integer program are exactly this control.
    prefix = artifact.canonical("integer").split(b"    %10 =", 1)[0]
    code = prefix.replace(b'"layer-18"', b'"layer-2"')
    code += b"    return %9 : tensor<1x112x112x32xi8>\n  }\n}\n\n"
    check(sha256(code).hexdigest() == SINGLE, "different single-round compiler input")
    return code


def delegate(args, raw, expected):
    """Optional LiteRT and serialized Arm reference control. Needs the original model."""
    import numpy as np
    import capture
    import sparse
    from lowering import arm
    from network import INPUT, RGB, invoke
    from stem import Partition, Runner
    version_check("ai-edge-litert", "numpy", "tosa-tools")
    capture.model_files(args.cache, args.offline)
    rt = Runner(args.cache)
    signed = np.frombuffer(raw, dtype=np.int8).reshape(RGB)
    rgb = (signed.astype(np.int16) + 128).astype(np.uint8)
    scores = invoke(rt.full, 0, rgb)
    check(invoke(rt.debug, 0, rgb).tobytes() == scores.tobytes(), "debug changed model scores")
    check(rt.debug.get_tensor(INPUT).tobytes() == raw, "wrong signed input")
    first = rt.debug.get_tensor(110)
    check(first.tobytes() == expected["mixed"], "different default delegate rounding")
    check(invoke(rt.tail, 110, first).tobytes() == scores.tobytes(), "wrong cut")
    pinned = artifact.read(artifact.ROOT / "matched.json")["tosa_sha256"]
    pinned["sparse"] = sparse_core.TOSA
    for name, target in expected.items():
        graph = (sparse.program(rt) if name == "sparse" else
                 Partition(name, rt.q, rt.table).serialize([rt.layer], taps=True))
        check(sha256(graph).hexdigest() == pinned[name], f"{name}: different TOSA")
        outputs, status = arm.run(graph, [signed])
        check(status == arm.GraphStatus.TOSA_VALID and len(outputs) == 1 and
              outputs[0].tobytes() == target, f"{name}: different Arm reference")
    print("Original LiteRT default cut and four Arm reference runs matched.")


def execute(module, launch, raw, output, expected):
    launch(module, ["--device=local-sync", f"--module={module}", "--function=main",
                    f"--input=1x224x224x3xi8=@{raw}", f"--output=@{output}"])
    check(output.read_bytes() == expected, f"different output in {output}")


def host(_, args):
    subprocess.run(["iree-run-module", *args], check=True)


def run(args):
    version_check("iree-base-compiler", "iree-base-runtime")
    _, raw, ref, alt = catalog.catalogue()
    expected = {"single": alt, "mixed": ref, "integer": ref, "sparse": ref}
    catalog.save(args.export, raw, ref, alt)
    if args.litert:
        delegate(args, raw, expected)
    feed = args.export / "input.bin"
    with TemporaryDirectory() as tmp:
        if args.aarch64:
            from aarch64 import Guest, compile_guest
            guest = Guest(Path(tmp) / "tools", args.cache / "aarch64", args.offline)
        for name, target in expected.items():
            directory = args.export / name
            directory.mkdir()
            mlir = directory / "model.mlir"
            mlir.write_bytes(source(name))
            module = directory / "model.vmfb"
            subprocess.run(["iree-compile", "--mlir-disable-threading", "--iree-input-type=tosa",
                            "--iree-hal-target-backends=llvm-cpu",
                            "--iree-llvmcpu-target-cpu=generic", mlir, "-o", module], check=True)
            execute(module, host, feed, directory / "host.bin", target)
            if args.aarch64:
                module, launch = compile_guest(directory, guest)
                execute(module, launch, feed, directory / "aarch64.bin", target)
                record = guest.report[name]
                if name == "sparse":
                    target_digest = sparse_core.GUEST
                else:
                    pinned = artifact.read(artifact.ROOT.parent / "aarch64.json")["modules"][name]
                    target_digest = pinned["executable_sha256"]
                check(record["executable_sha256"] == target_digest and len(record["traces"]) == 1,
                      f"{name}: guest code differs from regression run")
            host_size = (directory / "model.vmfb").stat().st_size
            print(f"{name} VMFB has {host_size:,} bytes on x86-64.")
            if args.aarch64:
                print(f"{name} VMFB has {module.stat().st_size:,} bytes on AArch64.")
            print(f"{name} matched all {len(target):,} bytes on "
                  f"{'x86-64 and emulated AArch64' if args.aarch64 else 'x86-64'}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--litert", action="store_true", help="also load Coral for LiteRT/Arm")
    parser.add_argument("--aarch64", action="store_true", help="also execute Cortex-A76 code in QEMU")
    parser.add_argument("--export", type=Path, required=True, help="new directory for all files")
    args = parser.parse_args()
    if args.export.exists():
        parser.error("--export needs a fresh directory")
    run(args)


if __name__ == "__main__":
    main()
