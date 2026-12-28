"""Optional Cortex-A76 emulation with a release AArch64 runtime and Debian user-space tools."""

from collections import Counter
from io import BytesIO
import json
from pathlib import Path
import re
import struct
import subprocess
import tarfile
from zipfile import ZipFile

from network import check, sha, verified


CPU = "cortex-a76"
TRIPLE = "aarch64-unknown-linux-gnu"
WHEEL = ("https://files.pythonhosted.org/packages/18/1e/dfdb4b4861a7dfc9cac463c7c3d87ffbb0bf174da88bf97617b844a2417c/"
         "iree_base_runtime-3.15.0-cp312-abi3-manylinux_2_27_aarch64.manylinux_2_28_aarch64.whl")
DEBIAN = "https://deb.debian.org/debian/pool/main/"
LIB = "./usr/aarch64-linux-gnu/lib/"
DEBS = [
    ("q/qemu/qemu-user-static_7.2+dfsg-7+deb12u18+b3_amd64.deb", 62603724,
     "c3e3ba2bd87f8c5b9a5da5ef21b5a3b82d7c63b89dd448d9ddaa4eabc5b6e402",
     {"./usr/bin/qemu-aarch64-static": "qemu-aarch64"}),
    ("c/cross-toolchain-base/libc6-arm64-cross_2.36-8cross1_all.deb", 1004648,
     "91936cbbee75771c360ed16513f6e734a25ca5517fe7c3e13dfd7835d7553186",
     {LIB + name: "lib/" + name for name in ("ld-linux-aarch64.so.1", "libc.so.6", "libdl.so.2",
                                             "libm.so.6", "libpthread.so.0")}),
    ("g/gcc-12-cross/libgcc-s1-arm64-cross_12.2.0-14cross1_all.deb", 34832,
     "af1e686fc6a416228222e7bfb68317dd2fa2685236301ae29141fc6108a66cac",
     {LIB + "libgcc_s.so.1": "lib/libgcc_s.so.1"}),
    ("g/gcc-12-cross/libstdc++6-arm64-cross_12.2.0-14cross1_all.deb", 513672,
     "9cba984b64d0cf11698978fc5e0fe93c7441d29b9f42f70f1c6c734cc9e2ea41",
     {LIB + "libstdc++.so.6.0.30": "lib/libstdc++.so.6"}),
]


def extract(root, package, members):
    """Read only explicitly named regular files from the verified Debian archive."""
    deb = root / "tool.deb"
    deb.write_bytes(package)
    compressed = subprocess.check_output(["ar", "p", deb, "data.tar.xz"])
    deb.unlink()
    pending = members.copy()
    with tarfile.open(fileobj=BytesIO(compressed), mode="r|xz") as archive:
        for entry in archive:
            if entry.name in pending:
                check(entry.isfile(), "expected regular archive member")
                (root / pending.pop(entry.name)).write_bytes(archive.extractfile(entry).read())
                if not pending:
                    return
    raise ValueError(f"missing entries {list(pending)}")


def install(root, cache, offline):
    """Temporary user-space runner. No package installation or binfmt registration."""
    (root / "lib").mkdir(parents=True)
    runtime = verified(cache, WHEEL, 16233414,
                       "199274a256fd52b46f44f91d2f41fcc588be4d8071f23ae630ff4cec64b8a308",
                       offline)
    with ZipFile(BytesIO(runtime)) as archive:
        (root / "iree-run-module").write_bytes(archive.read("iree/_runtime_libs/iree-run-module"))
    for filename, size, digest, members in DEBS:
        extract(root, verified(cache, DEBIAN + filename, size, digest, offline), members)
    for name in ("qemu-aarch64", "iree-run-module", "lib/ld-linux-aarch64.so.1"):
        (root / name).chmod(0o700)


def executable(blob):
    """Pick the sole executable PT_LOAD of the little-endian AArch64 shared object."""
    header = struct.unpack_from("<16sHHIQQQIHHHHHH", blob)
    check(header[0][:7] == b"\x7fELF\x02\x01\x01" and header[1:3] == (3, 183),
          "expected AArch64 ELF64 shared object")
    segments = []
    for i in range(header[10]):
        pos = header[5] + i * header[9]
        kind, flags, offset, base, _, size, _, _ = struct.unpack_from("<IIQQQQQQ", blob, pos)
        if kind == 1 and flags & 1:
            check(size > 0 and offset + size <= len(blob), "truncated executable segment")
            segments.append((base, blob[offset:offset+size]))
    segment, = segments
    return segment


def sites(trace, segment):
    """Exclude QEMU translations of the guest runtime, loader and shared libraries.

    Recover the relocation from a unique run of eight machine words in the
    VMFB code segment. Require every word observed in that range to match.
    Counts describe distinct translated addresses, never dynamic frequency.
    """
    base, code = segment
    pattern = r"^0x([0-9a-f]+):\s+([0-9a-f]{8})\s+(\S+)"
    words = {int(pc, 16): (int(word, 16), op)
             for pc, word, op in re.findall(pattern, trace, re.MULTILINE)}
    for pc, (_, op) in words.items():
        if op not in ("smlal", "smlal2") or not all(pc + j*4 in words for j in range(8)):
            continue
        key = struct.pack("<8I", *(words[pc + j*4][0] for j in range(8)))
        offset = code.find(key)
        if offset >= 0 and code.find(key, offset + 1) < 0 and (pc - offset - base) % 4096 == 0:
            start = pc - offset
            break
    else:
        raise ValueError("no unique AArch64 instruction sequence from this VMFB in QEMU")
    counts = Counter()
    for pc, (word, op) in words.items():
        offset = pc - start
        if 0 <= offset < len(code):
            check(code[offset:offset+4] == word.to_bytes(4, "little"),
                  "translated instruction differs from VMFB code")
            counts[op] += 1
    return {"translated_sites": counts.total(), "smlal": counts["smlal"], "smlal2": counts["smlal2"]}


class Guest:
    def __init__(self, root: Path, cache: Path, offline: bool):
        install(root, cache, offline)
        self.root = root
        self.report = {}
        self.command = [root / "qemu-aarch64", "-cpu", CPU, "-L", root,
                        "-U", "LD_LIBRARY_PATH", "-U", "LD_PRELOAD"]

    def invoke(self, module, args):
        with ZipFile(module) as archive:
            name, = [n for n in archive.namelist() if n.endswith(".so")]
            segment = executable(archive.read(name))
        trace = self.root / "translation.log"
        subprocess.run([*self.command, "-d", "in_asm", "-D", trace,
                        self.root / "iree-run-module", *args], check=True)
        result = sites(trace.read_text(encoding="utf-8"), segment)
        trace.unlink()
        digest = sha(segment[1])
        row = self.report.setdefault(module.parent.name, {"executable_sha256": digest, "traces": []})
        check(row["executable_sha256"] == digest, "guest executable changed")
        row["traces"].append(result)

    def finish(self, directory):
        check(len(self.report) == 10 and all(len(r["traces"]) == 2 for r in self.report.values()),
              "incomplete AArch64 run")
        report = {"target": TRIPLE, "cpu": CPU, "emulator": "QEMU 7.2.22",
                  "input_order": ["crop", "full"], "modules": self.report}
        (directory / "aarch64.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print("AArch64 Cortex-A76 under QEMU matched all 20 reference runs.", flush=True)
