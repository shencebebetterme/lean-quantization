"""Run *inside* GDB on Linux x86-64. Replay the first MiniLM Q projection.

The breakpoint locations describe oneDNN 3.15's specific 1024x384x384 kernels.
An unsupported layout must fail instead of silently substituting a simulator.
"""

from hashlib import sha256
import json

import gdb


def register(expr):
    return int(gdb.parse_and_eval(expr))


def lane(reg):
    return f"${reg}.v{8 if reg.startswith('y') else 16}_int32[1]"


def step():
    gdb.execute("si", to_string=True)


def inspect_lane(kernel, digest, offset, ops, code):
    """Read the actual source operands, then single-step the live instruction."""
    dot = ops[0]
    dest, source, weights = dot.split()[1].split(",")
    a = register(lane(source)).to_bytes(4, "little", signed=True)
    b = register(lane(weights)).to_bytes(4, "little", signed=True)
    report = {
        "kernel": kernel, "sha256": digest, "offset": hex(offset), "lane": 1,
        "a_u8": list(a), "b_s8": [x - 256 if x >= 128 else x for x in b],
        "instructions": ops, "code": code,
    }
    acc = ops[-1].split()[1].split(",")[0]
    report["before"] = register(lane(acc))
    step()
    if dot.startswith("vpmaddubsw"):
        report["words"] = [register(f"${dest}.v16_int16[{i}]") for i in (2, 3)]
        step()
        report["widened"] = register(lane(dest))
        step()
    report["after"] = register(lane(acc))
    return report


def trace():
    gdb.execute("set disable-randomization off")
    gdb.execute("set disassembly-flavor intel")
    gdb.execute("start", to_string=True)
    name = ("dnnl::impl::cpu::jit_utils::register_jit_code"
            "(void const*, unsigned long, char const*, char const*)")
    hook = register(f"(void*)'{name}'")
    gdb.Breakpoint(f"*{hook:#x}", internal=True)
    gdb.Breakpoint("dnnl_primitive_execute", internal=True)
    candidates = {}
    calls = 0
    while True:
        gdb.execute("continue", to_string=True)
        if not gdb.selected_inferior().pid:
            raise RuntimeError("instruction not reached")
        pc = register("$pc")
        if pc in candidates:
            if calls != 1:
                raise RuntimeError("expected the first, unmodified matmul")
            return inspect_lane(*candidates[pc])
        if pc != hook:
            calls += 1
            if calls > 1:
                raise RuntimeError("no matching lane in the unmodified matmul")
            continue

        # SysV AMD64 ABI arguments of the exported register_jit_code function.
        code, length = register("$rdi"), register("$rsi")
        kernel = gdb.parse_and_eval("(char*)$rdx").string()
        avx2 = kernel == "jit_avx2_gemm_s8u8s32_kern_t"
        if not avx2 and kernel != "jit_brgemm_kernel_t":
            continue
        # Capture bytes before any breakpoint is installed in this kernel.
        image = bytes(gdb.selected_inferior().read_memory(code, length))
        digest = sha256(image).hexdigest()
        asm = gdb.selected_frame().architecture().disassemble(code, code + length - 1)
        mnemonic = "vpmaddubsw" if avx2 else "vpdpbusd"
        dots = [i for i, inst in enumerate(asm) if inst["asm"].startswith(mnemonic)]
        # AVX2 has three prefetch stages with 32 dots each. In the VNNI
        # microkernel take row 4, block 1 of four. CLS rows repeat every 64
        # rows. Match the four packed source and weight bytes in either case.
        for i in (dots[:96:32] if avx2 else dots[17:18]):
            pos = asm[i]["addr"]
            ops = [" ".join(inst["asm"].split()) for inst in asm[i:i + (3 if avx2 else 1)]]
            _, source, weights = ops[0].split()[1].split(",")
            a = int.from_bytes(bytes([134, 132, 136, 255]), "little", signed=True)
            b = int.from_bytes(bytes([225, 17, 230, 129]), "little", signed=True)
            bp = gdb.Breakpoint(f"*{pos:#x}", internal=True)
            bp.condition = f"{lane(source)} == {a} && {lane(weights)} == {b}"
            offset = pos - code
            size = sum(inst["length"] for inst in asm[i:i + len(ops)])
            candidates[pos] = kernel, digest, offset, ops, list(image[offset:offset + size])


result = trace()
for bp in gdb.breakpoints():
    bp.delete()
gdb.execute("continue", to_string=True)
if register("$_exitcode") != 0:
    raise RuntimeError("runner did not exit successfully")
with open("trace.json", "w") as f:
    json.dump(result, f)
