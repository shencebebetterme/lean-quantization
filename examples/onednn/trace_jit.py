"""Run *inside* GDB on Linux x86-64. Replay selected MiniLM and Qwen lanes.

The breakpoint locations describe specific oneDNN 3.15 kernels.
An unsupported layout must fail instead of silently substituting a simulator.
"""

import ctypes
from hashlib import sha256
import json
import struct

import gdb

with open("target.json") as f:
    target = json.load(f)


class Iovec(ctypes.Structure):
    _fields_ = [("base", ctypes.c_void_p), ("size", ctypes.c_size_t)]


libc = ctypes.CDLL(None, use_errno=True)


def register(expr):
    return int(gdb.parse_and_eval(expr))


def slot(reg):
    return target["column"] % (8 if reg.startswith("y") else 16)


def lane(reg):
    """Read this stopped child's XSAVE data using this host's CPUID offsets.

    GDB 10 on the test EPYC mislocated high ZMM lanes. PTRACE_GETREGSET with
    NT_X86_XSTATE returns the kernel's standard, uncompressed component layout.
    """
    buf = ctypes.create_string_buffer(65536)
    vec = Iovec(ctypes.addressof(buf), ctypes.sizeof(buf))
    if libc.ptrace(0x4204, gdb.selected_inferior().pid, 0x202, ctypes.byref(vec)) != 0:
        raise OSError(ctypes.get_errno(), "reading the stopped probe's XSAVE state")
    data = buf.raw[:vec.size]
    if len(data) < 576 or data[527] & 128:
        raise RuntimeError("expected a standard Linux XSAVE record")
    i, j = int(reg[3:]), slot(reg)
    # XMM0..15 live in the legacy area. Components 2,6 extend those to YMM
    # and ZMM. Component 7 holds all 64 bytes of each register ZMM16..31.
    if i >= 16:
        part, index = 7, 64*(i-16) + 4*j
    elif j >= 8:
        part, index = 6, 32*i + 4*(j-8)
    elif j >= 4:
        part, index = 2, 16*i + 4*(j-4)
    else:
        part, index = 1, 16*i + 4*j
    start, size = (160, 256) if part == 1 else target["offsets"][str(part)]
    if index + 4 > size or start + size > len(data):
        raise RuntimeError("XSAVE component outside the buffer")
    if not (data[512] & (1 << part)):
        return 0
    return int.from_bytes(data[start+index:start+index+4], "little", signed=True)


def step():
    gdb.execute("si", to_string=True)


def inspect_lane(kernel, digest, offset, ops, code):
    """Read the actual source operands, then single-step the live instruction."""
    dot = ops[0]
    dest, source, weights = dot.split()[1].split(",")
    a = lane(source).to_bytes(4, "little", signed=True)
    b = lane(weights).to_bytes(4, "little", signed=True)
    report = {
        "kernel": kernel, "sha256": digest, "offset": hex(offset), "lane": slot(source),
        "a_u8": list(a), "b_s8": [x - 256 if x >= 128 else x for x in b],
        "instructions": ops, "code": code,
    }
    acc = ops[-1].split()[1].split(",")[0]
    report["before"] = lane(acc)
    step()
    if dot.startswith("vpmaddubsw"):
        pair = lane(dest).to_bytes(4, "little", signed=True)
        report["words"] = [int.from_bytes(pair[i:i+2], "little", signed=True) for i in (0, 2)]
        step()
        report["widened"] = lane(dest)
        step()
    report["after"] = lane(acc)
    return report


def watch_store(report, base, handles, return_pc):
    """Follow Qwen's down projection to a particular exported i32 address.

    This trace is specific to the observed 26 x 4864 x 896 JIT kernels.
    Their final two-row tiles contain repeated byte patterns. Bind the
    selected lane to the caller's buffer and verify the entire returned matrix.
    """
    src, weights, dst, zero, _ = handles
    process = gdb.selected_inferior()

    def read(address, size):
        return bytes(process.read_memory(address, size))

    def i32(address):
        return int.from_bytes(read(address, 4), "little", signed=True)

    with open("input.bin", "rb") as f:
        m, k, n, z = struct.unpack("<4I", f.read(16))
        if (m, k, n, z) != (26, 4864, 896, i32(zero)):
            raise RuntimeError("wrong matmul shape or source zero point")
        if read(src, m*k) != f.read(m*k) or read(weights, k*n) != f.read(k*n):
            raise RuntimeError("oneDNN source or weight handle mismatch")
    offset = 4 * (25*n + 62)
    addr = dst + offset
    observed = dict(destination_byte_offset=offset, prior=i32(addr), changes=[])
    for bp in gdb.breakpoints():
        bp.delete()
    gdb.Breakpoint(f"*{return_pc:#x}", internal=True)
    gdb.Breakpoint(f"*(int*){addr:#x}", gdb.BP_WATCHPOINT, wp_class=gdb.WP_WRITE, internal=True)
    while True:
        gdb.execute("continue", to_string=True)
        pc = register("$pc")
        if pc == return_pc:
            break
        if not observed["changes"]:
            # x86 data breakpoints stop just after these seven-byte stores.
            avx = "words" in report
            want = ("vmovdqu YMMWORD PTR [rbx+r11*1+0x20],ymm0" if avx else
                    "vmovups ZMMWORD PTR [r14+0xec0],zmm24")
            vector = register("$rbx") + register("$r11") + 0x20 if avx else register("$r14") + 0xec0
            inst, = gdb.selected_frame().architecture().disassemble(pc-7, pc-1)
            if " ".join(inst["asm"].split()) != want or vector + 4*report["lane"] != addr:
                raise RuntimeError(f"store does not address the target lane: {inst}")
            observed.update(instruction=want, offset=hex(pc-7-base), code=list(read(pc-7, 7)))
        observed["changes"].append(i32(addr))
    if not observed["changes"] or observed["changes"][-1] != i32(addr):
        raise RuntimeError("missing writes to the output")
    observed["matrix_sha256"] = sha256(read(dst, m*n*4)).hexdigest()
    report["store"] = observed


def trace():
    gdb.execute("set disable-randomization off")
    gdb.execute("set disassembly-flavor intel")
    gdb.execute("start", to_string=True)
    name = ("dnnl::impl::cpu::jit_utils::register_jit_code"
            "(void const*, unsigned long, char const*, char const*)")
    hook = register(f"(void*)'{name}'")
    gdb.Breakpoint(f"*{hook:#x}", internal=True)
    execute = register("(void*)dnnl_primitive_execute")
    gdb.Breakpoint(f"*{execute:#x}", internal=True)
    handles = []
    memory = register("(void*)dnnl_memory_create_v2")
    if target["watch"]:
        gdb.Breakpoint(f"*{memory:#x}", internal=True)
    candidates = {}
    calls = 0
    return_pc = None
    a = int.from_bytes(bytes(target["a"]), "little", signed=True)
    b = int.from_bytes(bytes(v % 256 for v in target["b"]), "little", signed=True)
    while True:
        gdb.execute("continue", to_string=True)
        if not gdb.selected_inferior().pid:
            raise RuntimeError("instruction not reached")
        pc = register("$pc")
        if pc in candidates:
            if calls != 1:
                raise RuntimeError("expected the first, unmodified matmul")
            _, source, weights = candidates[pc][3][0].split()[1].split(",")
            if lane(source) != a or lane(weights) != b:
                continue
            result = inspect_lane(*candidates[pc])
            if target["watch"]:
                if return_pc is None:
                    raise RuntimeError("missing primitive return address")
                watch_store(result, pc - candidates[pc][2], handles, return_pc)
            return result
        if pc == memory:
            # SysV argument 5 of dnnl_memory_create_v2 is a list of handles.
            if register("$rcx") != 1:
                raise RuntimeError("expected a single memory handle")
            handles.append(register("*(unsigned long*)$r8"))
            continue
        if pc == execute:
            calls += 1
            if calls > 1:
                raise RuntimeError("no matching lane in the unmodified matmul")
            return_pc = register("*(unsigned long*)$rsp")
            continue
        if pc != hook:
            raise RuntimeError("unexpected debugger stop")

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
        for ordinal in target["dots"]:
            if ordinal >= len(dots):
                continue
            i = dots[ordinal]
            pos = asm[i]["addr"]
            ops = [" ".join(inst["asm"].split()) for inst in asm[i:i + (3 if avx2 else 1)]]
            _, source, weights = ops[0].split()[1].split(",")
            bp = gdb.Breakpoint(f"*{pos:#x}", internal=True)
            # A is broadcast. Use only its low dword as a fast filter, then
            # check both operands at the requested lane using the raw state.
            bp.condition = f"${source}.v{8 if avx2 else 16}_int32[0] == {a}"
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
