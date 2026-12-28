#!/usr/bin/env python3
"""Compare oneDNN CPU JIT paths on a deterministic fixture or real activations."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory
from typing import NamedTuple

import numpy as np

from reference import MODEL_SHA, domain_counts, oracle, pair_starts, projections

HERE = Path(__file__).resolve().parent
DEFAULT_RUNNER = HERE.parents[1] / ".work/onednn-3.15/matmul"
CAPS = {"avx2": "AVX2", "vnni": "AVX512_CORE_VNNI", "native": None}
Q_SHA = "6321e5600bfd156678d771459c82d5bbea17a0227cf75fd06ce63e79d8ffdc48"
PREFILL_SHA = "981a5b95bbe47b464f41d64849388d66358043196ba889ba7ef4555e9f6c64a1"
DECODE_SHA = "1713296f2341923768ca0f641a0c72ded266a19c0193d8dec3b16a543c99be2d"
DOWN_SHA = "70246d2fe7078c291e1da3f89a9d01e023d1b4bfdc93eff0a163b739b3b99332"
DOTS = ["vpmaddubsw", "vpmaddwd", "vpaddd"]
LAYOUTS = {
    "boundary": [(1, k, k - 1) for k in
                 (2, 254, 256, 258, 260, 262, 510, 512, 514, 516, 764, 766, 768, 770)],
    "minilm": [(1024, 384, 384), (1024, 384, 1536), (1024, 1536, 384)],
    "qwen": [(m, k, n) for m in (1, 26, 29, 64, 128) for k in (896, 4864)
             for n in (128, 896, 4864)],
}


class Target(NamedTuple):
    row: int
    column: int
    k: int  # first of the four source bytes
    avx_start: int  # K index where this accumulator was reset
    vnni_start: int
    avx_dots: tuple[int, ...]  # instruction ordinals in the disassembled microkernel
    vnni_dot: int


# AVX2 has three prefetch stages. The two Qwen witnesses are in its second
# 384-byte reduction tile. The VNNI accumulator can cover a different span.
TARGETS = {
    Q_SHA: Target(0, 17, 96, 0, 0, (0, 32, 64), 17),
    PREFILL_SHA: Target(1, 459, 684, 384, 512, (27, 59, 91), 76),
    DECODE_SHA: Target(0, 93, 424, 384, 0, (209, 217, 225), 9),
    DOWN_SHA: Target(25, 62, 2244, 1920, 2048, (143, 159, 175), 111),
}


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def inspect_dispatch(log, work, mode, unsafe, shape, calls=5):
    """Check the primitive that ran, then inspect the generated dot kernel."""
    tag, = (s for s in log.splitlines() if s.startswith("probe "))
    _, version, cpu, impl, count = tag.split()
    require(int(count) == unsafe, "unsafe count disagrees with corner extrema")
    require(version == "3.15.0", f"unexpected oneDNN version {version}")
    if mode == "avx2":
        require(cpu == "cpu_isa_avx2" and impl == "gemm:jit", f"unexpected AVX2 path: {tag}")
    else:
        if mode == "vnni":
            require(cpu == "cpu_isa_avx512_core_vnni", f"VNNI cap unavailable: {tag}")
        # AMX and other kernels can also emit VNNI code for remainder tiles.
        require("vnni" in impl, f"expected a VNNI matmul, got {impl}. "
                "Use --isa avx2 vnni on an AMX host.")
    runs = [line for line in log.splitlines() if ",primitive,exec,cpu,matmul," in line]
    m, k, n = shape
    fields = [f",matmul,{impl},", f",{m}x{k}:{k}x{n},", "src:u8::blocked:ab", "wei:s8::blocked:ab",
              "dst:s32::blocked:ab", "attr-scratchpad:user", "attr-zero-points:src0:0:s32"]
    require(len(runs) == calls and all(all(x in r for x in fields) for r in runs),
            f"missing expected CPU matmul executions: {log[:1200]}")
    # Retain the actual execution record, omitting only elapsed time.
    records = {r.rsplit(",", 1)[0] for r in runs}
    require(len(records) == 1, "matmul descriptors changed within one probe")
    # oneDNN can emit several variants. This static check alone cannot tell
    # which of them ran. The optional GDB replay samples a live dot instruction.
    target = DOTS if mode == "avx2" else ["vpdpbusd"]
    for kernel in sorted(work.glob("dnnl_dump_cpu_*gemm*kern*.bin")):
        disassembly = subprocess.check_output(
            ["objdump", "-D", "-b", "binary", "-mi386:x86-64", "-Mintel",
             "--no-show-raw-insn", kernel.name], text=True, cwd=work)
        ops = re.findall(r"^\s*[\da-f]+:\s+(\w+)", disassembly, re.MULTILINE)
        if any(ops[i:i + len(target)] == target for i in range(len(ops))):
            return dict(version=version, effective_isa=cpu, implementation=impl,
                        emitted=target, execution=records.pop())
    raise RuntimeError(f"{target} missing from GEMM JIT dumps on {cpu}. "
                       "Use --isa avx2 alone or --isa avx2 vnni on an AMX host.")


def trace_lane(runner, work, env, mode, case, original, target):
    # This is a second execution, independent of the uninstrumented JIT dumps.
    env = dict(env, ONEDNN_VERBOSE="0", ONEDNN_JIT_DUMP="0", DEBUGINFOD_URLS="")
    cpu = subprocess.check_output([runner, "--xsave"], env=env, cwd=work, text=True)
    offsets = {c: [int(off), int(size)] for c, off, size in (s.split() for s in cpu.splitlines())}
    row, col, k = target.row, target.column, target.k
    a = case.a[row].astype(np.int64)
    b = case.b[:, col].astype(np.int64)
    cfg = dict(column=col, a=a[k:k+4].tolist(), b=b[k:k+4].tolist(), offsets=offsets,
               watch=target == TARGETS[DOWN_SHA],
               dots=target.avx_dots if mode == "avx2" else [target.vnni_dot])
    (work / "target.json").write_text(json.dumps(cfg))
    (work / "output.bin").unlink()
    subprocess.run(["gdb", "-nx", "-batch", "-q", "-x", HERE / "trace_jit.py", runner],
                   cwd=work, env=env, check=True, stdout=subprocess.DEVNULL, timeout=60)
    replay = np.fromfile(work / "output.bin", dtype="<i4")
    np.testing.assert_array_equal(replay, original.ravel(), "instrumentation changed results")
    result = json.loads((work / "trace.json").read_text())
    matches = [dump for dump in work.glob(f"dnnl_dump_cpu_{result['kernel']}.*.bin")
               if sha256(dump.read_bytes()).hexdigest() == result["sha256"]]
    require(len(matches) == 1, "live kernel does not match one uninstrumented JIT dump")
    result["matching_dump"] = matches[0].name
    offset = int(result["offset"], 16)
    window = matches[0].read_bytes()[offset:offset + len(result["code"])]
    require(list(window) == result["code"], "observed bytes missing at recorded offset")
    np.testing.assert_array_equal(result["a_u8"], a[k:k+4])
    np.testing.assert_array_equal(result["b_s8"], b[k:k+4])
    start = target.avx_start if mode == "avx2" else target.vnni_start
    prefix = int(a[start:k] @ b[start:k])
    require(result["before"] == prefix, "wrong accumulator before dot")
    words = (a[k:k+4] * b[k:k+4]).reshape(2, 2).sum(axis=1)
    if mode == "avx2":
        words = np.clip(words, -32768, 32767)
        np.testing.assert_array_equal(result["words"], words)
        require(result["widened"] == words.sum(), "wrong widened pair sum")
    ops = [s.split()[0] for s in result["instructions"]]
    require(ops == (DOTS if mode == "avx2" else ["vpdpbusd"]), "unexpected live instructions")
    require(result["after"] == prefix + words.sum(), "wrong accumulator after dot")
    result.update(row=row, column=col, k=k, accumulator_start=start, xsave=offsets,
                  direct=int(original[0, row, col]), raw=int(original[1, row, col]),
                  corrected=int(original[3, row, col]), column_sum=int(b.sum()))
    if cfg["watch"]:
        store = result["store"]
        address = 4 * (row * case.b.shape[1] + col)
        require(store["destination_byte_offset"] == address, "wrong watched output")
        require(store["matrix_sha256"] == sha256(original[0].astype("<i4")).hexdigest(),
                "watched memory disagrees with the returned direct output")
        pos = int(store["offset"], 16)
        window = matches[0].read_bytes()[pos:pos + len(store["code"])]
        require(list(window) == store["code"], "store missing from the uninstrumented kernel")
        if mode == "avx2":
            prior = int((a[:start] - case.z) @ b[:start])
            writes = [result["direct"]]
        else:
            prior = int(a[:start] @ b[:start])
            writes = [int(a[:end] @ b[:end]) for end in (3072, 4096)] + [result["direct"]]
        require(store["prior"] == prior and store["changes"] == writes,
                "unexpected changes at the watched destination")
    return result


def compare(values, case, ref, mode):
    direct, uncentered, primary, restored, split = values
    for what, got, want in [
        ("direct", direct, ref.paired if mode == "avx2" else ref.exact),
        ("compensation", uncentered - case.z * case.b.sum(axis=0), direct),
        ("primary", primary, ref.primary),
        ("sparse residual", restored, ref.exact),
        ("two u7 inputs", split, ref.exact),
    ]:
        np.testing.assert_array_equal(got, want, err_msg=f"{case.name} {mode} {what}")
    return int(np.count_nonzero(direct != ref.exact))


def launch(args, mode, index, work, shape=None):
    # oneDNN reads ISA limits on initialization. Use independent child processes
    # and clear both spellings so a caller's environment cannot cap "native".
    env = {k: v for k, v in os.environ.items() if not k.startswith(("ONEDNN_", "DNNL_"))}
    if CAPS[mode]:
        env["ONEDNN_MAX_CPU_ISA"] = CAPS[mode]
    env.update(ONEDNN_VERBOSE="1", ONEDNN_JIT_DUMP="1")
    cmd = [args.runner, "--domain"] if args.domain else [args.runner]
    if shape:
        cmd += ["--layout", *map(str, shape)]
    log = subprocess.check_output(cmd, env=env, cwd=work, text=True)
    if args.artifacts:
        target = args.artifacts / f"{index:02d}-{mode}"
        target.mkdir(parents=True, exist_ok=False)
        (target / "verbose.txt").write_text(log)
        for dump in work.glob("dnnl_dump_cpu_*.bin"):
            shutil.copyfile(dump, target / dump.name)
    return env, log


def edge_ranges(bits):
    """Inclusive ranges with stride two, e.g. 0..126 and 129..255 for K=258."""
    ranges = []
    for i, bit in enumerate(bits):
        if bit == "1":
            if ranges and i == ranges[-1][1] + 2:
                ranges[-1][1] = i
            else:
                ranges.append([i, i])
    return ranges


def check_layout(args, mode, index, shape):
    _, k, n = shape
    starts = pair_starts(k)
    with TemporaryDirectory(prefix="lf-layout-") as tmp:
        work = Path(tmp)
        _, log = launch(args, mode, index, work, shape)
        chunks = (k - 1 + n - 1) // n
        dispatch = inspect_dispatch(log, work, mode, len(starts), shape, calls=3 * chunks)
        line, = (s for s in log.splitlines() if s.startswith("layout "))
        _, edges, misses = line.split()
        want = np.zeros(k - 1, dtype=np.uint8)
        if mode == "avx2":
            want[starts] = 1
        require(edges == "".join(map(str, want)), f"unexpected JIT pairing at {shape}")
        want[::2] = 0  # a global repair covers only even starts
        require(misses == "".join(map(str, want)), f"unexpected global repair at {shape}")
    return dispatch, edges, misses


def run_layout(args):
    report = {"groups": LAYOUTS, "backends": {}}
    for mode in args.isa:
        backend = dict(max_isa=CAPS[mode], execution={}, observed_starts={}, counts={})
        report["backends"][mode] = backend
        index = 0
        for group, shapes in LAYOUTS.items():
            outputs = direct = global_errors = 0
            for shape in shapes:
                m, k, n = shape
                dispatch, edges, misses = check_layout(args, mode, index, shape)
                index += 1
                backend["execution"][f"{m}x{k}x{n}"] = dispatch.pop("execution")
                require(backend.setdefault("dispatch", dispatch) == dispatch,
                        "implementation changed between probes")
                ranges = edge_ranges(edges)
                require(backend["observed_starts"].setdefault(str(k), ranges) == ranges,
                        "different K pairing across M and N")
                outputs += m * (k - 1)
                direct += m * edges.count("1")
                global_errors += m * misses.count("1")
            backend["counts"][group] = dict(shapes=len(shapes), observations=outputs,
                                            direct_changes=direct, global_errors=global_errors,
                                            blocked_errors=0)
            print(f"{mode} {group}: {backend['counts'][group]}", flush=True)
    return report


def run_domain(args):
    unsafe, low, high = domain_counts()
    meta = {}
    for mode in args.isa:
        with TemporaryDirectory(prefix="lf-domain-") as tmp:
            work = Path(tmp)
            _, log = launch(args, mode, 0, work)
            dispatch = inspect_dispatch(log, work, mode, unsafe, (128, 2, 65536), calls=1024)
            line, = (s for s in log.splitlines() if s.startswith("domain "))
            counts = list(map(int, line.split()[1:]))
            require(counts == [2**32, low, high, low + high if mode == "avx2" else 0],
                    f"inconsistent exhaustive counts: {line}")
            meta[mode] = dict(max_isa=CAPS[mode], dispatch=dispatch, direct_changes=counts[3],
                              sparse_errors=0)
    return dict(backends=meta, totals=dict(quadruples=2**32, a_zero=136, unsafe=unsafe,
                                           below_i16=low, above_i16=high))


def execute(args, mode, index, case, ref, captured, *, target=None):
    with TemporaryDirectory(prefix="lf-onednn-") as tmp:
        work = Path(tmp)
        case.write(work / "input.bin")
        digest = sha256((work / "input.bin").read_bytes()).hexdigest()
        if target is not None:
            require(digest == target, "--trace input differs from the published projection")
        env, log = launch(args, mode, index, work)
        values = np.fromfile(work / "output.bin", dtype="<i4").reshape(5, *ref.exact.shape)
        shape = (*case.a.shape, case.b.shape[1])
        dispatch = inspect_dispatch(log, work, mode, ref.unsafe, shape)
        changed = compare(values, case, ref, mode)
        trace = None
        if target is not None:
            trace = trace_lane(args.runner, work, env, mode, case, values, TARGETS[target])
            captured[mode] = values[:, TARGETS[target].row].copy(), trace
        return changed, dispatch, trace, digest


def measure(args, index, case, ref, meta, target=None):
    m, k = case.a.shape
    n = case.b.shape[1]
    delta = np.abs(ref.exact - ref.paired)
    row = dict(node=case.name, mkn=[m, k, n], a_zero=case.z, unsafe=ref.unsafe,
               modeled_clipped_words=ref.saturated, max_abs_pair_error=int(delta.max()),
               direct_changes={}, exact_sha256=sha256(ref.exact.astype("<i4")).hexdigest())
    if case.mask is not None:
        row.update(active_outputs=int(case.mask.sum()) * n,
                   active_paired_changes=int(np.count_nonzero(delta[case.mask])))
    captured = {}
    for mode in args.isa:
        changed, dispatch, _, digest = execute(args, mode, index, case, ref, captured,
                                              target=target)
        require(row.setdefault("input_sha256", digest) == digest, "input bytes changed")
        row["direct_changes"][mode] = changed
        key = f"{m}x{k}x{n}"
        backend = meta.setdefault(mode, dict(max_isa=CAPS[mode], dispatch={}))
        prev = backend["dispatch"].setdefault(key, dispatch)
        require(prev == dispatch, f"inconsistent dispatch for {key}")
    return row, captured


def summarize(rows, modes):
    totals = dict(projections=len(rows),
                  outputs=sum(r["mkn"][0] * r["mkn"][2] for r in rows),
                  weights=sum(r["mkn"][1] * r["mkn"][2] for r in rows),
                  unsafe=sum(r["unsafe"] for r in rows),
                  modeled_clipped_words=sum(r["modeled_clipped_words"] for r in rows),
                  max_abs_pair_error=max(r["max_abs_pair_error"] for r in rows),
                  direct_changes={mode: sum(r["direct_changes"][mode] for r in rows)
                                  for mode in modes},
                  affected_projections={mode: sum(r["direct_changes"][mode] > 0 for r in rows)
                                        for mode in modes},
                  compensation_errors=0, primary_errors=0, sparse_errors=0, split_errors=0)
    if all("active_outputs" in row for row in rows):
        totals.update(active_outputs=sum(r["active_outputs"] for r in rows),
                      active_paired_changes=sum(r["active_paired_changes"] for r in rows))
    return totals


def run(args):
    meta = {}
    rows = []
    witness = None
    report = {"backends": meta, "projections": rows}
    if args.model:
        import onnxruntime
        report.update(model_sha256=MODEL_SHA, onnxruntime=onnxruntime.__version__)
    for index, case in enumerate(projections(args.model, args.input)):
        ref = oracle(case)
        target = Q_SHA if args.trace and index == 0 else None
        row, captured = measure(args, index, case, ref, meta, target)
        for mode, (_, lane) in captured.items():
            meta[mode]["live_lane"] = lane
        if args.lean and index == 0:
            other = "native" if "native" in captured else "vnni"
            witness = case, captured["avx2"], captured[other]
        rows.append(row)
        m, k, n = row["mkn"]
        print(f"{case.name} {m}x{k}x{n} z={case.z} changes={row['direct_changes']} "
              f"sparse=0 split=0", flush=True)
    report["totals"] = summarize(rows, args.isa)
    if witness:
        from certificate import prove
        report["proof"] = prove(*witness, args.artifacts)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runner", type=Path, default=DEFAULT_RUNNER, help="executable from build.sh")
    p.add_argument("--input", type=Path, help="projection NPZ or, with --model, input IDs NPZ")
    probes = p.add_mutually_exclusive_group()
    probes.add_argument("--domain", action="store_true", help="test all 2^32 ordered byte quadruples")
    probes.add_argument("--layout", action="store_true", help="probe every adjacent edge on 47 shapes")
    p.add_argument("--model", type=Path, help="replay all 36 constant MiniLM projections")
    p.add_argument("--qwen", type=Path, metavar="CACHE", help="fetch and replay Qwen2.5 prefill and decode")
    p.add_argument("--offline", action="store_true", help="require the Qwen cache to be complete")
    p.add_argument("--isa", nargs="+", choices=CAPS, default=["avx2"],
                   help="native requires VPDPBUSD, vnni caps the ISA at AVX512_CORE_VNNI")
    p.add_argument("--trace", action="store_true", help="single-step the first affected projections in GDB")
    p.add_argument("--lean", action="store_true", help="trace and kernel-check MiniLM CLS or the two Qwen witnesses")
    p.add_argument("--report", type=Path, help="write a JSON report")
    p.add_argument("--artifacts", type=Path, help="save verbose logs and JIT dumps")
    args = p.parse_args()
    args.runner = args.runner.resolve()
    if not args.runner.is_file():
        p.error(f"run {HERE / 'build.sh'} first or set --runner")
    if args.offline and not args.qwen:
        p.error("--offline requires --qwen")
    if args.qwen and (args.model or args.input):
        p.error("--qwen takes its own model and tokenizer from CACHE")
    if (args.domain or args.layout) and (args.input or args.model or args.qwen or args.lean or args.trace):
        p.error("--domain and --layout are separate runs")
    if args.lean:
        args.trace = True
        if "avx2" not in args.isa or len(args.isa) != 2:
            p.error("--lean needs --isa avx2 native or --isa avx2 vnni")
    if (args.model or args.trace) and not args.input and not args.qwen:
        p.error("--model and --trace need --input")
    if len(args.isa) != len(set(args.isa)):
        p.error("choose each ISA once")
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
    if args.qwen:
        from qwen import run_qwen
        report = run_qwen(args)
    elif args.layout:
        report = run_layout(args)
    else:
        report = run_domain(args) if args.domain else run(args)
    cpu = Path("/proc/cpuinfo")
    if cpu.is_file():
        names = re.findall(r"^model name\s*:\s*(.+)$", cpu.read_text(), re.MULTILINE)
        if names:
            report["cpu"] = names[0]
    if not args.layout:
        print(json.dumps({k: v for k, v in report.items() if k != "projections"}, indent=2))
    if args.report:
        args.report.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
