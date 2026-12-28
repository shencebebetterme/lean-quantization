"""Revision- and byte-pinned public inputs. No remote Python or build scripts."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time
from urllib.request import urlopen

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MODEL = "mini/onnx/model_qint8_avx512_vnni.onnx"
PUBLISHED = "mini/onnx/model_quint8_avx2.onnx"
FLOAT = "mini/onnx/model.onnx"
REDUCED = "minilm/onnx/model_int8.onnx"
PINS = json.loads((HERE / "assets.json").read_text(encoding="utf-8"))


def digest(path):
    with path.open("rb") as f:
        h = sha256()
        while chunk := f.read(4194304):
            h.update(chunk)
        return h.hexdigest()


def write_json(path, record):
    path.write_text(json.dumps(record, indent=2, sort_keys=True, allow_nan=False,
                               ensure_ascii=False) + "\n", encoding="utf-8")


def fetch(cache, groups, *, offline=False, extra=(), pins=None):
    pins = PINS if pins is None else pins

    def acquire(name):
        info = pins[name]
        dest = cache / name
        if dest.exists():
            if dest.stat().st_size != info["bytes"] or digest(dest) != info["sha256"]:
                raise ValueError(f"cached file mismatch for {name}. Move aside before refetching")
            return
        if offline:
            raise FileNotFoundError(f"missing offline input {dest}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        for attempt in range(3):
            try:
                with tempfile.TemporaryDirectory(dir=dest.parent) as directory:
                    path = Path(directory)/"input"
                    remaining = info["bytes"]
                    actual = sha256()
                    with urlopen(info["url"], timeout=120) as stream, path.open("wb") as f:
                        while chunk := stream.read(min(remaining + 1, 4194304)):
                            actual.update(chunk)
                            f.write(chunk)
                            remaining -= len(chunk)
                            if remaining < 0:
                                break
                    if remaining != 0 or actual.hexdigest() != info["sha256"]:
                        raise ValueError(f"unexpected bytes for {name}")
                    os.replace(path, dest)
                return
            except OSError:
                if attempt == 2:
                    raise
                time.sleep(attempt + 1)
    if not set(extra) <= pins.keys():
        raise ValueError("requested asset missing from pin file")
    names = [name for name, spec in pins.items() if spec["group"] in groups or name in extra]
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(acquire, names))
    return {name: pins[name]["sha256"] for name in names}


def build(cache, out, onednn_prefix=None, compiler="g++"):
    """Build the opt-in ORT domain and audit the static instruction inventory."""
    cpu = Path("/proc/cpuinfo")
    if not cpu.exists() or "avx2" not in cpu.read_text().split():
        raise RuntimeError("the example plugin requires an x86-64 Linux host with AVX2")
    flags = ["-std=c++17", "-O3", "-fPIC", "-ffp-contract=off", "-shared", "-mavx2",
             "-mno-avx512f", "-Wall", "-Wextra"]
    cmd = [compiler, *flags, "-I", cache / "ort"]
    if onednn_prefix is not None:
        prefix = onednn_prefix.resolve()
        if not (prefix / "include/oneapi/dnnl/dnnl.hpp").is_file():
            raise ValueError(f"invalid oneDNN prefix {prefix}")
        lib = next(d for d in (prefix / "lib", prefix / "lib64") if (d / "libdnnl.so").is_file())
        cmd += ["-DWITH_ONEDNN", "-I", prefix / "include"]
    plugin = out / "kernel.so"
    cmd += [HERE / "kernel.cc", "-o", plugin]
    if onednn_prefix is not None:
        cmd += ["-L", lib, f"-Wl,-rpath,{lib}", "-ldnnl"]
    subprocess.run(cmd, check=True)
    disasm = subprocess.check_output(["objdump", "-d", "-M", "intel", plugin], text=True)
    counts = {op: disasm.count(op) for op in ("vpmaddubsw", "vpmaddwd", "vpaddd", "vpdpbus")}
    if counts["vpdpbus"] or not all(counts[k] for k in ("vpmaddubsw", "vpmaddwd", "vpaddd")):
        raise RuntimeError(f"unexpected AVX2 instruction inventory {counts}")
    info = {"flags": flags, "compiler": subprocess.check_output(
            [compiler, "--version"], text=True).splitlines()[0],
            "plugin_sha256": digest(plugin), "source_sha256": digest(HERE / "kernel.cc"),
            "with_onednn": onednn_prefix is not None, "static_instruction_counts": counts}
    write_json(out / "build.json", info)
    return plugin
