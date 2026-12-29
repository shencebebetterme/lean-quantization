"""Optional local dependencies for the four-project differential suite."""
import hashlib
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
import urllib.request
import venv

# Debian bookworm, amd64. Extract user-space tools only, without installing
# packages, registering a binary format handler or running maintainer scripts.
PACKAGES = (
    ("b/binutils/binutils-riscv64-linux-gnu_2.40-2_amd64.deb", 1292940,
     "b17d62dc462573702aa3f72919ea24d2b976c843a22a25b881fba8bfbbc92825"),
    ("b/binutils/libbinutils_2.40-2_amd64.deb", 572104,
     "fcf55b99e5f8a78f3c8ce9b6957f1024f394cf20c196b100d308a57e43547710"),
    ("q/qemu/qemu-user-static_7.2+dfsg-7+deb12u18+b3_amd64.deb", 62603724,
     "c3e3ba2bd87f8c5b9a5da5ef21b5a3b82d7c63b89dd448d9ddaa4eabc5b6e402"),
)


def pinned_deb(folder, filename, size, digest):
    path = folder / Path(filename).name
    url = "https://deb.debian.org/debian/pool/main/" + filename
    with urllib.request.urlopen(url, timeout=120) as src, path.open("xb") as dst:
        h = hashlib.sha256()
        while block := src.read(1024 * 1024):
            if dst.tell() + len(block) > size:
                raise ValueError(f"unexpected size for {filename}")
            dst.write(block)
            h.update(block)
        if dst.tell() != size or h.hexdigest() != digest:
            raise ValueError(f"package verification failed for {filename}")
    return path


def rvv_env(cache, env):
    def available():
        return (all(shutil.which("riscv64-linux-gnu-" + t) for t in ("as", "ld"))
                and (shutil.which("qemu-riscv64") or shutil.which("qemu-riscv64-static")))

    if available():
        return env
    dest = cache / "rvv-bookworm-7.2.22"
    if not dest.exists():
        print("Setting up local RISC-V tools from checksum-pinned Debian packages", flush=True)
        with tempfile.TemporaryDirectory(dir=cache) as tmp:
            folder = Path(tmp)
            unpack = folder / "tools"
            unpack.mkdir()
            for filename, size, digest in PACKAGES:
                path = pinned_deb(folder, filename, size, digest)
                archive = folder / "data.tar.xz"
                with archive.open("wb") as out:
                    subprocess.run(["ar", "p", path, "data.tar.xz"], stdout=out, check=True)
                members = ["./usr/bin/qemu-riscv64-static"] if filename.startswith("q/") else []
                subprocess.run(["tar", "-xJf", archive, "-C", unpack, *members], check=True)
            unpack.rename(dest)
    rvv = env.copy()
    prepend(rvv, "PATH", dest / "usr/bin")
    prepend(rvv, "LD_LIBRARY_PATH", dest / "usr/lib/x86_64-linux-gnu")
    return rvv


def prepend(env, key, path):
    env[key] = str(path) + (os.pathsep + env[key] if env.get(key) else "")


def wheels(cache, name, requirements, env):
    key = hashlib.sha256(sys.version.encode())
    for path in requirements:
        key.update(path.read_bytes())
    base = cache / (name + "-" + key.hexdigest()[:12])
    py = base / "bin/python"
    if not (base / ".ready").exists():
        print(f"Installing optional {name} dependencies in {base}", flush=True)
        venv.EnvBuilder(with_pip=True, symlinks=True).create(base)
        command = [py, "-m", "pip", "install", "--disable-pip-version-check", "--only-binary=:all:"]
        for path in requirements:
            command.extend(["-r", path])
        subprocess.run(command, check=True)
        subprocess.run([py, "-m", "pip", "check"], check=True)
        (base / ".ready").touch()
    result = env.copy()
    prepend(result, "PATH", base / "bin")
    result["PYTHON"] = str(py)
    return result


def setup(quant, root, cache, env):
    if (platform.system(), platform.machine(), sys.version_info[:2]) != ("Linux", "x86_64", (3, 13)):
        raise SystemExit("The optional backend setup uses Linux x86-64 and CPython 3.13 wheels.")
    cache.mkdir(parents=True, exist_ok=True)
    data_env = wheels(cache, "data", [
        root / "lean-stablehlo/requirements-mlir.txt",
        root / "lean-safetensors/tests/requirements.txt",
        root / "lean-apache-arrow/requirements-pyarrow.txt",
        root / "lean-apache-arrow/requirements-duckdb.txt",
    ], env)
    quant_env = wheels(cache, "quant", [
        quant / "requirements-model.txt", quant / "requirements-backends.txt",
    ], env)
    return data_env, quant_env, rvv_env(cache, env)
