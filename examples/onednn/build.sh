#!/usr/bin/env bash
# Build the official CPU kernels and a single-process probe without global installs.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
work=${1:-"$here/../../.work/onednn-3.15"}
mkdir -p "$work"
cd "$work"
url=https://codeload.github.com/uxlfoundation/oneDNN/tar.gz/refs/tags/v3.15
sha=dc61084991393f8d4dddecf4577c0de647d2c3b5aad426f64553ff17c1f02b7b
if [[ ! -f dnnl.tar.gz ]]; then
    curl --fail --location --retry 3 -o dnnl.tar.gz.part "$url"
    mv dnnl.tar.gz.part dnnl.tar.gz
fi
printf '%s  dnnl.tar.gz\n' "$sha" | sha256sum --check -
tar -xzf dnnl.tar.gz
cmake -S oneDNN-3.15 -B build -DCMAKE_INSTALL_PREFIX="$PWD/install" \
    -DCMAKE_INSTALL_LIBDIR=lib -DCMAKE_BUILD_TYPE=Release \
    -DONEDNN_BUILD_GRAPH=OFF -DONEDNN_BUILD_EXAMPLES=OFF -DONEDNN_BUILD_TESTS=OFF \
    -DONEDNN_CPU_RUNTIME=SEQ -DONEDNN_GPU_RUNTIME=NONE \
    -DONEDNN_ENABLE_WORKLOAD=INFERENCE '-DONEDNN_ENABLE_PRIMITIVE=MATMUL;REORDER' \
    -DONEDNN_ENABLE_JIT_PROFILING=OFF -DONEDNN_ENABLE_ITT_TASKS=OFF
cmake --build build --parallel "${JOBS:-4}"
cmake --install build
"${CXX:-c++}" -std=c++17 -O2 -Wall -Wextra -Werror -Iinstall/include \
    "$here/matmul.cpp" -Linstall/lib -Wl,-rpath,"$PWD/install/lib" -ldnnl -o matmul
echo "Runner built in $PWD/matmul"
