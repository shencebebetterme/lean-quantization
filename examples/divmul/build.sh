#!/usr/bin/env bash
# Use the isolated Python environment in README.md.
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
here=$(cd -- "$(dirname -- "$0")" && pwd)
dest=${1:?pass a new scratch directory}
mkdir -- "$dest"
dest=$(cd -- "$dest" && pwd)
release="$dest/build/Release"
pin=fab30a46491a40f5e4c968b80e8a59acbbb91b53
git clone --depth 1 --branch v1.32.0 https://github.com/microsoft/onnxruntime.git "$dest/src"
cd "$dest/src"
[[ $(git rev-parse HEAD) == "$pin" ]]
git submodule update --init --depth 1 -- cmake/external/onnx
git apply "$here/regression.patch"
python tools/ci_build/build.py --config Release --build_dir "$dest/build" \
  --cmake_generator Ninja --skip_submodule_sync --build_shared_lib --enable_pybind \
  --compile_no_warning_as_error --no_telemetry --update \
  --cmake_extra_defines MLAS_COMPILER_SUPPORTS_AVXVNNI=OFF
build_targets() {
  cmake --build "$release" --parallel "${JOBS:-8}" \
    --target onnxruntime_pybind11_state onnxruntime_test_all
}
tests() {
  (cd "$release" && ./onnxruntime_test_all --gtest_filter='*DivMulFusion*') > "$dest/$1.log" 2>&1
}
build_targets
if tests before; then
  echo "The expected regressions did not reproduce" >&2
  exit 1
fi

grep -Fq '[  PASSED  ] 4 tests.' "$dest/before.log"
grep -Fq '[  FAILED  ] 2 tests,' "$dest/before.log"
for test in IntegerDivision BroadcastRank; do
  grep -Fqx "[  FAILED  ] GraphTransformationTests.DivMulFusion_$test" "$dest/before.log"
done
python "$here/native.py" "$release" before --output "$dest/before.json"
git apply "$here/guard.patch"
git diff --check
build_targets
tests after
grep -Fq '[  PASSED  ] 6 tests.' "$dest/after.log"
python "$here/native.py" "$release" after --output "$dest/after.json"
cmp "$here/evidence/guarded.json" "$dest/after.json"
(cd "$release" && ./onnxruntime_test_all --gtest_filter='GraphTransformationTests.*') > "$dest/transformers.log" 2>&1
grep -E '^\[(==========|  PASSED  |  SKIPPED )\] [0-9]+ test' "$dest/transformers.log"
