#!/usr/bin/env python3
"""Run the optimizer matrix against a *specific* local Release build."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

PIN = "fab30a46491a40f5e4c968b80e8a59acbbb91b53"
HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path, help="CMake build directory containing the local onnxruntime package")
    parser.add_argument("mode", choices=("before", "after"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    build = args.build.resolve(strict=True)
    sys.path.insert(0, str(build))
    import onnxruntime as ort
    import onnxruntime.capi.onnxruntime_pybind11_state as native
    import survey
    from check import validate, sweep
    import tempfile

    binary = Path(native.__file__).resolve(strict=True)
    if not binary.is_relative_to(build) or not Path(ort.__file__).resolve().is_relative_to(build):
        raise RuntimeError(f"expected locally compiled Python extension in {build}, found {binary}")
    if ort.__version__ != "1.32.0" or PIN[:7] not in ort.get_build_info():
        raise ValueError("unexpected local source version")
    with tempfile.TemporaryDirectory() as tmp:
        data = survey.check(Path(tmp))
    data["opsets"] = list(survey.OPSETS)
    validate(data, sweep(), args.mode == "after")
    if args.mode == "before":
        recorded = json.loads((HERE / "evidence/wheels.json").read_text())["observations"]
        if any(data[key] != recorded[key] for key in data):
            raise ValueError("baseline optimized behavior differs from the release record")
    print(args.mode, binary.name, sha256(binary.read_bytes()).hexdigest())
    print(data["trace_sha256"])
    with args.output.open("x", encoding="utf-8") as out:
        print(json.dumps(data, sort_keys=True, indent=2), file=out)


if __name__ == "__main__":
    main()
