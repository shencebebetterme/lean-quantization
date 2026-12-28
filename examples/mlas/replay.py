"""One process per model. Also runs directly under qemu-x86_64."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import onnxruntime as ort


def session(model, library=None, threads=3, *, enable_all=False, save_optimized=None):
    if ort.__version__ != "1.24.4" or "2d924974ef" not in ort.get_build_info():
        raise RuntimeError(f"expected ORT 1.24.4 (2d924974ef), found {ort.__version__} {ort.get_build_info()}")
    cfg = ort.SessionOptions()
    cfg.intra_op_num_threads = threads
    cfg.inter_op_num_threads = 1
    cfg.add_session_config_entry("session.intra_op.allow_spinning", "0")
    if enable_all:
        if cfg.graph_optimization_level != ort.GraphOptimizationLevel.ORT_ENABLE_ALL:
            raise RuntimeError("expected ORT_ENABLE_ALL as the default optimization level")
        if save_optimized is not None:
            cfg.optimized_model_filepath = str(save_optimized)
    else:
        cfg.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    if library is not None:
        cfg.register_custom_ops_library(str(library.resolve()))
    return ort.InferenceSession(str(model), sess_options=cfg, providers=["CPUExecutionProvider"])


def replay(model, data, output, library=None, taps=None):
    sess = session(model, library)
    names = [meta.name for meta in sess.get_outputs()]
    if names[0] != "last_hidden_state" or (len(names) > 1) != (taps is not None):
        raise ValueError(f"unexpected graph outputs for {model}")

    with np.load(data, allow_pickle=False) as archive:
        inputs = dict(archive)
    rows = len(inputs["input_ids"])
    if rows not in (16, 3080) or (taps is not None and rows != 16):
        raise ValueError("expected first batch or complete BANKING77 test split")
    digest = hashlib.sha256()
    with output.open("wb") as stream:
        for start in range(0, rows, 16):
            ix = np.minimum(np.arange(start, start + 16), rows - 1)
            feed = {k: v[ix] for k, v in inputs.items()}
            hidden, *values = sess.run(None, feed)
            if hidden.dtype != np.float32 or hidden.shape != (16, 64, 384):
                raise ValueError("unexpected hidden state")
            hidden.tofile(stream)
            digest.update(hidden)
            if taps is not None:
                # ONNX names contain slashes. Keep them out of ZIP member paths.
                np.savez(taps, *values)
            if start % 256 == 0 or start + 16 >= rows:
                print(f"  {min(start + 16, rows)}/{rows}  {digest.hexdigest()}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--library", type=Path)
    parser.add_argument("--taps", type=Path)
    replay(**vars(parser.parse_args()))
