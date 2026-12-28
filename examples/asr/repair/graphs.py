"""Selective per-projection sign flips on the frozen three-file Whisper model."""
from plan import ASR, HERE, read, require
from common import PARTS, digest
from collections import Counter
from copy import deepcopy
from hashlib import sha256

import numpy as np
import onnx
from onnx import numpy_helper as nh

from lower import DOMAIN, CUSTOM
import recognize as r

from policy import CATALOGUE, valid

META = read(ASR / "evidence/result.json")["metadata"]
MODEL_HASH = META["graphs"]["models"]


class Model:
    def __init__(self, directory):
        self.directory = directory
        self.signed = {}
        self.plugin = directory / "kernel.so"
        require(read(directory / "build.json")["plugin_sha256"] == digest(self.plugin),
                "unexpected kernel library")
        for part in PARTS:
            for engine in ("signed", "recode", "raw", "dnnl"):
                path = directory / f"{part}.{engine}.onnx"
                require(digest(path) == MODEL_HASH[path.name], f"{path.name} version changed")
            self.signed[part] = onnx.load(directory / f"{part}.signed.onnx")
        self.base = {}

    def render(self, part, ids, engine):
        """Emit a stock hybrid graph or route the remaining signed operators to a control."""
        require(valid(ids) and engine in ("ort", "dnnl", "raw"), "bad selection or backend")
        m = deepcopy(self.signed[part])
        init = {t.name: t for t in m.graph.initializer}
        if engine != "ort":
            m.opset_import.append(onnx.helper.make_opsetid(DOMAIN, 1))
        addressed = []
        for group in CATALOGUE:
            for site in group["sites"]:
                if site["part"] != part:
                    continue
                index = site["index"]
                op = m.graph.node[index]
                require(op.name == group["name"] and not op.domain and
                        op.op_type == "MatMulInteger", "projection moved")
                addressed.append(index)
                if group["id"] not in ids:
                    if engine != "ort":
                        op.domain, op.op_type = DOMAIN, CUSTOM[engine]
                    continue
                values = [init[op.input[j]] for j in (1, 3)]
                data = [nh.to_array(x) for x in values]
                require(sha256(b"".join(x.tobytes() for x in data)).hexdigest() == site["sha256"],
                        "selected signed payload changed")
                for tensor, a in zip(values, data, strict=True):
                    shifted = (a.astype(np.int16) + 128).astype(np.uint8)
                    tensor.CopyFrom(nh.from_array(shifted, tensor.name))
        require(len(addressed) == len(set(addressed)) ==
                sum(n.op_type == "MatMulInteger" for n in self.signed[part].graph.node),
                "unaccounted integer projection")
        data = m.SerializeToString(deterministic=True)
        onnx.checker.check_model(data)
        return data

    def engines(self, ids, backend="dnnl"):
        """Reuse unchanged sessions only. Every utterance still runs the entire encoder."""
        require(backend in ("raw", "dnnl") and valid(ids), "unknown backend or invalid selection")
        active = {s["part"] for i in ids for s in CATALOGUE[i]["sites"]}
        result = []
        for p in PARTS:
            key = (p, backend)
            if p in active:
                runner = r.session(self.render(p, ids, backend), self.plugin, cached=p == PARTS[-1])
            else:
                if key not in self.base:
                    self.base[key] = r.session(self.directory / f"{p}.{backend}.onnx",
                                               self.plugin, cached=p == PARTS[-1])
                runner = self.base[key]
            result.append(runner)
        return result


def check_log(path, expected):
    observed = Counter()
    isa = version = False
    with path.open() as f:
        for line in f:
            isa |= line.strip() == "onednn_verbose,v1,info,cpu,isa:Intel AVX2"
            version |= line.startswith("onednn_verbose,v1,info,oneDNN v3.15.0 ")
            if not line.startswith("onednn_verbose,v1,primitive,exec,"):
                continue
            fields = line.split(",")
            require(len(fields) == 13 and fields[4:8] == ["cpu", "matmul", "gemm:jit", "undef"] and
                    fields[8] == ("src:u8::blocked:ab::f0 wei:s8::blocked:ab::f0 "
                                  "dst:s32::blocked:ab::f0") and
                    fields[9] == "attr-scratchpad:user attr-zero-points:src0:0:s32",
                    "unexpected oneDNN call")
            observed[fields[11]] += 1
    require(isa and version and expected == observed, "oneDNN dispatch or call inventory mismatch")
    return dict(isa="AVX2", version="3.15.0", implementation="gemm:jit",
                calls=sum(observed.values()), shapes=dict(observed))
