"""Model-free regression tests for the MobileNet adapter and evidence checks."""

import json
from pathlib import Path
import struct
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from tosa_tools import tosa_reference_model as arm

from arm64 import executable, sites
from board import LOGITS, tensor as dump_tensor
from certificates import HERE, ROOT
from channels import recorded, tables
from lowering import Lowering
from network import INPUT, MODEL, RGB, Scale, asset, convolution, scale, schema


class Guards(unittest.TestCase):
    def test_board_rejects_wrong_npy_type_or_shape(self):
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "device.npy"
            np.save(file, np.zeros((1001,), dtype=np.int8))
            with self.assertRaisesRegex(ValueError, "shape"):
                dump_tensor(file, LOGITS, "int8")
            np.save(file, np.zeros(LOGITS, dtype=np.uint8))
            with self.assertRaisesRegex(ValueError, "dtype"):
                dump_tensor(file, LOGITS, "int8")

    def test_cache_integrity(self):
        with tempfile.TemporaryDirectory() as tmp, patch("network.urlopen") as fetch:
            cache = Path(tmp)
            with self.assertRaisesRegex(ValueError, "missing in offline cache"):
                asset(cache, MODEL, True)
            (cache / MODEL).write_bytes(b"corrupted")
            with self.assertRaisesRegex(ValueError, "bad cached digest"):
                asset(cache, MODEL, False)
            fetch.assert_not_called()

    def test_multiplier(self):
        self.assertEqual(scale(1, 2), Scale(1 << 30, 31))
        self.assertEqual(scale(1 + 2**-31, 2), Scale((1 << 30) + 1, 31))
        for numerator in (0, -1, float("inf"), 2**-33):
            with self.assertRaises(ValueError):
                scale(numerator, 1)

    def test_stem_rejects_wrong_axis_or_fusion(self):
        def tensor(s, z, channels=1):
            q = SimpleNamespace(scale=np.full(channels, s, np.float32),
                                zeroPoint=np.full(channels, z), quantizedDimension=0)
            return SimpleNamespace(shape=(1, 1, 1, 2), quantization=q)
        opts = SimpleNamespace(strideH=1, strideW=1, dilationHFactor=1, dilationWFactor=1,
                               padding=schema.Padding.SAME,
                               fusedActivationFunction=schema.ActivationFunctionType.RELU6)
        op = SimpleNamespace(inputs=(0, 1, 2), outputs=(3,), builtinOptions=opts)
        tensors = [tensor(1/128, 0), tensor(1/128, 0, 2), tensor(1/16384, 0, 2),
                   tensor(6/255, -128)]
        lite = SimpleNamespace(get_tensor={1: np.ones((2, 1, 1, 2), np.int8),
                                            2: np.zeros(2, np.int32)}.__getitem__)
        self.assertEqual(len(convolution(op, False, tensors, lite).scales), 2)
        tensors[1].quantization.quantizedDimension = 3
        with self.assertRaisesRegex(ValueError, "per-axis"):
            convolution(op, False, tensors, lite)
        tensors[1].quantization.quantizedDimension = 0
        tensors[3].quantization.zeroPoint[0] = -127
        with self.assertRaisesRegex(ValueError, "clamp"):
            convolution(op, False, tensors, lite)

    def test_bad_scales(self):
        lower = Lowering("portable")
        layer = SimpleNamespace(index=1, shape=RGB)
        for group in ([Scale(-1, 33)], [Scale(1, 63)], [Scale(1, 31), Scale(2, 32)],
                      [Scale(1, 31), Scale(1, 32), Scale(1, 33)]):
            with self.assertRaises(ValueError):
                lower.requantize(layer, None, group, 0)

    def test_every_signed_byte(self):
        # For m=2^30 and shift 32, the signed path is round-away after
        # highMul. A negative tie exposes an omitted sign adjustment.
        x = np.resize(np.arange(-128, 128, dtype=np.int8), RGB)
        wide = x.astype(np.int32)
        high = (wide + 1) // 2
        two = (high + 1 - (high < 0)) // 2
        for z in (-128, 0, 127):
            for mode in ("single", "double", "portable"):
                lower = Lowering(mode)
                tmp = lower.rescale(lower.values[INPUT], RGB, [Scale(1 << 30, 30)], iz=0)
                y = lower.requantize(SimpleNamespace(index=1, shape=RGB),
                                     tmp, [Scale(1 << 30, 32)], oz=z)
                lower.graph.addOutputTensor(y)
                outputs, status = arm.run(lower.graph.serialize(), [x])
                self.assertEqual(status, arm.GraphStatus.TOSA_VALID)
                result = (wide + 2) // 4 if mode == "single" else two
                expected = np.clip(result + z, -128, 127).astype(np.int8)
                np.testing.assert_array_equal(outputs[0], expected, strict=True)


class ChannelTable(unittest.TestCase):
    def test_literal_encoding(self):
        catalog = tables(recorded())
        self.assertEqual(len(catalog), 53)
        self.assertEqual(sum(len(row[2]) for row in catalog.values()), 18057)
        x, y, entries = catalog[110]
        word = entries[24]
        report = json.loads((HERE / "results.json").read_text(encoding="utf-8"))
        self.assertEqual([x, word % 2**32, y], report["crop_witness"]["scale_bits"])
        self.assertEqual((word >> 32) % 2**32 - 2**31, 121025)
        self.assertEqual((word >> 64) % 2**31, 1226284507)
        self.assertEqual(word >> 95, 9)

    def test_reject_bad_metadata(self):
        raw = recorded()
        for before, after in [(b"110,0,", b"110,1,"), (b",30932,", b",2147483648,"),
                              (b",1752495685,8", b",1752495685,32")]:
            self.assertIn(before, raw)
            with self.subTest(change=after), self.assertRaises(ValueError):
                tables(raw.replace(before, after, 1))


class Emulation(unittest.TestCase):
    def test_require_arm_shared_object(self):
        data = bytearray(64 + 56 + 8)
        struct.pack_into("<16sHHIQQQIHHHHHH", data, 0, b"\x7fELF\x02\x01\x01",
                         3, 183, 1, 0, 64, 0, 0, 64, 56, 1, 0, 0, 0)
        struct.pack_into("<IIQQQQQQ", data, 64, 1, 5, 120, 0x2078, 0, 8, 8, 0x1000)
        self.assertEqual(executable(data), (0x2078, bytes(8)))
        with self.assertRaisesRegex(ValueError, "truncated executable"):
            executable(data[:-1])
        struct.pack_into("<H", data, 18, 62)  # EM_X86_64
        with self.assertRaisesRegex(ValueError, "AArch64"):
            executable(data)

    def test_match_vmfb_and_exclude_runtime(self):
        # The loader has its own disjoint address. A duplicate translation
        # of the same instruction contributes only one distinct site.
        code = struct.pack("<9I", *range(9))
        lines = [f"0x{0x7100 + 4*j:x}:  {j:08x}  smlal" for j in range(9)]
        trace = "\n".join(["0x1100:  00000000  smlal", lines[0], *lines])
        self.assertEqual(sites(trace, (0x100, code)),
                         {"smlal": 9, "smlal2": 0, "translated_sites": 9})
        with self.assertRaisesRegex(ValueError, "differs from VMFB"):
            sites(trace.replace("00000008", "00000108"), (0x100, code))
        with self.assertRaisesRegex(ValueError, "no unique"):
            sites(trace, (0x100, code * 2))


class Evidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        subprocess.run(["lake", "--wfail", "build", "Quantization.LiteGraph",
                        "Quantization.ArgMax"], cwd=ROOT, check=True)

    def test_laws(self):
        subprocess.run(["lake", "env", "lean", "-DwarningAsError=true", HERE / "Laws.lean"],
                       cwd=ROOT, check=True)

    def test_mutations(self):
        mutations = [
            ("Proof.lean", "def bias : Int := 121025", "def bias : Int := 121026"),
            ("Proof.lean", "(653, 59)", "(653, 54)"),
            ("Proof.lean", ".add ⟨115, 56, 24, -7⟩", ".add ⟨119, 56, 24, -7⟩"),
            ("Proof.lean", "incoming, 110, 3, 2", "incoming, 110, 3, 1"),
            ("Sensitivity.lean", "⟨312, 194118, 89, 88", "⟨312, 194118, 89, 89"),
        ]
        for name, old, new in mutations:
            with self.subTest(change=old), tempfile.TemporaryDirectory() as tmp:
                text = (HERE / name).read_text(encoding="utf-8")
                self.assertIn(old, text)
                code = Path(tmp) / name
                code.write_text(text.replace(old, new, 1), encoding="utf-8")
                result = subprocess.run(["lake", "env", "lean", code], cwd=ROOT, text=True,
                                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("decide", result.stdout, result.stdout[:1000])


if __name__ == "__main__":
    unittest.main()
