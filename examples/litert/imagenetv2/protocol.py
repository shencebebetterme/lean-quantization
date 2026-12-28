"""Byte layout and invariants for the ImageNetV2 replay. Standard library only."""

from hashlib import sha256
from pathlib import Path
import struct

from corpus import CLASSES, check


HERE = Path(__file__).resolve().parent
DEPLOYMENTS = ("first", "single", "double", "portable")
CORRECTED = ("double", "portable")
ALL = ("source", *DEPLOYMENTS)
STEM = ("default", "single", "signed", "mixed", "integer")
# Optional witness for rows where Q31 single rounding changes exactly one stem byte.
WITNESS = struct.Struct("<IibbiiII")
CPU = ("builtin", "reference", "default", "aligned_ext", "aligned_core")
# Additional counters for the optimized LiteRT CPU experiment.
CPU_FIELDS = ("default_stem_vs_single", "default_stem_vs_fp32", "third_layer_ties",
              "mean_vs_reference_formula", "mean_vs_signed_divide", "head_vs_signed_divide",
              "builtin_vs_reference_suffix", "default_vs_reference_suffix")
DIAGNOSTICS = struct.Struct(f"<{len(CPU_FIELDS)}I")
WIDTH = CLASSES + 1
LAYERS = 64
HEADER = struct.Struct("<H32s32s")
CHANNEL_COUNTS = struct.Struct("<64I")
ROW_BYTES = HEADER.size + len(ALL) * (32 + 2 * WIDTH) + len(DEPLOYMENTS) * CHANNEL_COUNTS.size


def pack(label, photo, rgb, results, logits, scores, modes=ALL):
    row = bytearray(HEADER.pack(label, sha256(photo).digest(), sha256(rgb).digest()))
    for mode in modes:
        stats = results[mode]
        row.extend(bytes.fromhex(stats["activations_sha256"]))
        row.extend(logits[mode].tobytes())
        row.extend(scores[mode].tobytes())
        if mode != modes[0]:
            changes = stats.get("changed_per_layer", [0] * LAYERS)
            row.extend(CHANNEL_COUNTS.pack(*changes))
    check(len(row) == ROW_BYTES, "unexpected row size")
    return row


def unpack(row, modes=ALL):
    check(len(row) == ROW_BYTES, "truncated or oversized row")
    label, photo, rgb = HEADER.unpack_from(row)
    offset = HEADER.size
    data = {}
    for mode in modes:
        activation = row[offset:offset + 32]
        offset += 32
        logits = row[offset:offset + WIDTH]
        offset += WIDTH
        scores = row[offset:offset + WIDTH]
        offset += WIDTH
        changes = ()
        if mode != modes[0]:
            changes = CHANNEL_COUNTS.unpack_from(row, offset)
            offset += CHANNEL_COUNTS.size
        data[mode] = activation, logits, scores, changes
    check(offset == len(row), "extra bytes in row")
    return label, photo, rgb, data
