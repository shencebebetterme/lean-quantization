"""Byte layout and invariants for the ImageNetV2 replay. Standard library only."""

from hashlib import sha256
from pathlib import Path
import struct

from corpus import CLASSES, check


HERE = Path(__file__).resolve().parent
DEPLOYMENTS = ("first", "single", "double", "portable")
CORRECTED = ("double", "portable")
ALL = ("source", *DEPLOYMENTS)
WIDTH = CLASSES + 1
LAYERS = 64
HEADER = struct.Struct("<H32s32s")
CHANNEL_COUNTS = struct.Struct("<64I")
ROW_BYTES = HEADER.size + len(ALL) * (32 + 2 * WIDTH) + len(DEPLOYMENTS) * CHANNEL_COUNTS.size


def pack(label, photo, rgb, results, logits, scores):
    row = bytearray(HEADER.pack(label, sha256(photo).digest(), sha256(rgb).digest()))
    for mode in ALL:
        stats = results[mode]
        row.extend(bytes.fromhex(stats["activations_sha256"]))
        row.extend(logits[mode].tobytes())
        row.extend(scores[mode].tobytes())
        if mode != "source":
            changes = stats.get("changed_per_layer", [0] * LAYERS)
            row.extend(CHANNEL_COUNTS.pack(*changes))
    check(len(row) == ROW_BYTES, "unexpected row size")
    return row


def unpack(row):
    check(len(row) == ROW_BYTES, "truncated or oversized row")
    label, photo, rgb = HEADER.unpack_from(row)
    offset = HEADER.size
    data = {}
    for mode in ALL:
        activation = row[offset:offset + 32]
        offset += 32
        logits = row[offset:offset + WIDTH]
        offset += WIDTH
        scores = row[offset:offset + WIDTH]
        offset += WIDTH
        changes = ()
        if mode != "source":
            changes = CHANNEL_COUNTS.unpack_from(row, offset)
            offset += CHANNEL_COUNTS.size
        data[mode] = activation, logits, scores, changes
    check(offset == len(row), "extra bytes in row")
    return label, photo, rgb, data
