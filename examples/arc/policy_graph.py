#!/usr/bin/env python3
"""Run the MLAS projection comparison in a separate process to bound memory."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "mlas"))
import qfusion


def inventory(path):
    inputs, ops, inventory = qfusion.extract(path, qfusion.QWEN25)
    encoded = json.dumps(inputs, sort_keys=True, separators=(",", ":")).encode()
    return dict(projection_inputs_sha256=sha256(encoded).hexdigest(), nodes=inventory.total(),
                projections=dict(Counter(ops.values())), operators=dict(inventory))


if __name__ == "__main__":
    print(json.dumps(inventory(sys.argv[1]), sort_keys=True))
