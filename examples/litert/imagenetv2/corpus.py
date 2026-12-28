"""Fetch the authors' immutable ImageNetV2 archives and order the labeled examples."""

from collections import Counter
from dataclasses import dataclass
import hashlib
from http.client import IncompleteRead
from pathlib import Path
import re
import tarfile
import tempfile
import time
from urllib.request import urlopen


REVISION = "d626240be2538720e83103a0e1178d24aca8b12c"
BASE = f"https://huggingface.co/datasets/vaishaal/ImageNetV2/resolve/{REVISION}/"
SPLITS = {
    "matched": ("matched-frequency", 1264079360,
                "f0c37fdf925916b19ea1323cd9a2208cdb6959ba2c32eef2a7fc393835c9ca7c"),
    "threshold": ("threshold0.7", 1249906176,
                  "32142bfe998f9cfa4141be691f6a80eeb1e27b24bd532a668eb08c26d98897a2"),
    "top": ("top-images", 1245927936,
            "85e4ace30f3f0d660152062254b8759dda66267b27f7ec0fd8d5768f1073a04b"),
}
CLASSES = 1000
REPEATS = 10
TOTAL = CLASSES * REPEATS


def check(ok, message):
    if not ok:
        raise ValueError(message)


def verify(stream, size, digest, out=None):
    """Bound memory use on the gigabyte archives and reject any trailing bytes."""
    h = hashlib.sha256()
    left = size
    while left:
        block = stream.read(min(left, 2**20))
        if not block:
            raise IncompleteRead(b"", left)
        h.update(block)
        if out is not None:
            out.write(block)
        left -= len(block)
    check(not stream.read(1) and h.hexdigest() == digest, "archive size or SHA-256 mismatch")


def archive(directory: Path, split: str, offline: bool) -> Path:
    kind, size, digest = SPLITS[split]
    path = directory / f"imagenetv2-{kind}.tar.gz"
    if path.exists():
        check(path.stat().st_size == size, f"wrong size for cached {path}")
        with path.open("rb") as src:
            verify(src, size, digest)
        return path
    check(not offline, f"missing in offline cache: {path}")
    directory.mkdir(parents=True, exist_ok=True)
    for attempt in range(3):
        try:
            with tempfile.NamedTemporaryFile(dir=directory) as tmp:
                with urlopen(BASE + path.name, timeout=180) as src:
                    verify(src, size, digest, tmp)
                tmp.flush()
                try:
                    path.hardlink_to(tmp.name)
                except FileExistsError:
                    return archive(directory, split, True)
            return path
        except (OSError, IncompleteRead):
            if attempt == 2:
                raise
            time.sleep(attempt + 1)


@dataclass(frozen=True)
class Example:
    archive: Path
    offset: int
    size: int
    label: int

    def read(self):
        with self.archive.open("rb") as src:
            src.seek(self.offset)
            data = src.read(self.size)
        check(len(data) == self.size, "truncated image")
        return data


def samples(path, split):
    """The authors' files are plain tar despite the suffix. Never unpack to disk."""
    prefix = f"imagenetv2-{SPLITS[split][0]}-format-val"
    pattern = re.compile(re.escape(prefix) + r"/(0|[1-9][0-9]{0,2})/([0-9a-f]{40})\.jpeg")
    buckets = [dict() for _ in range(CLASSES)]
    with tarfile.open(path, mode="r:") as src:
        for member in src:
            if member.isdir():
                continue
            match = pattern.fullmatch(member.name)
            check(match and member.isfile() and 0 < member.size < 32 * 2**20,
                  f"unexpected archive member: {member.name}")
            label, name = match.groups()
            check(int(label) < CLASSES, "unknown class")
            bucket = buckets[int(label)]
            check(name not in bucket, "repeated member in a class")
            # ImageNetV2 is zero-based. Output 0 in the Coral model is background.
            bucket[name] = Example(path, member.offset_data, member.size, int(label) + 1)
    check(Counter(map(len, buckets)) == {REPEATS: CLASSES}, "unbalanced or incomplete archive")
    ordered = [[bucket[key] for key in sorted(bucket)] for bucket in buckets]
    return [group[k] for k in range(REPEATS) for group in ordered]
