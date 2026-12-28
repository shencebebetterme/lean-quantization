"""Frozen Whisper assets and a transcript-blind, speaker-balanced LibriSpeech protocol."""
from collections import defaultdict
from hashlib import sha256
import io
import json
import os
import sys

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["USE_TORCH"] = "0"
os.environ["USE_TF"] = "0"
os.environ["USE_FLAX"] = "0"
os.environ.setdefault("LEAN_NUM_THREADS", "4")

import numpy as np

from evidence import BUDGET, EOS, HERE, ROOT, VOCAB, WORK
sys.path.insert(1, str(HERE.parent / "avx2"))
from assets import build, digest, fetch, write_json
from lower import validate

PINS = json.loads((HERE / "assets.json").read_text(encoding="utf-8"))
DATA = "clean/test/0000.parquet"
PARTS = ("encoder", "decoder", "decoder_with_past")
PROFILE = (24, 40, 32)
START = [50257, 50362]


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def acquire(cache, offline, *, speech_data=True, build_kit=True, source_models=True):
    groups = {"tiny", "data"} if speech_data else {"tiny"}
    pins = PINS if source_models else {k: v for k, v in PINS.items() if not k.startswith("onnx/")}
    fetch(cache, groups, pins=pins, offline=offline)
    if build_kit:
        fetch(cache, {"build"}, offline=offline)


def rank(utterance):
    return sha256(utterance.encode("ascii")).digest()


def select(rows, per_speaker):
    """Use only speaker and utterance IDs for selection. Return IDs in file order."""
    groups = defaultdict(list)
    ids = []
    for name, speaker in rows:
        validate(str(speaker) == name.split("-")[0], "speaker does not match utterance")
        groups[speaker].append(name)
        ids.append(name)
    validate(len(ids) == len(set(ids)) == 2620 and len(groups) == 40, "unexpected test-clean split")
    validate(per_speaker in (1, 8), "use 1 or 8 utterances per speaker")
    keep = {name for values in groups.values()
            for name in sorted(values, key=rank)[:per_speaker]}
    validate(len(keep) == 40*per_speaker, "incomplete speaker coverage")
    return [k for k in ids if k in keep]


def plan(cache, per_speaker=8):
    import pyarrow.parquet as pq
    values = pq.read_table(cache / DATA, columns=["id", "speaker_id"], use_threads=False)
    return select(zip(values["id"].to_pylist(), values["speaker_id"].to_pylist(), strict=True),
                  per_speaker)


def extractor(cache):
    from transformers import WhisperFeatureExtractor

    return WhisperFeatureExtractor.from_pretrained(cache, local_files_only=True)


def features(source, extract, *, formats=("FLAC",)):
    import soundfile as sf
    with sf.SoundFile(source) as audio:
        validate(audio.format in formats and audio.channels == 1 and audio.samplerate == 16000 and
                 0 < len(audio) <= 480000, "use mono 16 kHz speech of at most 30 seconds")
        pcm = audio.read(dtype="float32")
    x = extract(pcm, sampling_rate=16000, return_tensors="np").input_features
    validate(x.dtype == np.float32 and x.shape == (1, 80, 3000)
             and np.isfinite(x).all(), "invalid log-Mel features")
    return len(pcm), x


def corpus(cache, ids):
    import pyarrow.parquet as pq

    extract = extractor(cache)
    want = set(ids)
    for batch in pq.ParquetFile(cache / DATA).iter_batches(
            batch_size=16, columns=["id", "audio", "text"], use_threads=False):
        for r in batch.to_pylist():
            uid = r["id"]
            if uid not in want:
                continue
            buf = io.BytesIO(r["audio"]["bytes"])
            n, x = features(buf, extract)
            want.remove(uid)
            yield uid, r["text"], n, x
    validate(not want, "missing audio")


def decoder(cache):
    from tokenizers import Tokenizer
    from transformers.models.whisper.english_normalizer import EnglishTextNormalizer
    return Tokenizer.from_file(str(cache / "tokenizer.json")), EnglishTextNormalizer(
        read_json(cache / "normalizer.json"))


def masks(cache):
    generation = read_json(cache / "generation_config.json")
    validate(generation["eos_token_id"] == EOS and generation["decoder_start_token_id"] == START[0]
             and generation["forced_decoder_ids"] == [[1, START[1]]] and
             generation["begin_suppress_tokens"] == [220, EOS] and
             not generation["is_multilingual"], "unexpected generation profile")
    # This case admits text and EOS only. No timestamps, language codes or control tokens.
    rest = np.arange(VOCAB) > EOS
    rest[generation["suppress_tokens"]] = True
    first = rest.copy()
    first[generation["begin_suppress_tokens"]] = True
    return first, rest


def fingerprint(a):
    return sha256(a.tobytes()).hexdigest()
