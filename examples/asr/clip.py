"""Measure a private, single-channel speech fixture without fetching LibriSpeech."""
from common import (PARTS, ROOT, decoder, digest, extractor, features, fingerprint, masks,
                    read_json, validate)
import subprocess

from evidence import distance, save
from measure import capture, divergence
from report import weight_summary
import recognize as r


def run(cache, out, args):
    dest = args.evidence.resolve()
    validate(not dest.exists(), "choose a new evidence directory")
    info = read_json(out / "graphs.json")
    weights = weight_summary(out, info)
    against = args.against
    for part in PARTS:
        for mode in ("recode", against):
            name = f"{part}.{mode}.onnx"
            validate(name in info["models"] and digest(out / name) == info["models"][name],
                     f"missing or changed {name}")
    if against in r.CONTROL:
        validate(digest(out / "kernel.so") == info["build"]["plugin_sha256"], "plugin changed")
    subprocess.run(["lake", "--wfail", "build", "qgreedy"], check=True, cwd=ROOT)
    tok, normalize = decoder(cache)
    mask = masks(cache)
    size, x = features(args.audio, extractor(cache), formats=("FLAC", "WAV"))
    words = normalize(args.reference.read_text(encoding="utf8")).split()
    validate(words, "provide a nonempty spoken-word reference")
    traces, observed = {}, {}
    for k in ("recode", against):
        enc, prompt, step = r.sessions(cache, out, k)
        hidden = r.features_to_hidden(enc, x)
        t = r.decode(hidden, prompt, step, mask, tok, normalize)
        traces[k] = t
        observed[k] = capture(t, hidden)
        cost = distance(words, t.words)
        print(f"{k} {cost}/{len(words)} word errors ({100*cost/len(words):.3f}% WER)")
        if args.show_text:
            print(" ".join(t.words))
    event = divergence(traces[against], traces["recode"])
    print("First different token index", event["step"])
    row = dict(uid="private-clip", samples=size, features=fingerprint(x), reference=words,
               observed=observed, versus_recode={against: event})
    save(dest, [row], {"recode": weights, "graphs_sha256": digest(out / "graphs.json")})
