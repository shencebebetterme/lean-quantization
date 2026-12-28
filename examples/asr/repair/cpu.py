"""Portable replay of the cross-CPU exposure, stage swaps and one-bit scale experiment."""
from plan import ASR, HERE, digest, load, read, require
from evidence import WORK, sha
from kernel import check
from proof import source as asr_certificate
import argparse
from fractions import Fraction
from pathlib import Path
import struct

TARGET = "4970-29095-0002"
MODULE = "WhisperCPU"
THEOREM = "WhisperActivation.Capture.checked"
BITS = {"h": 0x3d5ff14b, "g": 0x3d5ff14f}
LADDER = ("hm4", "hm3", "hm2", "hm1", "recode", "h1", "h2", "h3", "h4")


def trace(row, key):
    return row["streams"][row["route"][key]]


def inputs(stages, scales):
    (a,), _ = load(stages)
    (b,), _ = load(scales)
    info = read(stages / "result.json")["metadata"]
    probe = read(scales / "result.json")["metadata"]
    host = next(row for row in load(ASR / "evidence")[0] if row["uid"] == TARGET)
    guest = next(row for row in load(HERE / "guest")[0] if row["uid"] == TARGET)
    require(info["guest_sha256"] == digest(HERE / "guest/result.json") and
            probe["stages_sha256"] == digest(stages / "result.json"), "different controls")
    models = read(ASR / "evidence/result.json")["metadata"]["graphs"]["models"]
    require(info["models"] == {k: v for k, v in models.items() if k.endswith(".recode.onnx")} and
            models["encoder.recode.onnx"] == probe["encoder"] and sha(probe["probe"]), "wrong exports")
    for r, g in ((a, "ggg"), (b, "g4")):
        require(all(r[k] == host[k] == guest[k] for k in ("uid", "reference", "samples", "features"))
                and trace(r, "recode")["hashes"] == trace(host, "recode")["hashes"] and
                trace(r, g)["hashes"] == trace(guest, "recode")["hashes"], "endpoint drift")
    require(info["hidden"]["cells"] == info["hidden"]["different"] == 1500*384 and
            set(a["route"]) == {"recode", "hhg", "hgh", "hgg", "ghh", "ghg", "ggh", "ggg"},
            "wrong stage inventory")
    for key in a["route"]:
        mode = "hhh" if key == "recode" else key
        marks = info["prompt"][mode[:2]]
        hashes = trace(a, key)["hashes"]
        require(set(marks) == {"raw", "cross", "self"} and all(sha(t) for t in marks.values())
                and hashes["cross"] == marks["cross"] and
                hashes["hidden"] == trace(a, "ggg" if mode[0] == "g" else "recode")["hashes"]["hidden"],
                "stage boundary mismatch")
    expected = {"x189", "y189", "s189", "z189", "m195", "m196", "m197", "y243", "z243", "m245"}
    require(set(probe["shared"]) == expected and all(sha(v) for v in probe["shared"].values()) and
            probe["zero"] == 162 and {k: v["bits"] for k, v in probe["measured"].items()} == BITS,
            "wrong upstream data")
    trials = probe["trials"]
    require(set(b["route"]) == set(trials) == set(LADDER) | {"g0", "g4"}, "incomplete scale sweep")
    for i, key in enumerate(LADDER, -4):
        require(trials[key]["bits"] == BITS["h"] + i, "wrong scale override")
    require(trials["recode"] == trials["g0"] and trials["h4"] == trials["g4"] and
            trials["g4"]["next_changed"] == len(probe["crossings"]) == 5, "unmatched next quantizer")
    return probe


def binary(x):
    packed = struct.pack("<f", x)
    require(struct.unpack("<f", packed)[0] == x, "non-binary32 score")
    return struct.unpack("<I", packed)[0]


def source(directory, probe):
    rows, stats = load(directory)
    core, names = asr_certificate(rows, stats)
    activation = (HERE / "Activation.lean").read_text()
    lines = [activation.splitlines()[0], core, activation.split("\n", 1)[1],
             "namespace WhisperActivation.Capture", "open ASR ASR.Capture Quantization",
             "set_option maxRecDepth 16384", "set_option maxHeartbeats 20000000"]
    goals, proofs = ["(type_of% ASR.Capture.checked)"], ["ASR.Capture.checked"]

    def route(k):
        return f"run{names.index(k)}"

    def add(goal, proof="by decide +kernel"):
        goals.append("(" + goal + ")")
        proofs.append(proof)

    for key in names:
        scores = trace(rows[0], key).get("versus_recode", {}).get("scores")
        if scores:
            (a, b), (c, d) = scores
            margins = [(Fraction(x)-Fraction(y))*2**20 for x, y in ((a, b), (d, c))]
            require(all(v > 0 and v.denominator == 1 for v in margins), "unrepresentable gap")
            args = [*map(binary, (a, b, c, d)), *map(int, margins)]
            add("Reversal " + " ".join(map(str, args)), "by unfold Reversal; decide +kernel")

    if probe is None:
        lines.append("def result (encoder prompt step : Bool) := match encoder, prompt, step with")
        for k in names:
            bits = ", ".join("true" if v == "g" else "false" for v in ("hhh" if k == "recode" else k))
            lines.append(f"  | {bits} => {route(k)}")
        add(f"∀ e p s : Bool, result e p s = if e then {route('ggg')} else run0",
            "by intro e p s; cases e <;> cases p <;> cases s <;> rfl")
        add(f"events {route('ggg')} run0 = [some 10] ∧ total run0 = 0 ∧ total {route('ggg')} = 1")
    else:
        trials = probe["trials"]
        crossings = []
        for item in probe["crossings"]:
            i, j, k = item["index"]
            require(i == 0 and 0 <= j < 1500 and 0 <= k < 384, "wrong crossing coordinate")

            def sample(cpu, key, name):
                params = trials[key]
                values = [item[cpu], params["next_scale"], params["next_zero"], item[name]]
                return "⟨" + ",".join(str(int(v)) for v in values) + "⟩"

            old, new = sample("host", "recode", "before"), sample("guest", "g4", "after")
            crossings.append(f"⟨{384*j+k}, {old}, {new}⟩")
        lines.append("def crossings : List Change := [" + ",\n".join(crossings) + "]")
        add("crossings.length = 5 ∧ (crossings.map Change.index).Nodup")
        add("∀ v ∈ crossings, v.Crossing", "strict _ (by decide +kernel)")
        lines += [f"def native : Nat := {int(trials['recode']['bits'])}",
                  f"def guest : Nat := {int(trials['g4']['bits'])}",
                  f"def previous : Nat := {int(trials['hm1']['bits'])}"]
        add("(native ^^^ guest) = 4 ∧ (native ^^^ previous) = 1 ∧ previous + 1 = native ∧ "
            "native + 4 = guest ∧ Head.decode32 guest - Head.decode32 native = 4 * 2^121 ∧ "
            "Head.decode32 native - Head.decode32 previous = 2^121")
        add(f"{route('g0')} = run0 ∧ {route('h4')} = {route('g4')} ∧ {route('hm1')} = {route('g4')}",
            "⟨rfl, rfl, rfl⟩")
        add(f"events {route('g4')} run0 = [some 10] ∧ total {route('g4')} = 1 ∧ total run0 = 0")
        ladder = ",".join(f"total {route(k)}" for k in LADDER)
        add(f"[{ladder}] = [0,0,1,1,0,0,1,1,1]")
    lines += ["theorem checked : " + " ∧\n    ".join(goals) + " :=",
              "  ⟨" + ",\n   ".join(proofs) + "⟩", "#print axioms checked",
              "end WhisperActivation.Capture", ""]
    return "\n".join(lines)


def prove(stages, scales, out, nanoda):
    probe = inputs(stages, scales)
    for directory, name, taps in ((stages, "Stages", None), (scales, "Scale", probe)):
        receipt = dict(table_sha256=digest(directory / "utterances.jsonl"),
                       metadata_sha256=digest(directory / "result.json"))
        result = check(MODULE+name, THEOREM, source(directory, taps), out / name, receipt,
                       directory / "verified.json", nanoda, axioms="[propext, Quot.sound]")
        print(MODULE+name, THEOREM)
        if nanoda:
            print("Nanoda", result["independent"]["declarations"], "declarations")
    print("All eight assignments track the encoder. One observed scale bit reverses step 10.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stages", type=Path, default=HERE / "stages")
    p.add_argument("--scale", type=Path, default=HERE / "scale")
    p.add_argument("--out", type=Path, default=WORK / "repair-replay/cpu")
    p.add_argument("--nanoda", action="store_true")
    a = p.parse_args()
    prove(a.stages.resolve(), a.scale.resolve(), a.out.resolve(), a.nanoda)
