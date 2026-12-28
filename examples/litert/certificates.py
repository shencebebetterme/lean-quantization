"""Bind literal Lean inputs to independently extracted parameters and runtime outputs."""

from pathlib import Path
import subprocess

from network import check

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def record(*values):
    return "⟨" + ", ".join(map(str, values)) + "⟩"


def scale(q):
    return record(q.m, q.s - 31)


def definition(name, type_name, literals):
    items = ",\n  ".join(literals)
    return f"def {name} : List {type_name} := [\n  {items}]"


def observations(scales, events):
    return (definition("scales", "Scale", map(scale, scales)) + "\n\n" +
            definition("rows", "Observation", (record(*r) for r in events)))


def rendered(file, data):
    source = (HERE / file).read_text(encoding="utf-8")
    start, end = "-- BEGIN GENERATED\n", "-- END GENERATED\n"
    check(source.count(start) == source.count(end) == 1, "missing or duplicate data delimiters")
    before, tail = source.split(start)
    _, after = tail.split(end)
    return before + start + data + "\n" + end + after


def replay(file, data, directory):
    generated = rendered(file, data)
    output = directory / file
    output.write_text(generated, encoding="utf-8")
    check(output.read_bytes() == (HERE / file).read_bytes(), f"{file} evidence drifted")
    subprocess.run(["lake", "--wfail", "build", "Quantization.LiteGraph", "Quantization.ArgMax"],
                   cwd=ROOT, check=True)
    subprocess.run(["lake", "env", "lean", "-DwarningAsError=true", output.resolve()],
                   cwd=ROOT, check=True)


def graph_data(layers):
    """Serialize every read, write and static layer bound in the classifier."""
    from network import INPUT, RGB, Add, Conv, Mean

    def port(slot, shape, zero):
        n, h, w, c = shape
        check(n == 1 and h == w, "graph certificate expects one square feature map")
        return record(slot, h, c, zero)

    input_port = port(INPUT, RGB, layers[0].iz)
    ports = {INPUT: "incoming"}
    program, means = [], []
    stem = None
    for layer in layers:
        op = layer.op
        x = ports[layer.inputs[0]]
        y = layer.output
        ports[y] = port(y, layer.shape, layer.oz)
        if isinstance(op, Conv):
            n = len(op.scales)
            desc = record(op.weights.size // n, n, layer.iz, layer.oz,
                          op.bias.min(), op.bias.max())
            if layer.index == 1:
                stem, desc = desc, "stem"
            h, w = op.weights.shape[:2] if op.depthwise else op.weights.shape[1:3]
            check(h == w, "graph certificate expects square filters")
            program.append(".conv " + record(x, y, h, op.stride, str(op.depthwise).lower(), desc))
        elif isinstance(op, Add):
            a = record(scale(op.left), scale(op.right), scale(op.out),
                       layer.iz, op.right_zp, layer.oz)
            program.append(f".add {x} {ports[layer.inputs[1]]} {y}\n    {a}")
        else:
            check(isinstance(op, Mean) and (layer.iz, layer.oz) == (-128, -128), "mean profile")
            means.append(scale(op.out))
            program.append(f".mean {x} {y} poolScale ({layer.oz})")
    mean, = means
    check(stem is not None, "missing first convolution")
    sections = [f"def incoming : Port := {input_port}",
                f"def stem : Conv := {stem}",
                f"def poolScale : Scale := {mean}",
                definition("program", "Stage", program)]
    return "\n\n".join(sections)


def model_data(layers, witness, scores):
    """Static graph, one real receptive field and four observed output rows."""
    sections = [graph_data(layers),
                f"def rgb : List Int := {[x + 128 for x in witness['patch']]}",
                f"def filterCodes : List Int := {witness['weights']}",
                f"def bias : Int := {witness['bias']}",
                f"def q : Scale := {record(witness['m'], witness['shift'] - 31)}"]
    for kind, bits in zip(("in", "weight", "out"), witness["scale_bits"], strict=True):
        sections.append(f"def {kind}Bits : Nat := {bits}")
    for name in ("source", "probe", "first", "single"):
        pairs = [f"({i}, {int(v)})" for i, v in enumerate(scores[name][0]) if v]
        sections.append(f"def {name}Codes : Row := [\n  " +
                        ",\n  ".join(", ".join(pairs[i:i+5]) for i in range(0, len(pairs), 5)) + "]")
    return "\n\n".join(sections)
