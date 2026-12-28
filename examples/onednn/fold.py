"""Fold Qwen SwiGLU's output Gather into the two producing weight matrices."""

from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
import onnx
from onnx import TensorProto as T, numpy_helper as nh

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "avx2"))
from lower import DOMAIN, PREFIX, validate


@dataclass(frozen=True)
class Block:
    gate: str
    up: str
    product: str
    scale: str
    zero: str
    gathered: str
    quantized: str
    output: str
    table: str


def plan(graph):
    """Recognize the exact data flow, rejecting side exits and vector scales."""
    kernels = {n.op_type for n in graph.node if n.op_type in ("PairDnnl", "MatMulInteger")}
    validate(len(kernels) == 1, "expected one consistent matrix operation")
    kernel, = kernels
    constants = {t.name: t for t in graph.initializer}
    sources = {arg: node for node in graph.node for arg in node.output}
    uses = Counter(arg for node in graph.node for arg in node.input)
    uses.update(o.name for o in graph.output)
    validate(not set(constants).intersection(i.name for i in graph.input),
             "overridable initializers are unsupported")
    validate(not any(a.type in (a.GRAPH, a.GRAPHS) for n in graph.node for a in n.attribute),
             "nested graphs are unsupported")

    def producer(arg, op, arity, *, count=1, **attrs):
        validate(arg in sources, f"missing producer of {arg}")
        node = sources[arg]
        domain = DOMAIN if op == "PairDnnl" else ""
        validate(node.op_type == op and node.domain == domain and len(node.input) == arity
                 and node.output[0] == arg and len(node.output) == (3 if op == "DynamicQuantizeLinear" else 1)
                 and {x.name: onnx.helper.get_attribute_value(x) for x in node.attribute} == attrs,
                 f"unexpected producer of {arg}")
        if count is not None:
            validate(uses[arg] == count, f"unexpected side exit at {arg}")
        return node

    def static(name, kind, shape):
        validate(name in constants, f"expected constant {name}")
        value = nh.to_array(constants[name])
        validate(value.dtype == kind and value.shape == shape, f"unexpected shape or type of {name}")
        return value

    def projection(name, shape, *, count=1):
        node = producer(name, kernel, 4, count=count)
        _, w, _, zero = node.input
        static(w, np.int8, shape)
        validate(uses[w] == 1 and static(zero, np.int8, ()) == 0, "shared weight or nonzero B offset")
        return node

    def branch(name, count, shape):
        scaled = producer(name, "Mul", 2, count=count)
        cast = producer(scaled.input[0], "Cast", 1, to=T.FLOAT)
        factors = producer(scaled.input[1], "Mul", 2)
        scale = static(factors.input[1], np.float32, ())
        validate(np.isfinite(scale) and scale > 0, "bad weight scale")
        node = projection(cast.input[0], shape)
        x = producer(node.input[0], "Gather", 2, count=None, axis=-1)
        q = producer(x.input[0], "DynamicQuantizeLinear", 1, count=None)
        validate(node.input[2] == q.output[2] and factors.input[0] == q.output[1],
                 "inconsistent activation quantization")
        return node

    blocks = []
    for n in graph.node:
        if n.op_type != kernel or not n.name.endswith("/mlp/down_proj/MatMul_quant"):
            continue
        width, hidden = constants[n.input[1]].dims
        down = projection(n.output[0], (width, hidden), count=None)
        gather = producer(down.input[0], "Gather", 2, axis=-1)
        q = producer(gather.input[0], "DynamicQuantizeLinear", 1)
        validate(down.input[2] == q.output[2], "wrong down zero point")
        order = static(gather.input[1], np.int64, (width,))
        validate(np.array_equal(np.sort(order), np.arange(width)), "invalid down order")
        mul = producer(q.input[0], "Mul", 2)
        silu = producer(mul.input[0], "Mul", 2)
        sigmoid = producer(silu.input[1], "Sigmoid", 1)
        validate(sigmoid.input[0] == silu.input[0], "wrong SiLU input")
        gate = branch(silu.input[0], 2, (hidden, width))
        up = branch(mul.input[1], 1, (hidden, width))
        validate(gate.input[0] == up.input[0], "gate and up must share the input")
        blocks.append(Block(gate.output[0], up.output[0], q.input[0], q.output[1], q.output[2],
                            gather.output[0], q.output[0], down.output[0], gather.input[1]))
    validate(blocks and len({b.table for b in blocks}) == 1 and uses[blocks[0].table] == len(blocks),
             "expected one private, shared down order")
    return blocks


def fold(model, *, check_model=onnx.checker.check_model):
    """Return a new graph. Validate all sites before replacing any weights."""
    validate(not model.functions and not model.training_info and not model.graph.sparse_initializer,
             "expected a flat inference graph")
    blocks = plan(model.graph)
    target = onnx.ModelProto()
    target.CopyFrom(model)
    g = target.graph
    sources = {arg: node for node in g.node for arg in node.output}
    constants = {t.name: t for t in g.initializer}
    table = blocks[0].table
    order = nh.to_array(constants[table])
    for block in blocks:
        for name in (block.gate, block.up):
            b = constants[sources[name].input[1]]
            packed = np.take(nh.to_array(b), order, axis=1)
            b.CopyFrom(nh.from_array(packed, b.name))
        sources[block.output].input[0] = block.quantized
    removed = {b.gathered for b in blocks}
    for i in reversed(range(len(g.node))):
        if g.node[i].output[0] in removed:
            del g.node[i]
    for i, tensor in enumerate(g.initializer):
        if tensor.name == table:
            del g.initializer[i]
            break
    check_model(target)
    return target


def verify(source, target):
    """Check the serialized candidates independently, including untouched nodes and tensors."""
    blocks = plan(source.graph)
    table = blocks[0].table
    values = {t.name: t for t in source.graph.initializer}
    order = nh.to_array(values[table])
    producers = {x for b in blocks for x in (b.gate, b.up)}
    changed = {n.input[1] for n in source.graph.node if n.output[0] in producers}
    removed = {b.gathered: b.quantized for b in blocks}
    expected = (n for n in source.graph.node if n.output[0] not in removed)
    for a, b in zip(expected, target.graph.node, strict=True):
        if a.input and a.input[0] in removed:
            copy = onnx.NodeProto()
            copy.CopyFrom(a)
            copy.input[0] = removed[a.input[0]]
            a = copy
        validate(a == b, f"unexpected node edit {a.name}")
    expected = (t for t in source.graph.initializer if t.name != table)
    for a, b in zip(expected, target.graph.initializer, strict=True):
        if a.name in changed:
            validate(b.name == a.name and b.data_type == T.INT8
                     and np.array_equal(nh.to_array(a)[:, order], nh.to_array(b)), "changed weight")
        else:
            validate(a == b, f"unexpected tensor edit {a.name}")
    def metadata(message, exclude):
        return {key.name: val for key, val in message.ListFields() if key.name not in exclude}

    validate(metadata(source, {"graph"}) == metadata(target, {"graph"}), "changed model metadata")
    edited = {"node", "initializer"}
    validate(metadata(source.graph, edited) == metadata(target.graph, edited), "changed interface")
    counts = []
    for model in (source, target):
        counts.append(sum(n.op_type == "Gather" and n.input[1].startswith(PREFIX)
                          for n in model.graph.node))
    validate(counts[0] - counts[1] == len(blocks), "inconsistent Gather count")
    return dict(blocks=len(blocks), ordered_producers=len(changed), layout_gathers=counts,
                graph_nodes=[len(m.graph.node) for m in (source, target)],
                moved=int(np.count_nonzero(order != np.arange(len(order)))),
                order_sha256=sha256(order.astype("<i8").tobytes()).hexdigest(),
                removed_index_bytes=order.nbytes, removed_u8_per_token=len(blocks)*len(order))


def restore_standard_ops(model, *, imports=1):
    """Restore only the op registration so qorder can check exact graph serialization."""
    validate(len(model.opset_import) == imports + 1
             and model.opset_import[-1] == onnx.helper.make_opsetid(DOMAIN, 1), "wrong plugin opset")
    validate(all(n.op_type != "MatMulInteger" for n in model.graph.node), "mixed matrix registrations")
    del model.opset_import[-1]
    for node in model.graph.node:
        if node.op_type == "PairDnnl":
            validate(node.domain == DOMAIN, "wrong plugin domain")
            node.op_type = "MatMulInteger"
            node.ClearField("domain")
