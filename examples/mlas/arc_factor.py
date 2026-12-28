"""Apply the same two-channel edit with either layout of the other 167 projections."""

from copy import deepcopy
from hashlib import sha256 as digest

import numpy as np
import onnx
from onnx import helper, numpy_helper

from audit import check
from qproj import projection
from verify import sha256


def compose(source, adjacent, dest):
    """Insert exactly the Gather and reordered tensor from the one-swap graph."""
    example = onnx.load(adjacent)
    _, node, candidate = projection(example)
    gather, = [g for g in example.graph.node if node.input[0] in g.output]
    table, = [t for t in example.graph.initializer if t.name == gather.input[1]]
    check(gather.op_type == "Gather" and not gather.domain and
          {a.name: helper.get_attribute_value(a) for a in gather.attribute} == {"axis": -1},
          "unexpected local Gather")
    p = np.arange(4864, dtype="<i8")
    p[2247], p[2248] = 2248, 2247
    np.testing.assert_array_equal(numpy_helper.to_array(table), p, strict=True)
    base = onnx.load(source)
    index, target, weight = projection(base)
    original = deepcopy(weight)
    activation = target.input[0]
    check(activation == gather.input[0], "different activation source")
    np.testing.assert_array_equal(numpy_helper.to_array(original)[p],
                                  numpy_helper.to_array(candidate), strict=True)
    weight.CopyFrom(candidate)
    weight.name = original.name
    base.graph.initializer.append(table)
    target.input[0] = node.input[0]
    base.graph.node.insert(index, gather)
    onnx.save(base, dest)
    del base, target, weight
    onnx.checker.check_model(str(dest))
    # The emitted graph must reduce to its exact source after undoing these edits.
    restored = onnx.load(dest)
    i, target, weight = projection(restored)
    check(i == index+1 and restored.graph.node[index] == gather and
          restored.graph.initializer[-1] == table and target.input[0] == node.input[0],
          "wrong emitted Gather")
    np.testing.assert_array_equal(numpy_helper.to_array(weight), numpy_helper.to_array(candidate), strict=True)
    weight.CopyFrom(original)
    target.input[0] = activation
    del restored.graph.node[index]
    del restored.graph.initializer[-1]
    check(digest(restored.SerializeToString()).hexdigest() == sha256(source), "other graph edits")
