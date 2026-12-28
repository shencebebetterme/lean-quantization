"""Compile the exact exception set as a PRO-INT stem with no gathers."""

from hashlib import sha256
import struct

import numpy as np
from tosa_tools import tosa_serializer as ser

import artifact
import sparse_core
from cpu import compile_program
from lowering import I32
from network import Scale, check
from stem import Partition


class Sparse(Partition):
    def __init__(self, constants):
        super().__init__("integer", None, None)
        self.constants = constants

    def correct(self, x, scales, shape, oz):
        value = self.rescale(x, shape, scales, oz=oz)
        base = self.rescale(value, shape, [Scale(1 << 30, 30)], iz=oz)
        a, b, direction = (self.const(np.asarray(values).reshape(1, 1, 1, 32), I32)
                           for values in self.constants)
        one = self.op("Equal", ser.Op.EQUAL, [x, a], shape, ser.DType.BOOL)
        two = self.op("Equal", ser.Op.EQUAL, [x, b], shape, ser.DType.BOOL)
        hit = self.op("LogicalOr", ser.Op.LOGICAL_OR, [one, two], shape, ser.DType.BOOL)
        fixed = self.op("Add", ser.Op.ADD, [base, direction], shape, I32)
        return self.op("Select", ser.Op.SELECT, [hit, fixed, base], shape, I32)


def program(rt):
    params, rows, _ = artifact.inputs()
    check(rt.table.tolist() == rows, "different threshold table")
    constants = sparse_core.sparse(params, rows)
    graph = Sparse(constants).serialize([rt.layer], taps=True)
    check(sha256(graph).hexdigest() == sparse_core.TOSA, "changed sparse TOSA graph")
    check(sparse_core.constants() == constants, "different sparse MLIR constants")
    for values in constants:
        check(graph.count(struct.pack("<32i", *values)) == 1, "missing sparse TOSA constant")
    return graph


def verify(path):
    check((path / "model.mlir").read_bytes() == sparse_core.canonical(), "changed sparse MLIR")
    check(sha256((path / "model.tosa").read_bytes()).hexdigest() == sparse_core.TOSA,
          "changed sparse TOSA file")


def build(rt, path):
    compile_program(path, program(rt))
    verify(path)
