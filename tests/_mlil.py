"""Build fake MLIL functions from DSL text (test helper, independent of the adapter)."""

from __future__ import annotations

from typing import Dict, Optional

import binaryninja as bn

from il_rewrite.core.expr import BinOp, Const, Expr, Load, Op, Opaque, UnaryOp, Var
from il_rewrite.core.pattern import parse_expr

MLIL = bn.MediumLevelILOperation

_BINARY = {
    Op.ADD: MLIL.MLIL_ADD, Op.SUB: MLIL.MLIL_SUB, Op.MUL: MLIL.MLIL_MUL, Op.AND: MLIL.MLIL_AND,
    Op.OR: MLIL.MLIL_OR, Op.XOR: MLIL.MLIL_XOR, Op.LSL: MLIL.MLIL_LSL, Op.LSR: MLIL.MLIL_LSR,
    Op.ASR: MLIL.MLIL_ASR, Op.ROL: MLIL.MLIL_ROL, Op.ROR: MLIL.MLIL_ROR, Op.DIVU: MLIL.MLIL_DIVU,
    Op.DIVS: MLIL.MLIL_DIVS, Op.MODU: MLIL.MLIL_MODU, Op.MODS: MLIL.MLIL_MODS, Op.CMPE: MLIL.MLIL_CMP_E,
    Op.CMPNE: MLIL.MLIL_CMP_NE, Op.CMPSLT: MLIL.MLIL_CMP_SLT, Op.CMPULT: MLIL.MLIL_CMP_ULT,
    Op.CMPSLE: MLIL.MLIL_CMP_SLE, Op.CMPULE: MLIL.MLIL_CMP_ULE, Op.CMPSGT: MLIL.MLIL_CMP_SGT,
    Op.CMPUGT: MLIL.MLIL_CMP_UGT, Op.CMPSGE: MLIL.MLIL_CMP_SGE, Op.CMPUGE: MLIL.MLIL_CMP_UGE,
}
_UNARY = {Op.NEG: MLIL.MLIL_NEG, Op.NOT: MLIL.MLIL_NOT, Op.SX: MLIL.MLIL_SX, Op.ZX: MLIL.MLIL_ZX, Op.LOW_PART: MLIL.MLIL_LOW_PART}


class FunctionBuilder:
    """Appends statements to a fake MLIL function; expressions are DSL text with
    every operand of width ``size`` bytes unless the text says otherwise."""

    def __init__(self, address: int = 0x1000, size: int = 4) -> None:
        self.mlil = bn.MediumLevelILFunction()
        self.address = address
        self.size = size
        self.vars: Dict[str, bn.Variable] = {}

    def variable(self, name: str) -> bn.Variable:
        if name not in self.vars:
            self.vars[name] = bn.Variable(name)
        return self.vars[name]

    def _size(self, node: Expr, default: int) -> int:
        return node.width // 8 if node.width else default

    def emit(self, node: Expr, size: Optional[int] = None) -> int:
        size = self.size if size is None else size
        f = self.mlil
        if isinstance(node, Var):
            return f.var(self._size(node, size), self.variable(node.name))
        if isinstance(node, Const):
            return f.const(self._size(node, size), node.value)
        if isinstance(node, BinOp):
            width = self._size(node, size)
            return f.expr(_BINARY[node.op], self.emit(node.left, width), self.emit(node.right, width), size=width)
        if isinstance(node, UnaryOp):
            width = self._size(node, size)
            inner = size if node.op in (Op.NEG, Op.NOT) else self.size
            return f.expr(_UNARY[node.op], self.emit(node.expr, inner), size=width)
        if isinstance(node, Load):
            return f.load(node.size or size, self.emit(node.addr, 8))
        if isinstance(node, Opaque) and node.text.startswith("&"):
            return f.address_of(self.variable(node.text[1:]))
        if isinstance(node, Opaque) and node.text == "undefined":
            return f.undefined()
        raise TypeError(f"cannot emit {node!r}")

    def expr(self, text: str, size: Optional[int] = None) -> int:
        return self.emit(parse_expr(text), size)

    def _append(self, index: int) -> int:
        self.mlil.append(index)
        self.address += 4
        self.mlil.set_current_address(self.address)
        return index

    def start(self) -> None:
        self.mlil.set_current_address(self.address)

    def assign(self, name: str, text: str, size: Optional[int] = None) -> int:
        self.mlil.set_current_address(self.address)
        size = self.size if size is None else size
        return self._append(self.mlil.set_var(size, self.variable(name), self.expr(text, size)))

    def assign_index(self, name: str, index: int, size: Optional[int] = None) -> int:
        self.mlil.set_current_address(self.address)
        return self._append(self.mlil.set_var(self.size if size is None else size, self.variable(name), index))

    def store(self, addr: str, value: str, size: Optional[int] = None) -> int:
        self.mlil.set_current_address(self.address)
        size = self.size if size is None else size
        return self._append(self.mlil.store(size, self.expr(addr, 8), self.expr(value, size)))

    def ret(self, text: str) -> int:
        self.mlil.set_current_address(self.address)
        return self._append(self.mlil.ret([self.expr(text)]))

    def branch(self, text: str) -> int:
        self.mlil.set_current_address(self.address)
        return self._append(self.mlil.if_expr(self.expr(text), 1, 2))

    def call(self, target: str, *args: str) -> int:
        self.mlil.set_current_address(self.address)
        index = self.mlil.call([self.variable("result")], self.expr(target, 8), [self.expr(arg) for arg in args])
        return self._append(index)

    def finish(self) -> bn.MediumLevelILFunction:
        self.mlil.finalize()
        return self.mlil


def build(statements, address: int = 0x1000, size: int = 4) -> FunctionBuilder:
    """``statements``: list of ``("assign", name, text)``, ``("store", addr, value)``,
    ``("ret", text)``, ``("if", text)`` or ``("call", target, args...)``."""
    builder = FunctionBuilder(address, size)
    builder.start()
    for statement in statements:
        kind, *rest = statement
        if kind == "assign":
            builder.assign(*rest)
        elif kind == "store":
            builder.store(*rest)
        elif kind == "ret":
            builder.ret(*rest)
        elif kind == "if":
            builder.branch(*rest)
        elif kind == "call":
            builder.call(*rest)
        else:
            raise ValueError(kind)
    builder.finish()
    return builder
