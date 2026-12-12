"""Seeded random generators of expressions, patterns and rules for property tests."""

from __future__ import annotations

import random
from typing import Dict, Sequence

from il_rewrite.core.expr import BINARY_OPS, COMMUTATIVE_OPS, UNARY_OPS, BinOp, Call, Const, Expr, Load, Op, Opaque, Phi, Store, UnaryOp, Var
from il_rewrite.core.pattern import COMPLEMENT_OF, EQ, MASK, NE, WildConst, WildExpr, WildVar

WIDTHS = (0, 0, 0, 1, 8, 16, 24, 32, 64, 128)
PLAIN_NAMES = ("a", "b", "eax", "rax_1", "var_10", "s", "u", "low", "rol", "x#1", "x#12")
ODD_NAMES = ("cond:0", "a b", "a`b", "back\\slash", "é", "x#", "#y", "1st", "μ-var", "q\"uote")
OPAQUE_TEXTS = ("&var_10", "undefined", 'say "hi"', "back\\slash", "fadd(a, b)", "ünïcode")
BINARY = sorted(BINARY_OPS, key=lambda op: op.value)
UNARY = sorted(UNARY_OPS, key=lambda op: op.value)


def random_name(rng: random.Random) -> str:
    return rng.choice(PLAIN_NAMES) if rng.random() < 0.8 else rng.choice(ODD_NAMES)


def random_width(rng: random.Random, widths: bool = True) -> int:
    return rng.choice(WIDTHS) if widths else 0


def random_const(rng: random.Random, width: int) -> Const:
    if width:
        return Const(rng.getrandbits(width), width)
    choice = rng.random()
    if choice < 0.4:
        return Const(rng.randrange(-20, 20))
    if choice < 0.8:
        return Const(rng.getrandbits(rng.choice((8, 32, 64))))
    return Const(-rng.getrandbits(70))


def random_leaf(rng: random.Random, widths: bool = True) -> Expr:
    roll = rng.random()
    width = random_width(rng, widths)
    if roll < 0.5:
        return Var(random_name(rng), width)
    if roll < 0.9:
        return random_const(rng, width)
    tag = rng.choice(("", "MLIL_ADDRESS_OF", "t@3"))
    return Opaque(rng.choice(OPAQUE_TEXTS), width, tag)


def random_expr(rng: random.Random, depth: int = 5, root: bool = True, leaf=None, widths: bool = True,
                negative_shifts: bool = False) -> Expr:
    """Any concrete expression (widths arbitrary and not necessarily consistent, or all 0).

    With ``negative_shifts``, shifts sometimes get a negative width-0 constant
    as their amount (an MLIL or HLIL constant of unknown size keeps its sign).
    Without it the random stream is the same as before the option existed.
    """
    if leaf is None:
        def leaf(generator: random.Random) -> Expr:
            return random_leaf(generator, widths)

    def sub(level: int) -> Expr:
        return random_expr(rng, level, False, leaf, widths, negative_shifts)

    if depth <= 1 or rng.random() < 0.25:
        return leaf(rng)
    roll = rng.random()
    if root and roll < 0.05:
        return Store(sub(depth - 1), sub(depth - 1), rng.choice((0, 1, 4, 3)) if widths else 0)
    if roll < 0.55:
        op = rng.choice(BINARY)
        if negative_shifts and op in (Op.LSL, Op.LSR, Op.ASR) and rng.random() < 0.5:
            left = random_const(rng, rng.choice((8, 32))) if rng.random() < 0.5 else sub(depth - 1)
            return BinOp(op, left, Const(-rng.randrange(1, 70)), random_width(rng, widths))
        return BinOp(op, sub(depth - 1), sub(depth - 1), random_width(rng, widths))
    if roll < 0.75:
        return UnaryOp(rng.choice(UNARY), sub(depth - 1), random_width(rng, widths))
    if roll < 0.85:
        return Load(sub(depth - 1), rng.choice((0, 1, 2, 4, 8, 3, 16)) if widths else 0)
    if roll < 0.93:
        args = [sub(depth - 2) for _ in range(rng.randrange(3))]
        return Call(sub(depth - 1), args)
    return Phi([Var(random_name(rng), random_width(rng, widths)) for _ in range(rng.randrange(1, 4))])


class PatternFactory:
    """Random patterns whose wildcards are used consistently."""

    def __init__(self, rng: random.Random, names: Sequence[str] = ("x", "y", "z", "w"), constraints: bool = True,
                 widths: bool = True) -> None:
        self.rng = rng
        self.names = list(names)
        self.constraints = constraints
        self.widths = widths
        self.wild: Dict[str, Expr] = {}

    def wildcard(self) -> Expr:
        rng = self.rng
        name = rng.choice(self.names)
        if name in self.wild:
            return self.wild[name]
        roll = rng.random()
        if roll < 0.6:
            node: Expr = WildExpr(name)
        elif roll < 0.75:
            node = WildVar(name)
        else:
            items = []
            if self.constraints:
                for _ in range(rng.randrange(3)):
                    kind = rng.randrange(4)
                    if kind == 0:
                        items.append(EQ(rng.randrange(-4, 300)))
                    elif kind == 1:
                        items.append(NE(rng.randrange(-4, 300)))
                    elif kind == 2:
                        items.append(MASK(rng.randrange(0, 70)))
                    else:
                        partners = [other for other, value in self.wild.items() if isinstance(value, WildConst) and other != name]
                        if partners:
                            items.append(COMPLEMENT_OF(rng.choice(partners)))
            node = WildConst(name, items)
        self.wild[name] = node
        return node

    def leaf(self, rng: random.Random) -> Expr:
        return self.wildcard() if rng.random() < 0.5 else random_leaf(rng, self.widths)

    def pattern(self, depth: int = 4) -> Expr:
        while True:
            node = random_expr(self.rng, depth, True, self.leaf, self.widths)
            if node.node_count <= 200:
                return node


def typed_expr(rng: random.Random, depth: int, width: int, names: Sequence[str] = ("a", "b", "c")) -> Expr:
    """A width-consistent concrete expression (every operand has ``width``), as MLIL would produce."""
    if depth <= 1 or rng.random() < 0.2:
        if rng.random() < 0.6:
            return Var(rng.choice(names), width)
        return Const(rng.choice((0, 1, 2, -1, rng.getrandbits(width))), width)
    roll = rng.random()
    if roll < 0.75:
        op = rng.choice((Op.ADD, Op.SUB, Op.MUL, Op.AND, Op.OR, Op.XOR, Op.LSL, Op.LSR, Op.ASR, Op.ROL, Op.ROR,
                         Op.DIVU, Op.MODU, Op.DIVS, Op.MODS))
        right = typed_expr(rng, depth - 1, width, names)
        if op in (Op.LSL, Op.LSR, Op.ASR, Op.ROL, Op.ROR) and rng.random() < 0.7:
            right = Const(rng.randrange(width + 2), width)
        return BinOp(op, typed_expr(rng, depth - 1, width, names), right, width)
    if roll < 0.9:
        return UnaryOp(rng.choice((Op.NOT, Op.NEG)), typed_expr(rng, depth - 1, width, names), width)
    op = rng.choice((Op.CMPE, Op.CMPNE, Op.CMPSLT, Op.CMPULE))
    return BinOp(op, typed_expr(rng, depth - 1, width, names), typed_expr(rng, depth - 1, width, names), width)


def obfuscate(rng: random.Random, expr: Expr, width: int, rounds: int = 2) -> Expr:
    """Wrap ``expr`` in identities from the bundled packs (the result equals ``expr``)."""
    junk = Var(rng.choice(("j", "k")), width)
    for _ in range(rounds):
        choice = rng.randrange(5)
        if choice == 0:
            expr = BinOp(Op.XOR, expr, BinOp(Op.XOR, junk, junk, width), width)
        elif choice == 1:
            expr = BinOp(Op.AND, expr, BinOp(Op.OR, junk, UnaryOp(Op.NOT, junk, width), width), width)
        elif choice == 2:
            expr = BinOp(Op.OR, expr, BinOp(Op.SUB, junk, junk, width), width)
        elif choice == 3 and isinstance(expr, BinOp) and expr.op is Op.ADD:
            x, y = expr.left, expr.right
            expr = BinOp(Op.ADD, BinOp(Op.XOR, x, y, width), BinOp(Op.MUL, Const(2, width), BinOp(Op.AND, x, y, width), width), width)
        else:
            expr = BinOp(Op.XOR, expr, Const(0, width), width)
    return expr



def canonical(node: Expr) -> str:
    """Text of ``node`` with the operands of commutative operations sorted (equality modulo commutativity)."""
    if isinstance(node, BinOp) and node.op in COMMUTATIVE_OPS:
        left, right = sorted((canonical(node.left), canonical(node.right)))
        return f"({node.op.name} {left} {right} {node.width})"
    children = " ".join(canonical(child) for child in node.children())
    return f"({type(node).__name__} {node._own()!r} {children})"
