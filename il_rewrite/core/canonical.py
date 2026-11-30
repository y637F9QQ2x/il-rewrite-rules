"""Width bookkeeping, associative chains, low-part narrowing and pattern spellings.

* :func:`is_consistent` checks that every operand MLIL requires to share its
  parent's width has that width (a rewrite that breaks this is discarded).
* :func:`flatten` / :func:`rebuild` turn ``a + (b + c)`` into ``[a, b, c]``
  and back, so the engine can match a rule against any part of a chain.
* :func:`narrow` pushes ``low.w(...)`` through ring and bitwise operations
  and removes the extensions it makes redundant, so that
  ``low.d(zx.q(a ^ b) + zx.q(a & b) * 2)`` becomes ``(a ^ b) + (a & b) * 2``.
  Every step is an identity of modular arithmetic (checked by the test
  suite with the equivalence checker).
* :func:`pattern_variants` lists equivalent spellings of a pattern
  (``2 * e`` / ``e << 1`` / ``e + e``, ``e - c`` / ``e + -c``, mirrored
  comparisons), so one rule matches the forms compilers actually emit.
"""

from __future__ import annotations

import itertools
from types import MappingProxyType
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

from .errors import ExprError
from .expr import (
    AC_OPS,
    COMPARISON_OPS,
    FREE_OPERAND_OPS,
    SHIFT_OPS,
    BinOp,
    Const,
    Expr,
    Op,
    Phi,
    Store,
    UnaryOp,
    iter_nodes,
)
from .limits import MAX_VARIANTS
from .pattern import value_width

__all__ = [
    "NARROW_RULE_NAME",
    "MIRRORED",
    "is_comparison",
    "is_consistent",
    "flatten",
    "rebuild",
    "narrow",
    "has_low_part",
    "pattern_variants",
    "chain_length",
]

#: Name recorded in rewrite traces for the low-part narrowing step.
NARROW_RULE_NAME = "narrow_low_part"

#: ``a OP b`` is ``b MIRRORED[OP] a``.
MIRRORED = MappingProxyType({
    Op.CMPULT: Op.CMPUGT, Op.CMPUGT: Op.CMPULT, Op.CMPULE: Op.CMPUGE, Op.CMPUGE: Op.CMPULE,
    Op.CMPSLT: Op.CMPSGT, Op.CMPSGT: Op.CMPSLT, Op.CMPSLE: Op.CMPSGE, Op.CMPSGE: Op.CMPSLE,
})

_RING_OPS = frozenset({Op.ADD, Op.SUB, Op.MUL, Op.AND, Op.OR, Op.XOR})
_MAX_SHIFT_VARIANT = 62


def is_comparison(node: Expr) -> bool:
    return isinstance(node, BinOp) and node.op in COMPARISON_OPS


def _fits(child: Expr, width: int) -> bool:
    found = value_width(child)
    return not width or not found or found == width


def is_consistent(expr: Expr) -> bool:
    """Whether every same-width operand of ``expr`` has its parent's width (or an unknown one)."""
    for node in iter_nodes(expr):
        if isinstance(node, BinOp):
            width = node.width
            if not _fits(node.left, width):
                return False
            if node.op not in SHIFT_OPS and not _fits(node.right, width):
                return False
        elif isinstance(node, UnaryOp):
            if node.op not in FREE_OPERAND_OPS and not _fits(node.expr, node.width):
                return False
        elif isinstance(node, Store):
            if not _fits(node.value, node.size * 8):
                return False
        elif isinstance(node, Phi):
            width = node.width
            if any(not _fits(item, width) for item in node.vars):
                return False
    return True


def flatten(node: Expr) -> List[Expr]:
    """Operands of the maximal ``node.op`` chain at ``node.width`` (``[node]`` if it is not one)."""
    if not isinstance(node, BinOp) or node.op not in AC_OPS:
        return [node]
    op, width = node.op, node.width
    found: List[Expr] = []
    stack = [node]
    while stack:
        item = stack.pop()
        if isinstance(item, BinOp) and item.op is op and item.width == width:
            stack.append(item.right)
            stack.append(item.left)
        else:
            found.append(item)
    return found


def chain_length(node: Expr) -> int:
    """Number of operands of the chain rooted at ``node`` (pattern nodes of width 0 count as part of it)."""
    if not isinstance(node, BinOp) or node.op not in AC_OPS:
        return 1
    op, width = node.op, node.width
    count = 0
    stack: List[Expr] = [node]
    while stack:
        item = stack.pop()
        if isinstance(item, BinOp) and item.op is op and (item.width == width or not item.width):
            stack.append(item.right)
            stack.append(item.left)
        else:
            count += 1
    return count


def rebuild(op: Op, operands: Sequence[Expr], width: int) -> Expr:
    """Left-associated chain ``((a op b) op c) ...``."""
    if not operands:
        raise ExprError("an operation chain needs at least one operand")
    result = operands[0]
    for operand in operands[1:]:
        result = BinOp(op, result, operand, width)
    return result


# ---------------------------------------------------------------------------
# low-part narrowing
# ---------------------------------------------------------------------------


def has_low_part(expr: Expr) -> bool:
    return any(isinstance(node, UnaryOp) and node.op is Op.LOW_PART for node in iter_nodes(expr))


def _low(node: Expr, width: int) -> Expr:
    """An expression equal to ``low.width(node)``, with the low part pushed as far down as is exact."""
    source = node.width
    if is_comparison(node) or not source or source < width:
        return UnaryOp(Op.LOW_PART, node, width)
    if source == width:
        return node
    if isinstance(node, Const):
        return Const(node.value, width)
    if isinstance(node, BinOp):
        if node.op in _RING_OPS:
            return BinOp(node.op, _low(node.left, width), _low(node.right, width), width)
        if node.op is Op.LSL and isinstance(node.right, Const) and node.right.value < width:
            return BinOp(Op.LSL, _low(node.left, width), node.right, width)
        return UnaryOp(Op.LOW_PART, node, width)
    if isinstance(node, UnaryOp):
        inner = node.expr
        if node.op in (Op.NOT, Op.NEG):
            return UnaryOp(node.op, _low(inner, width), width)
        if node.op in (Op.ZX, Op.SX) and inner.width and not is_comparison(inner):
            if inner.width == width:
                return inner
            if inner.width < width:
                return UnaryOp(node.op, inner, width)
            return _low(inner, width)
        if node.op is Op.LOW_PART:
            return _low(inner, width)
    return UnaryOp(Op.LOW_PART, node, width)


def narrow(expr: Expr) -> Expr:
    """``expr`` with every ``low.w(...)`` pushed down (``expr`` itself when nothing changes or a limit is hit)."""
    try:
        return _narrow(expr)
    except ExprError:
        return expr


def _narrow(node: Expr) -> Expr:
    children = node.children()
    if children:
        rebuilt = [_narrow(child) for child in children]
        if any(new is not old for new, old in zip(rebuilt, children)):
            node = node.with_children(rebuilt)
    if isinstance(node, UnaryOp) and node.op is Op.LOW_PART and node.width:
        lowered = _low(node.expr, node.width)
        if not (isinstance(lowered, UnaryOp) and lowered.op is Op.LOW_PART and lowered.expr is node.expr):
            return lowered
    return node


# ---------------------------------------------------------------------------
# pattern spellings
# ---------------------------------------------------------------------------


def _power_of_two(node: Expr) -> Optional[int]:
    if isinstance(node, Const) and node.value > 1 and node.value & (node.value - 1) == 0:
        exponent = node.value.bit_length() - 1
        if exponent <= _MAX_SHIFT_VARIANT and (not node.width or exponent < node.width):
            return exponent
    return None


def _negated(const: Const) -> Const:
    return Const(-const.value, const.width)


def _alternatives(node: Expr) -> Iterator[Expr]:
    """Spellings of ``node`` itself (its children unchanged) that compute the same value."""
    if not isinstance(node, BinOp):
        return
    op, left, right, width = node.op, node.left, node.right, node.width
    if op is Op.MUL:
        for factor, other in ((right, left), (left, right)):
            exponent = _power_of_two(factor)
            if exponent is not None:
                yield BinOp(Op.LSL, other, Const(exponent), width)
                if exponent == 1:
                    yield BinOp(Op.ADD, other, other, width)
                break
    elif op is Op.LSL and isinstance(right, Const) and not right.width and 1 <= right.value <= _MAX_SHIFT_VARIANT:
        if not width or right.value < width:
            yield BinOp(Op.MUL, left, Const(1 << right.value), width)
            if right.value == 1:
                yield BinOp(Op.ADD, left, left, width)
    elif op is Op.ADD:
        if left == right:
            yield BinOp(Op.MUL, left, Const(2), width)
            yield BinOp(Op.LSL, left, Const(1), width)
        for const, other in ((right, left), (left, right)):
            if isinstance(const, Const) and const.value:  # "x + 0" / "x - 0" are rules of their own
                yield BinOp(Op.SUB, other, _negated(const), width)
                break
    elif op is Op.SUB and isinstance(right, Const) and right.value:
        yield BinOp(Op.ADD, left, _negated(right), width)
    elif op in MIRRORED:
        yield BinOp(MIRRORED[op], right, left, width)


def _variants(node: Expr, budget: int) -> List[Expr]:
    children = node.children()
    if children:
        options = [_variants(child, budget) for child in children]
        combos: List[Expr] = []
        for combo in itertools.product(*options):
            try:
                combos.append(node.with_children(combo) if any(a is not b for a, b in zip(combo, children)) else node)
            except ExprError:
                continue
            if len(combos) >= budget:
                break
    else:
        combos = [node]
    found: Dict[Expr, None] = {}
    for item in combos:
        found.setdefault(item, None)
        for alternative in _alternatives(item):
            if len(found) >= budget:
                break
            found.setdefault(alternative, None)
        if len(found) >= budget:
            break
    return list(found)


def pattern_variants(pattern: Expr, limit: int = MAX_VARIANTS) -> Tuple[Expr, ...]:
    """``pattern`` first, then other spellings of it (at most ``limit`` in total)."""
    if limit < 1:
        return (pattern,)
    found = _variants(pattern, limit)
    ordered = [pattern] + [item for item in found if item != pattern]
    return tuple(ordered[:limit])
