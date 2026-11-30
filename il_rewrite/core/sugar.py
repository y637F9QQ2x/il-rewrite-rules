"""Expansions of the MLIL operations the core models with its basic operations.

Binary Ninja has operations that are compositions of simpler ones: double
precision multiply and divide, carries, bit tests, variable fields and
splits, overflow tests.  The core represents each of them by its exact
expansion, so rules (and the equivalence checker) see through them:

=================  ===================================================================
operation          expansion (``S`` is the result width, ``D = 2*S``)
=================  ===================================================================
``mulu_dp(a, b)``  ``zx.D(a) * zx.D(b)`` (the result is ``D`` bits wide)
``muls_dp(a, b)``  ``sx.D(a) * sx.D(b)``
``divu_dp(a, b)``  ``low.S(a u/ zx.D(b))`` (``a`` is ``D`` bits wide)
``divs_dp(a, b)``  ``low.S(a s/ sx.D(b))``
``modu_dp(a, b)``  ``low.S(a u% zx.D(b))``
``mods_dp(a, b)``  ``low.S(a s% sx.D(b))``
``adc(a, b, c)``   ``(a + b) + zx.S(c)``
``sbb(a, b, c)``   ``(a - b) - zx.S(c)``
``rlc(a, n, c)``   ``low.S(rol((zx(c) << S) | zx(a), n))`` at ``S + 1`` bits
``rrc(a, n, c)``   ``low.S(ror((zx(c) << S) | zx(a), n))`` at ``S + 1`` bits
``test_bit(a, n)`` ``((a u>> n) & 1) != 0``
``add_overflow``   ``(((a + b) ^ a) & ((a + b) ^ b)) s< 0`` (signed overflow)
``field(x, k)``    ``low.S(x u>> 8k)`` (``low.S(x)`` for ``k == 0``)
``split(h, l)``    ``(zx.S(h) << S/2) | zx.S(l)``
=================  ===================================================================

Every function accepts width 0 ("unknown") where the expansion can still be
written without it; the parser uses that for patterns without a size suffix.
"""

from __future__ import annotations

from typing import Callable, Mapping, Tuple

from types import MappingProxyType

from .errors import ExprError
from .expr import BinOp, Const, Expr, Op, UnaryOp
from .limits import MAX_WIDTH

__all__ = [
    "mulu_dp",
    "muls_dp",
    "divu_dp",
    "divs_dp",
    "modu_dp",
    "mods_dp",
    "adc",
    "sbb",
    "rlc",
    "rrc",
    "test_bit",
    "add_overflow",
    "field",
    "split",
    "SUGAR",
]


def _double(width: int) -> int:
    if width and 2 * width > MAX_WIDTH:
        raise ExprError(f"a double-precision result would exceed {MAX_WIDTH} bits")
    return 2 * width


def _dp_mul(op: Op, a: Expr, b: Expr, width: int) -> Expr:
    return BinOp(Op.MUL, UnaryOp(op, a, width), UnaryOp(op, b, width), width)


def mulu_dp(a: Expr, b: Expr, width: int = 0) -> Expr:
    """Unsigned double-precision product; ``width`` is the (double) result width."""
    return _dp_mul(Op.ZX, a, b, width)


def muls_dp(a: Expr, b: Expr, width: int = 0) -> Expr:
    """Signed double-precision product; ``width`` is the (double) result width."""
    return _dp_mul(Op.SX, a, b, width)


def _dp_div(op: Op, extend: Op, a: Expr, b: Expr, width: int) -> Expr:
    double = _double(width)
    return UnaryOp(Op.LOW_PART, BinOp(op, a, UnaryOp(extend, b, double), double), width)


def divu_dp(a: Expr, b: Expr, width: int = 0) -> Expr:
    """Unsigned quotient of a double-width ``a`` by ``b``; ``width`` is the result width."""
    return _dp_div(Op.DIVU, Op.ZX, a, b, width)


def divs_dp(a: Expr, b: Expr, width: int = 0) -> Expr:
    return _dp_div(Op.DIVS, Op.SX, a, b, width)


def modu_dp(a: Expr, b: Expr, width: int = 0) -> Expr:
    return _dp_div(Op.MODU, Op.ZX, a, b, width)


def mods_dp(a: Expr, b: Expr, width: int = 0) -> Expr:
    return _dp_div(Op.MODS, Op.SX, a, b, width)


def adc(a: Expr, b: Expr, carry: Expr, width: int = 0) -> Expr:
    """Add with carry: ``(a + b) + zx(carry)``."""
    return BinOp(Op.ADD, BinOp(Op.ADD, a, b, width), UnaryOp(Op.ZX, carry, width), width)


def sbb(a: Expr, b: Expr, carry: Expr, width: int = 0) -> Expr:
    """Subtract with borrow: ``(a - b) - zx(carry)``."""
    return BinOp(Op.SUB, BinOp(Op.SUB, a, b, width), UnaryOp(Op.ZX, carry, width), width)


def _rotate_carry(op: Op, a: Expr, amount: Expr, carry: Expr, width: int) -> Expr:
    if not width:
        raise ExprError("rotations through the carry need a size suffix (for example rlc.d)")
    wide = width + 1
    if wide > MAX_WIDTH:
        raise ExprError(f"a rotation through the carry needs {wide} bits, more than {MAX_WIDTH}")
    value = BinOp(
        Op.OR,
        BinOp(Op.LSL, UnaryOp(Op.ZX, carry, wide), Const(width, wide), wide),
        UnaryOp(Op.ZX, a, wide),
        wide,
    )
    return UnaryOp(Op.LOW_PART, BinOp(op, value, amount, wide), width)


def rlc(a: Expr, amount: Expr, carry: Expr, width: int = 0) -> Expr:
    """Rotate left through the carry (the carry is the bit above the top bit)."""
    return _rotate_carry(Op.ROL, a, amount, carry, width)


def rrc(a: Expr, amount: Expr, carry: Expr, width: int = 0) -> Expr:
    """Rotate right through the carry."""
    return _rotate_carry(Op.ROR, a, amount, carry, width)


def test_bit(a: Expr, index: Expr, width: int = 0) -> Expr:
    """Whether bit ``index`` of ``a`` is set (``width`` is the width of ``a``)."""
    bit = BinOp(Op.AND, BinOp(Op.LSR, a, index, width), Const(1, width), width)
    return BinOp(Op.CMPNE, bit, Const(0, width), width)


test_bit.__test__ = False  # type: ignore[attr-defined]  # not a pytest test despite its name


def add_overflow(a: Expr, b: Expr, width: int = 0) -> Expr:
    """Whether ``a + b`` overflows as a signed addition (``width`` is the operand width)."""
    total = BinOp(Op.ADD, a, b, width)
    both = BinOp(Op.AND, BinOp(Op.XOR, total, a, width), BinOp(Op.XOR, total, b, width), width)
    return BinOp(Op.CMPSLT, both, Const(0, width), width)


def field(value: Expr, offset: int, width: int = 0) -> Expr:
    """``width`` bits of ``value`` starting at byte ``offset`` (little-endian numbering)."""
    if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0 or 8 * offset > MAX_WIDTH:
        raise ExprError("a field offset must be a byte count between 0 and the value width")
    if offset == 0:
        return UnaryOp(Op.LOW_PART, value, width)
    source = value.width
    return UnaryOp(Op.LOW_PART, BinOp(Op.LSR, value, Const(8 * offset, source), source), width)


def split(high: Expr, low: Expr, width: int = 0) -> Expr:
    """``high:low`` as one ``width``-bit value (each half is ``width / 2`` bits)."""
    if not width or width % 2:
        raise ExprError("split() needs an even size suffix, for example split.q(edx, eax)")
    half = width // 2
    shifted = BinOp(Op.LSL, UnaryOp(Op.ZX, high, width), Const(half, width), width)
    return BinOp(Op.OR, shifted, UnaryOp(Op.ZX, low, width), width)


#: DSL name -> (function, number of expression arguments).
SUGAR: Mapping[str, Tuple[Callable[..., Expr], int]] = MappingProxyType({
    "mulu_dp": (mulu_dp, 2),
    "muls_dp": (muls_dp, 2),
    "divu_dp": (divu_dp, 2),
    "divs_dp": (divs_dp, 2),
    "modu_dp": (modu_dp, 2),
    "mods_dp": (mods_dp, 2),
    "adc": (adc, 3),
    "sbb": (sbb, 3),
    "rlc": (rlc, 3),
    "rrc": (rrc, 3),
    "test_bit": (test_bit, 2),
    "add_overflow": (add_overflow, 2),
    "split": (split, 2),
})
