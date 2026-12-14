"""Width-aware evaluation of expressions and patterns.

Semantics, at an effective width ``w`` (a node's own width, else the width
of its context, else the evaluation width):

* arithmetic and bitwise results are reduced modulo ``2**w``;
* unsigned division/remainder by zero, and signed division/remainder by zero
  or of ``-2**(w-1)`` by ``-1``, raise :class:`~.errors.EvalError`; signed
  division truncates toward zero and the remainder takes the sign of the
  dividend (C11 6.5.5);
* shifts by ``w`` or more depend on :attr:`EvalEnv.shift_mode`: with
  ``"saturate"`` (the default) they produce 0 (``LSL``, ``LSR``) or the sign
  fill (``ASR``); with ``"modulo"`` the amount is taken modulo ``w`` first
  (the two conventions processors use); rotations always use the amount
  modulo ``w``;
* comparisons produce 0 or 1; their width is the operand width;
* ``SX``/``ZX``/``LOW_PART`` convert from the operand's width (its own width,
  else the evaluation width) to the node's width; ``BOOL_TO_INT`` gives 1
  for a non-zero operand and 0 otherwise;
* ``POPCOUNT`` counts set bits, ``LOG2`` is the index of the highest set bit
  (undefined for 0) and ``POW2`` is 1 for powers of two, else 0;
* ``W`` (:class:`~.pattern.WidthRef`) is the evaluation width;
* loads, calls and opaque nodes are uninterpreted functions: equal inputs give
  equal (randomly drawn) results within one :class:`EvalEnv`; with
  :attr:`EvalEnv.salt` set, each result is a fixed function of the salt and
  of the inputs, so two environments with the same salt agree; a phi yields
  its source at index ``EvalEnv.phi_choice`` (modulo the number of sources);
* a store evaluates to the tuple ``("store", address, value, size)``.

Symbols are looked up in ``EvalEnv.values`` under ``"?name"`` for wildcards
and ``"name"`` for variables; with an ``rng`` missing symbols are drawn at
random, without one they raise :class:`~.errors.EvalError`.
"""

from __future__ import annotations

import random
from typing import Any, Callable, Dict, Mapping, Optional, Tuple, Union

from .errors import ConfigError, EvalError
from .expr import FREE_OPERAND_OPS, SHIFT_OPS, BinOp, Call, Const, Expr, Load, Op, Opaque, Phi, Store, UnaryOp, Var
from .limits import MAX_WIDTH
from .pattern import WidthRef, Wildcard

__all__ = [
    "EvalEnv",
    "Value",
    "compile_expr",
    "evaluate",
    "effective_width",
    "binary_value",
    "unary_value",
    "SHIFT_MODES",
]

#: Conventions for shift amounts of at least the width (see the module docstring).
SHIFT_MODES = ("saturate", "modulo")

Value = Union[int, Tuple[Any, ...]]
Evaluator = Callable[["EvalEnv"], Value]


class EvalEnv:
    """Symbol values and memoised uninterpreted functions for one evaluation."""

    __slots__ = ("values", "width", "rng", "memory", "calls", "opaque", "phi_choice", "shift_mode", "salt",
                 "drawn")

    def __init__(
        self,
        values: Optional[Mapping[str, int]] = None,
        width: int = 64,
        rng: Optional[random.Random] = None,
        phi_choice: int = 0,
        shift_mode: str = "saturate",
        salt: Optional[int] = None,
    ) -> None:
        if shift_mode not in SHIFT_MODES:
            raise ConfigError(f"shift_mode must be one of {', '.join(SHIFT_MODES)}")
        self.values: Dict[str, int] = {}
        if values:
            for key, value in values.items():
                if not isinstance(key, str) or isinstance(value, bool) or not isinstance(value, int):
                    raise ConfigError("symbol values must map names to integers")
                self.values[key] = int(value)
        self.width = width
        self.rng = rng
        self.memory: Dict[Tuple[int, int], int] = {}
        self.calls: Dict[Tuple[Any, ...], int] = {}
        self.opaque: Dict[Tuple[str, str], int] = {}
        #: Random bits drawn for memoised uninterpreted values read wider than ``width``.
        self.drawn: Dict[Tuple[str, Any], int] = {}
        self.phi_choice = phi_choice
        self.shift_mode = shift_mode
        #: When set, uninterpreted results (and missing symbols) are derived from it instead of ``rng``.
        self.salt = salt

    def reset(self, phi_choice: int = 0, salt: Optional[int] = None) -> None:
        """Forget every value (reused between samples to avoid allocations)."""
        self.values.clear()
        self.memory.clear()
        self.calls.clear()
        self.opaque.clear()
        self.drawn.clear()
        self.phi_choice = phi_choice
        self.salt = salt

    def _draw(self, what: str, bits: int = 0) -> int:
        bits = max(self.width, bits)
        if self.salt is not None:
            return random.Random(f"il-rewrite-uninterpreted:{self.salt}:{what}").getrandbits(bits)
        if self.rng is None:
            raise EvalError(f"no value for {what}")
        return self.rng.getrandbits(bits)

    def _uninterpreted(self, memo: Dict[Any, int], kind: str, key: Any, bits: int, what: Callable[[], str]) -> int:
        """The memoised value of ``key``, with at least ``max(width, bits)`` random bits.

        An uninterpreted value (a load, call or opaque node) can be read wider
        than the root width (``low.d([a].q u>> 32)`` checked at 32 bits), so
        it gets every bit its reads can see.  A wider read than the first
        draws the missing high bits; the low bits, which narrower reads saw,
        stay as they were.  ``what`` describes the value (called only to draw).
        """
        bits = max(self.width, bits)
        value = memo.get(key)
        if value is None:
            value = self._draw(what(), bits)
        else:
            drawn = self.drawn.get((kind, key), self.width)
            if drawn >= bits:
                return value
            value |= self._draw(f"{what()} above bit {drawn}", bits - drawn) << drawn
        memo[key] = value
        if bits > self.width:
            self.drawn[(kind, key)] = bits
        return value

    def fresh(self, key: str) -> int:
        value = self._draw(key)
        self.values[key] = value
        return value

    def load(self, addr: int, size: int, bits: int = 0) -> int:
        """Value of memory; ``bits`` is the width it is read at (default: the load's own size)."""
        return self._uninterpreted(self.memory, "memory", (addr, size), bits or size * 8,
                                   lambda: f"memory at {addr:#x} ({size} bytes)")

    def call(self, target: int, args: Tuple[Any, ...], bits: int = 0) -> int:
        """Result of a call; ``bits`` is the width it is read at (at least the root width is drawn)."""
        return self._uninterpreted(self.calls, "call", (target,) + args, bits,
                                   lambda: f"call of {target:#x} with {args!r}")

    def opaque_value(self, text: str, tag: str, bits: int = 0) -> int:
        """Value of an opaque node; ``bits`` is the width it is read at (at least the root width is drawn)."""
        return self._uninterpreted(self.opaque, "opaque", (text, tag), bits,
                                   lambda: f"opaque {text!r} tagged {tag!r}")


def _signed(value: int, width: int) -> int:
    return value - (1 << width) if value >> (width - 1) & 1 else value


def binary_value(op: Op, a: int, b: int, width: int, shift_mode: str = "saturate") -> int:
    """``op`` applied to unsigned ``a`` and ``b`` at ``width`` bits."""
    m = (1 << width) - 1
    if shift_mode == "modulo" and op in (Op.LSL, Op.LSR, Op.ASR):
        b %= width
    if op is Op.ADD:
        return (a + b) & m
    if op is Op.SUB:
        return (a - b) & m
    if op is Op.MUL:
        return (a * b) & m
    if op is Op.AND:
        return a & b & m
    if op is Op.OR:
        return (a | b) & m
    if op is Op.XOR:
        return (a ^ b) & m
    if op is Op.DIVU or op is Op.MODU:
        if b == 0:
            raise EvalError("unsigned division by zero")
        return (a // b if op is Op.DIVU else a % b) & m
    if op is Op.DIVS or op is Op.MODS:
        sa = _signed(a & m, width)
        sb = _signed(b & m, width)
        if sb == 0:
            raise EvalError("signed division by zero")
        if sb == -1 and sa == -(1 << (width - 1)):
            raise EvalError("signed division overflow")
        quotient = abs(sa) // abs(sb)
        if (sa < 0) != (sb < 0):
            quotient = -quotient
        if op is Op.DIVS:
            return quotient & m
        return (sa - quotient * sb) & m
    if op is Op.LSL:
        return 0 if b < 0 or b >= width else (a << b) & m
    if op is Op.LSR:
        return 0 if b < 0 or b >= width else (a & m) >> b
    if op is Op.ASR:
        return (_signed(a & m, width) >> (width if b < 0 else min(b, width))) & m
    if op is Op.ROL or op is Op.ROR:
        amount = b % width
        a &= m
        if amount == 0:
            return a
        if op is Op.ROR:
            amount = width - amount
        return ((a << amount) | (a >> (width - amount))) & m
    if op is Op.CMPE:
        return int(a & m == b & m)
    if op is Op.CMPNE:
        return int(a & m != b & m)
    if op in (Op.CMPULT, Op.CMPULE, Op.CMPUGT, Op.CMPUGE):
        left, right = a & m, b & m
    else:
        left, right = _signed(a & m, width), _signed(b & m, width)
    if op is Op.CMPSLT or op is Op.CMPULT:
        return int(left < right)
    if op is Op.CMPSLE or op is Op.CMPULE:
        return int(left <= right)
    if op is Op.CMPSGT or op is Op.CMPUGT:
        return int(left > right)
    if op is Op.CMPSGE or op is Op.CMPUGE:
        return int(left >= right)
    raise EvalError(f"{op.name} is not a binary operation")


def unary_value(op: Op, a: int, width: int, operand_width: int) -> int:
    """``op`` applied to ``a`` (an ``operand_width``-bit value) producing ``width`` bits."""
    m = (1 << width) - 1
    if op is Op.NOT:
        return ~a & m
    if op is Op.NEG:
        return -a & m
    if op is Op.POPCOUNT:
        return bin(a & m).count("1") & m
    if op is Op.LOG2:
        a &= m
        if a == 0:
            raise EvalError("log2 of zero")
        return (a.bit_length() - 1) & m
    if op is Op.POW2:
        a &= m
        return int(a != 0 and a & (a - 1) == 0)
    a &= (1 << operand_width) - 1
    if op is Op.BOOL_TO_INT:
        return int(a != 0) & m
    if op is Op.SX and operand_width < width:
        return _signed(a, operand_width) & m
    if op in (Op.SX, Op.ZX, Op.LOW_PART):
        return a & m
    raise EvalError(f"{op.name} is not a unary operation")


def effective_width(expr: Expr, width: int) -> Union[int, str]:
    """Width of ``expr``'s value when evaluated at ``width`` ("store" for stores)."""
    if isinstance(expr, Store):
        return "store"
    if isinstance(expr, Load):
        return expr.size * 8 or width
    if isinstance(expr, Call):
        return width
    return expr.width or width


def _check_width(width: Any) -> int:
    if isinstance(width, bool) or not isinstance(width, int) or not 1 <= width <= MAX_WIDTH:
        raise ConfigError(f"evaluation width must be between 1 and {MAX_WIDTH} bits")
    return int(width)


def compile_expr(expr: Expr, width: int) -> Evaluator:
    """Compile ``expr`` into a function of an :class:`EvalEnv` (evaluated at ``width`` bits)."""
    width = _check_width(width)
    if not isinstance(expr, Expr):
        raise ConfigError(f"cannot evaluate {type(expr).__name__}")
    return _compile(expr, width, width)


def evaluate(expr: Expr, values: Optional[Mapping[str, int]] = None, width: int = 64, rng: Optional[random.Random] = None) -> Value:
    """Evaluate ``expr`` once; see the module docstring for the key convention of ``values``."""
    fn = compile_expr(expr, width)
    return fn(EvalEnv(values, width, rng))


def _leaf(key: str, mask_value: int) -> Evaluator:
    def leaf(env: EvalEnv) -> Value:
        value = env.values.get(key)
        if value is None:
            value = env.fresh(key)
        return value & mask_value

    return leaf


def _compile(node: Expr, ctx: int, base: int) -> Evaluator:
    if isinstance(node, Wildcard):
        return _leaf("?" + node.name, (1 << (node.width or ctx)) - 1)
    if isinstance(node, WidthRef):
        width_value = base & ((1 << ctx) - 1)
        return lambda env: width_value
    if isinstance(node, Var):
        return _leaf(node.name, (1 << (node.width or ctx)) - 1)
    if isinstance(node, Const):
        value = node.value & ((1 << (node.width or ctx)) - 1)
        return lambda env: value
    if isinstance(node, BinOp):
        return _compile_binop(node, node.width or ctx, base)
    if isinstance(node, UnaryOp):
        return _compile_unary(node, node.width or ctx, base)
    if isinstance(node, Load):
        addr = _compile(node.addr, base, base)
        size = node.size
        load_width = size * 8 or ctx
        load_mask = (1 << load_width) - 1
        return lambda env: env.load(addr(env), size, load_width) & load_mask  # type: ignore[arg-type]
    if isinstance(node, Store):
        addr = _compile(node.addr, base, base)
        stored = _compile(node.value, node.size * 8 or base, base)
        size = node.size
        return lambda env: ("store", addr(env), stored(env), size)
    if isinstance(node, Call):
        target = _compile(node.target, base, base)
        args = tuple(_compile(arg, base, base) for arg in node.args)
        call_mask = (1 << ctx) - 1
        return lambda env: env.call(target(env), tuple(arg(env) for arg in args), ctx) & call_mask  # type: ignore[arg-type]
    if isinstance(node, Phi):
        sources = tuple(_compile(item, node.width or ctx, base) for item in node.vars)
        count = len(sources)
        return lambda env: sources[env.phi_choice % count](env)
    if isinstance(node, Opaque):
        text, tag = node.text, node.tag
        opaque_width = node.width or ctx
        opaque_mask = (1 << opaque_width) - 1
        return lambda env: env.opaque_value(text, tag, opaque_width) & opaque_mask
    raise EvalError(f"cannot evaluate {type(node).__name__}")


def _compile_binop(node: BinOp, width: int, base: int) -> Evaluator:
    op = node.op
    left = _compile(node.left, width, base)
    # A shift amount has its own width (the matcher treats it as a free position too).
    right = _compile(node.right, base if op in SHIFT_OPS else width, base)
    m = (1 << width) - 1
    if op is Op.ADD:
        return lambda env: (left(env) + right(env)) & m  # type: ignore[operator]
    if op is Op.SUB:
        return lambda env: (left(env) - right(env)) & m  # type: ignore[operator]
    if op is Op.MUL:
        return lambda env: (left(env) * right(env)) & m  # type: ignore[operator]
    if op is Op.AND:
        return lambda env: left(env) & right(env) & m  # type: ignore[operator]
    if op is Op.OR:
        return lambda env: (left(env) | right(env)) & m  # type: ignore[operator]
    if op is Op.XOR:
        return lambda env: (left(env) ^ right(env)) & m  # type: ignore[operator]
    return lambda env: binary_value(op, left(env), right(env), width, env.shift_mode)  # type: ignore[arg-type]


def _compile_unary(node: UnaryOp, width: int, base: int) -> Evaluator:
    op = node.op
    m = (1 << width) - 1
    if op is Op.NOT:
        operand = _compile(node.expr, width, base)
        return lambda env: ~operand(env) & m  # type: ignore[operator]
    if op is Op.NEG:
        operand = _compile(node.expr, width, base)
        return lambda env: -operand(env) & m  # type: ignore[operator]
    if op not in FREE_OPERAND_OPS:
        operand = _compile(node.expr, width, base)
        return lambda env: unary_value(op, operand(env), width, width)  # type: ignore[arg-type]
    operand = _compile(node.expr, base, base)
    operand_width = effective_width(node.expr, base)
    if not isinstance(operand_width, int):  # pragma: no cover - stores cannot be operands
        raise EvalError("invalid operand")
    return lambda env: unary_value(op, operand(env), width, operand_width)  # type: ignore[arg-type]
