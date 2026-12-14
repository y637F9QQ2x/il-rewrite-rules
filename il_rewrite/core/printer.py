"""Render expressions, patterns and rules as DSL text.

Two modes:

* ``widths=False`` (display): widths are omitted, like Binary Ninja's own
  MLIL rendering; used for reports and comments.
* ``widths=True`` (lossless): every non-zero width is written with a ``::N``
  suffix, so ``parse_expr(format_expr(e, widths=True)) == e`` for every
  expression the parser can represent.

Rules are always printed in lossless form.
"""

from __future__ import annotations

import re
from types import MappingProxyType
from typing import Iterable, Optional, Sequence, Set, Tuple

from .expr import OP_INFO, BinOp, Call, Const, Expr, Load, Op, Opaque, Phi, Store, UnaryOp, Var
from .pattern import COMPLEMENT_OF, EQ, MASK, NE, SIZE_LETTERS, WIDTH_NAME, Constraint, WidthRef, WildConst, Wildcard, WildVar

__all__ = ["format_expr", "format_pattern", "format_constraint", "format_rule_text", "format_number", "format_name"]

_PRIMARY = 100
_UNARY = 90
_STORE = 0
_LETTERS = MappingProxyType({size: letter for letter, size in SIZE_LETTERS.items()})
_PLAIN_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(?:#[0-9]{1,10})?\Z")


def format_number(value: int) -> str:
    """Decimal below 10, lower-case hex otherwise; negative values get a '-'."""
    if value < 0:
        return "-" + format_number(-value)
    return str(value) if value < 10 else hex(value)


def format_name(name: str) -> str:
    """A variable name, back-quoted when it is not a plain identifier."""
    if _PLAIN_NAME.match(name):
        return name
    escaped = name.replace("\\", "\\\\").replace("`", "\\`")
    return f"`{escaped}`"


def format_constraint(constraint: Constraint) -> str:
    if isinstance(constraint, EQ):
        return f"eq {format_number(constraint.value)}"
    if isinstance(constraint, NE):
        return f"ne {format_number(constraint.value)}"
    if isinstance(constraint, MASK):
        return f"mask {constraint.bits}"
    if isinstance(constraint, COMPLEMENT_OF):
        return f"complement ?{constraint.other}"
    raise TypeError(f"unknown constraint {constraint!r}")


def _clarity(parent: Op, operand: Expr, minimum: int) -> int:
    """Precedence an operand needs to go without parentheses.

    Infix operands of a different precedence level inside bitwise and shift
    operators are always parenthesised, even where C would not need it:
    ``x * y & 1`` prints as ``(x * y) & 1`` (both parse identically).
    """
    parent_info = OP_INFO[parent]
    if parent_info.category in ("bitwise", "shift") and isinstance(operand, BinOp):
        info = OP_INFO[operand.op]
        if info.symbol and info.precedence != parent_info.precedence:
            return _PRIMARY
    return minimum


def _quote_string(text: str) -> str:
    return '"' + text.replace("\\", "\\\\").replace('"', '\\"') + '"'


class _Printer:
    def __init__(self, lossless: bool, declared: Optional[Iterable[str]] = None) -> None:
        self.lossless = lossless
        self.declared: Set[str] = set(declared or ())

    def render(self, node: Expr) -> str:
        return self.fmt(node)[0]

    def fmt(self, node: Expr) -> Tuple[str, int]:
        text, precedence = self.fmt_core(node)
        width = node.width
        if self.lossless and width and isinstance(node, (Var, Const, BinOp, UnaryOp, Opaque)) and not self.width_in_text(node):
            if precedence < _PRIMARY:
                text = f"({text})"
            return f"{text}::{width}", _PRIMARY
        return text, precedence

    @staticmethod
    def width_in_text(node: Expr) -> bool:
        """Function-style operations carry standard widths as a size letter."""
        if isinstance(node, BinOp) and node.op in (Op.ROL, Op.ROR):
            return node.width % 8 == 0 and node.width // 8 in _LETTERS
        if isinstance(node, UnaryOp) and OP_INFO[node.op].function:
            return node.width % 8 == 0 and node.width // 8 in _LETTERS
        return False

    def child(self, node: Expr, minimum: int) -> str:
        text, precedence = self.fmt(node)
        return f"({text})" if precedence < minimum else text

    def suffix(self, width: int) -> str:
        if width and width % 8 == 0 and width // 8 in _LETTERS:
            return "." + _LETTERS[width // 8]
        return ""

    def fmt_core(self, node: Expr) -> Tuple[str, int]:
        if isinstance(node, Wildcard):
            return self.fmt_wildcard(node), _PRIMARY
        if isinstance(node, WidthRef):
            return WIDTH_NAME, _PRIMARY
        if isinstance(node, Var):
            if self.lossless and node.name == WIDTH_NAME:
                return f"`{node.name}`", _PRIMARY  # a bare W is the matched width in rule text
            return format_name(node.name), _PRIMARY
        if isinstance(node, Const):
            text = format_number(node.value)
            return text, (_UNARY if node.value < 0 else _PRIMARY)
        if isinstance(node, BinOp):
            return self.fmt_binop(node)
        if isinstance(node, UnaryOp):
            return self.fmt_unary(node)
        if isinstance(node, Load):
            addr = self.render(node.addr)
            if node.size == 0 or node.size in _LETTERS:
                return f"[{addr}]{self.suffix(node.size * 8)}", _PRIMARY
            return f"load({addr}, {node.size})", _PRIMARY
        if isinstance(node, Store):
            addr = self.render(node.addr)
            value = self.render(node.value)
            if node.size == 0 or node.size in _LETTERS:
                return f"[{addr}]{self.suffix(node.size * 8)} = {value}", _STORE
            return f"store({addr}, {value}, {node.size})", _PRIMARY
        if isinstance(node, Call):
            items = [self.render(item) for item in node.children()]
            return f"call({', '.join(items)})", _PRIMARY
        if isinstance(node, Phi):
            items = [self.render(item) for item in node.vars]
            return f"phi({', '.join(items)})", _PRIMARY
        if isinstance(node, Opaque):
            if not self.lossless:
                return node.text, _PRIMARY
            args = [_quote_string(node.text)]
            if node.tag:
                args.append(_quote_string(node.tag))
            return f"opaque({', '.join(args)})", _PRIMARY
        raise TypeError(f"cannot format {type(node).__name__}")

    def fmt_wildcard(self, node: Wildcard) -> str:
        if node.name in self.declared:
            return f"?{node.name}"
        self.declared.add(node.name)
        width = f"::{node.width}" if node.width and self.lossless else ""
        if isinstance(node, WildVar):
            return f"?{node.name}:var{width}"
        if isinstance(node, WildConst):
            if node.constraints:
                inner = ", ".join(format_constraint(item) for item in node.constraints)
                return f"?{node.name}:const{{{inner}}}{width}"
            return f"?{node.name}:const{width}"
        return f"?{node.name}{width}"

    def fmt_binop(self, node: BinOp) -> Tuple[str, int]:
        info = OP_INFO[node.op]
        if info.function:
            left = self.render(node.left)
            right = self.render(node.right)
            return f"{info.function}{self.suffix(node.width)}({left}, {right})", _PRIMARY
        precedence = info.precedence
        left = self.child(node.left, _clarity(node.op, node.left, precedence))
        right = self.child(node.right, _clarity(node.op, node.right, precedence + 1))
        return f"{left} {info.symbol} {right}", precedence

    def fmt_unary(self, node: UnaryOp) -> Tuple[str, int]:
        info = OP_INFO[node.op]
        if info.function:
            return f"{info.function}{self.suffix(node.width)}({self.render(node.expr)})", _PRIMARY
        text, precedence = self.fmt(node.expr)
        operand = node.expr
        needs_parens = precedence < _UNARY
        if node.op is Op.NEG and isinstance(operand, Const) and operand.value >= 0 and precedence >= _PRIMARY:
            # "-5" would read back as the constant -5, not as NEG(5).
            needs_parens = True
        if needs_parens:
            text = f"({text})"
        return f"{info.symbol}{text}", _UNARY


def format_expr(expr: Expr, widths: bool = False) -> str:
    """Render ``expr`` as DSL text (see the module docstring for the modes)."""
    return _Printer(widths).render(expr)


def format_pattern(pattern: Expr, widths: bool = True, declared: Optional[Iterable[str]] = None) -> str:
    """Render a pattern; each wildcard's kind and constraints appear at its first occurrence."""
    return _Printer(widths, declared).render(pattern)


def format_rule_text(
    name: str,
    pattern: Expr,
    replacement: Expr,
    widths: Optional[Tuple[int, ...]] = None,
    guards: Sequence[Expr] = (),
) -> str:
    """Canonical ``name: pattern => replacement [where conditions] [@ widths]`` text."""
    printer = _Printer(True)
    lhs = printer.render(pattern)
    rhs = printer.render(replacement)
    text = f"{name}: {lhs} => {rhs}"
    if guards:
        text += " where " + ", ".join(printer.render(guard) for guard in guards)
    if widths:
        text += " @ " + ", ".join(str(width) for width in widths)
    return text
