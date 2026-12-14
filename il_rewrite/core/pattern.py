"""Patterns: expression trees with wildcards, and the text DSL that writes them.

A pattern is an ordinary :class:`~.expr.Expr` tree whose leaves may be
wildcards:

* :class:`WildExpr` (``?x``) matches any expression,
* :class:`WildVar` (``?x:var``) matches only a variable,
* :class:`WildConst` (``?c:const``) matches only a constant, optionally
  restricted by constraints: :class:`EQ`, :class:`NE`, :class:`MASK` and
  :class:`COMPLEMENT_OF`.

Any wildcard may carry a width (``?x::32``); it then matches only
expressions of that width.  A wildcard name used more than once must match
structurally equal sub-expressions each time.

Inside a rule, the replacement and the ``where`` clause may also use
:class:`WidthRef` (written ``W``: the width of the matched expression) and
the constant helpers ``popcount``, ``log2`` and ``pow2``.

DSL summary (C precedence, all binary operators left-associative)::

    ?x  ?x:var  ?c:const  ?c:const{ne 0, mask 8}  ?d:const{complement ?c}
    eax  `odd name`  eax#3            variables (#N = SSA version)
    5  0x10  0b101  0o17  -1          constants (a leading '-' folds into the literal)
    ~a  -a                            NOT, NEG
    *  u/  s/  u%  s%                 multiplicative
    +  -                              additive
    <<  u>>  s>>                      shifts
    s<  u<  s<=  u<=  s>  u>  s>=  u>=
    ==  !=
    &   then ^   then |               bitwise (lowest)
    rol(a, n)  ror(a, n)  sx(a)  zx(a)  low(a)  with optional size suffix: sx.q(a)
    [addr]  [addr].d  load(addr, 4)   loads (.b .w .d .q .t .o = 1 2 4 8 10 16 bytes)
    [addr].d = value  store(addr, value, 4)   stores (pattern root only)
    call(target, arg...)  phi(a, b...)  opaque("text")
    bool_to_int(a)  mulu_dp(a, b)  field.b(x, 1)  split.q(h, l) ...   (see sugar.py)
    e::32  ?x::32                     explicit width in bits (lossless form)

    rule:  [name:] pattern => replacement [where cond, cond...] [@ widths]
    W  popcount(e)  log2(e)  pow2(e)  (replacement and where clause only)

Ambiguous C spellings (``<``, ``>>``, ``/``, ``%``...) are rejected with a hint
instead of silently picking signed or unsigned semantics.
"""

from __future__ import annotations

from types import MappingProxyType
from typing import Any, Dict, Iterable, List, Mapping, NamedTuple, Optional, Sequence, Tuple

from .errors import ExprError, ParseError, PatternError
from .expr import (
    COMPARISON_OPS,
    META_OPS,
    OP_INFO,
    BinOp,
    Call,
    Const,
    Expr,
    Load,
    Op,
    Opaque,
    Phi,
    Store,
    UnaryOp,
    Var,
    _check_int,
    _check_text,
    iter_nodes,
    mask,
)
from .lexer import IDENT_CHARS, IDENT_START, Token, line_col, tokenize
from .limits import (
    MAX_CONSTRAINTS,
    MAX_GUARDS,
    MAX_LOAD_SIZE,
    MAX_PARSE_DEPTH,
    MAX_PATTERN_NODES,
    MAX_RULE_NAME,
    MAX_RULE_WIDTHS,
    MAX_WIDTH,
    MAX_WILDCARD_NAME,
)
from .sugar import SUGAR
from .sugar import field as _field

__all__ = [
    "PatternExpr",
    "Constraint",
    "EQ",
    "NE",
    "COMPLEMENT_OF",
    "MASK",
    "Wildcard",
    "WildExpr",
    "WildVar",
    "WildConst",
    "WidthRef",
    "RuleParts",
    "SIZE_LETTERS",
    "FUNCTION_NAMES",
    "parse_pattern",
    "parse_expr",
    "parse_rule_parts",
    "validate_pattern",
    "wildcards",
    "wildcard_counts",
    "is_valid_rule_name",
    "is_concrete",
    "value_width",
]

#: A pattern is an expression tree that may contain wildcards.
PatternExpr = Expr

_set = object.__setattr__

#: Size suffix letters (bytes), as Binary Ninja prints them.
SIZE_LETTERS: Mapping[str, int] = MappingProxyType({"b": 1, "w": 2, "d": 4, "q": 8, "t": 10, "o": 16})
_FUNCTIONS = MappingProxyType({
    "rol": ("binop", Op.ROL),
    "ror": ("binop", Op.ROR),
    "sx": ("unop", Op.SX),
    "zx": ("unop", Op.ZX),
    "low": ("unop", Op.LOW_PART),
    "bool_to_int": ("unop", Op.BOOL_TO_INT),
    "popcount": ("unop", Op.POPCOUNT),
    "log2": ("unop", Op.LOG2),
    "pow2": ("unop", Op.POW2),
    "load": ("load", None),
    "store": ("store", None),
    "call": ("call", None),
    "phi": ("phi", None),
    "opaque": ("opaque", None),
    "field": ("field", None),
    **{name: ("sugar", None) for name in SUGAR},
})
FUNCTION_NAMES = frozenset(_FUNCTIONS)
_SIZED_FUNCTIONS = frozenset({
    "rol", "ror", "sx", "zx", "low", "bool_to_int", "popcount", "log2", "pow2", "load", "store", "field",
}) | frozenset(SUGAR)
_META_NAMES = frozenset(name for name, (_, op) in _FUNCTIONS.items() if op in META_OPS)
#: The identifier that stands for the matched width inside a rule's replacement and where clause.
WIDTH_NAME = "W"
WHERE_KEYWORD = "where"
_INFIX = MappingProxyType({info.symbol: (op, info.precedence) for op, info in OP_INFO.items() if info.arity == 2 and info.symbol})


def _check_wild_name(name: Any) -> str:
    if not isinstance(name, str) or not name:
        raise ExprError("wildcard name must be a non-empty string")
    if len(name) > MAX_WILDCARD_NAME:
        raise ExprError(f"wildcard name is longer than {MAX_WILDCARD_NAME} characters")
    if name[0] not in IDENT_START or any(char not in IDENT_CHARS for char in name):
        raise ExprError(f"invalid wildcard name {name!r}")
    return name


def is_valid_rule_name(name: Any) -> bool:
    """Whether ``name`` is a dotted identifier such as ``mba.add_or_and``."""
    if not isinstance(name, str) or not 0 < len(name) <= MAX_RULE_NAME:
        return False
    for part in name.split("."):
        if not part or part[0] not in IDENT_START or any(char not in IDENT_CHARS for char in part):
            return False
    return True


# ---------------------------------------------------------------------------
# constraints
# ---------------------------------------------------------------------------


class Constraint:
    """A condition on the constant bound to a :class:`WildConst`."""

    __slots__ = ()
    _ORDER = 0

    def check(self, const: Const, bindings: Mapping[str, Expr]) -> Optional[bool]:
        """``True``/``False``, or ``None`` while a referenced wildcard is still unbound."""
        raise NotImplementedError

    def references(self) -> Tuple[str, ...]:
        """Names of other wildcards this constraint depends on."""
        return ()

    def _key(self) -> tuple:
        raise NotImplementedError

    def sort_key(self) -> tuple:
        return (self._ORDER,) + self._key()

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError(f"{type(self).__name__} objects are immutable")

    def __eq__(self, other: object) -> bool:
        if type(self) is not type(other):
            return NotImplemented
        return self._key() == other._key()  # type: ignore[attr-defined]

    def __ne__(self, other: object) -> bool:
        result = self.__eq__(other)
        return result if result is NotImplemented else not result

    def __hash__(self) -> int:
        return hash((type(self).__name__,) + self._key())

    def __repr__(self) -> str:
        return f"{type(self).__name__}({', '.join(repr(item) for item in self._key())})"

    def __reduce__(self) -> tuple:
        return (type(self), self._key())


def _const_equals(const: Const, value: int) -> bool:
    if const.width:
        return const.value == value & mask(const.width)
    return const.value == value


def _check_constraint_value(value: Any) -> int:
    try:
        value = _check_int(value, "constraint value")
    except ExprError as exc:
        raise PatternError(str(exc)) from None
    if value.bit_length() > MAX_WIDTH:
        raise PatternError(f"constraint value does not fit in {MAX_WIDTH} bits")
    return value


class EQ(Constraint):
    """The constant equals ``value`` (compared modulo its width)."""

    __slots__ = ("value",)
    _ORDER = 0

    def __init__(self, value: int) -> None:
        _set(self, "value", _check_constraint_value(value))

    def check(self, const: Const, bindings: Mapping[str, Expr]) -> Optional[bool]:
        return _const_equals(const, self.value)

    def _key(self) -> tuple:
        return (self.value,)


class NE(Constraint):
    """The constant differs from ``value`` (compared modulo its width)."""

    __slots__ = ("value",)
    _ORDER = 1

    def __init__(self, value: int) -> None:
        _set(self, "value", _check_constraint_value(value))

    def check(self, const: Const, bindings: Mapping[str, Expr]) -> Optional[bool]:
        return not _const_equals(const, self.value)

    def _key(self) -> tuple:
        return (self.value,)


class MASK(Constraint):
    """The constant fits in the low ``bits`` bits: ``0 <= value < 2**bits``."""

    __slots__ = ("bits",)
    _ORDER = 2

    def __init__(self, bits: int) -> None:
        bits = _check_constraint_value(bits)
        if not 0 <= bits <= MAX_WIDTH:
            raise PatternError(f"mask width must be between 0 and {MAX_WIDTH}, got {bits}")
        _set(self, "bits", bits)

    def check(self, const: Const, bindings: Mapping[str, Expr]) -> Optional[bool]:
        return 0 <= const.value and const.value >> self.bits == 0

    def _key(self) -> tuple:
        return (self.bits,)


class COMPLEMENT_OF(Constraint):  # noqa: N801 - name fixed by the specification
    """The constant is the bitwise complement of the constant bound to ``other``."""

    __slots__ = ("other",)
    _ORDER = 3

    def __init__(self, other: str) -> None:
        if isinstance(other, str) and other.startswith("?"):
            other = other[1:]
        try:
            other = _check_wild_name(other)
        except ExprError as exc:
            raise PatternError(str(exc)) from None
        _set(self, "other", other)

    def check(self, const: Const, bindings: Mapping[str, Expr]) -> Optional[bool]:
        partner = bindings.get(self.other)
        if partner is None:
            return None
        if not isinstance(partner, Const):
            return False
        width = const.width or partner.width
        if width:
            return const.value == (~partner.value) & mask(width)
        return const.value == ~partner.value

    def references(self) -> Tuple[str, ...]:
        return (self.other,)

    def _key(self) -> tuple:
        return (self.other,)


# ---------------------------------------------------------------------------
# wildcards
# ---------------------------------------------------------------------------


def _check_wild_width(width: Any) -> int:
    if isinstance(width, bool) or not isinstance(width, int) or not 0 <= width <= MAX_WIDTH:
        raise ExprError(f"wildcard width must be between 0 and {MAX_WIDTH} bits")
    return int(width)


def value_width(expr: Expr) -> int:
    """Width of the value ``expr`` produces; 0 for comparisons (a boolean takes its consumer's width)."""
    if isinstance(expr, BinOp) and expr.op in COMPARISON_OPS:
        return 0
    return expr.width


class Wildcard(Expr):
    """Base class of pattern wildcards; a non-zero ``width`` restricts what they match."""

    __slots__ = ("name", "width")
    _PHI_SOURCE = True
    KIND = "expr"

    def __init__(self, name: str, width: int = 0) -> None:
        if type(self) is Wildcard:
            raise TypeError("Wildcard is abstract; use WildExpr, WildVar or WildConst")
        _set(self, "name", _check_wild_name(name))
        _set(self, "width", _check_wild_width(width))
        self._finish(self._own(), ())

    def accepts(self, expr: Expr) -> bool:
        """Whether this wildcard's kind and width admit ``expr`` (constraints aside).

        A comparison has no value width of its own (its boolean result takes
        the width of its consumer), so it is accepted at any width.
        """
        if not self.width:
            return True
        if isinstance(expr, BinOp) and expr.op in COMPARISON_OPS:
            return True
        return expr.width == self.width

    def _own(self) -> tuple:
        return (self.name, self.width)

    def _args(self) -> tuple:
        return (self.name, self.width)

    def _repr_args(self) -> tuple:
        return (self.name, self.width) if self.width else (self.name,)


class WildExpr(Wildcard):
    """``?x``: matches any expression."""

    __slots__ = ()
    KIND = "expr"


class WildVar(Wildcard):
    """``?x:var``: matches a variable."""

    __slots__ = ()
    KIND = "var"

    def accepts(self, expr: Expr) -> bool:
        return isinstance(expr, Var) and super().accepts(expr)


class WildConst(Wildcard):
    """``?c:const{...}``: matches a constant that satisfies every constraint."""

    __slots__ = ("constraints",)
    KIND = "const"

    def __init__(self, name: str, constraints: Iterable[Constraint] = (), width: int = 0) -> None:
        if isinstance(constraints, (str, bytes)) or not hasattr(constraints, "__iter__"):
            raise ExprError("constraints must be a sequence of Constraint objects")
        unique: Dict[Constraint, None] = {}
        for item in constraints:
            if not isinstance(item, Constraint):
                raise ExprError(f"constraint must be a Constraint, not {type(item).__name__}")
            unique[item] = None
            if len(unique) > MAX_CONSTRAINTS:
                raise ExprError(f"a wildcard may have at most {MAX_CONSTRAINTS} constraints")
        _set(self, "constraints", tuple(sorted(unique, key=lambda c: c.sort_key())))
        super().__init__(name, width)
        for item in self.constraints:
            if self.name in item.references():
                raise ExprError(f"?{self.name} cannot be constrained by itself")

    def accepts(self, expr: Expr) -> bool:
        return isinstance(expr, Const) and super().accepts(expr)

    def _own(self) -> tuple:
        return (self.name, self.constraints, self.width)

    def _args(self) -> tuple:
        return (self.name, self.constraints, self.width)

    def _repr_args(self) -> tuple:
        if self.width:
            return (self.name, list(self.constraints), self.width)
        return (self.name, list(self.constraints)) if self.constraints else (self.name,)


class WidthRef(Expr):
    """``W``: the width in bits of the expression a rule matched.

    Only meaningful in the replacement and the ``where`` clause of a rule;
    the engine substitutes the matched width before anything is evaluated.
    """

    __slots__ = ()

    def __init__(self) -> None:
        self._finish((), ())


_KINDS = MappingProxyType({"expr": WildExpr, "var": WildVar, "const": WildConst})


def wildcards(pattern: Expr) -> Dict[str, Wildcard]:
    """Wildcards of ``pattern`` by name, in order of first (pre-order) appearance."""
    found: Dict[str, Wildcard] = {}
    for node in iter_nodes(pattern):
        if isinstance(node, Wildcard) and node.name not in found:
            found[node.name] = node
    return found


def wildcard_counts(pattern: Expr) -> Dict[str, int]:
    """Number of occurrences of each wildcard name."""
    counts: Dict[str, int] = {}
    for node in iter_nodes(pattern):
        if isinstance(node, Wildcard):
            counts[node.name] = counts.get(node.name, 0) + 1
    return counts


def is_concrete(expr: Expr) -> bool:
    """Whether ``expr`` contains no wildcard."""
    return not any(isinstance(node, Wildcard) for node in iter_nodes(expr))


def validate_pattern(pattern: Any) -> Dict[str, Wildcard]:
    """Check a pattern's internal consistency; return its wildcards.

    Raises :class:`~.errors.PatternError` if a wildcard name is used with
    different kinds, widths or constraints, a complement constraint names
    something other than a constant wildcard of the same pattern, or the
    pattern is larger than :data:`~.limits.MAX_PATTERN_NODES`.
    """
    if not isinstance(pattern, Expr):
        raise PatternError(f"pattern must be an expression, not {type(pattern).__name__}")
    if pattern.node_count > MAX_PATTERN_NODES:
        raise PatternError(f"pattern has more than {MAX_PATTERN_NODES} nodes")
    found: Dict[str, Wildcard] = {}
    for node in iter_nodes(pattern):
        if isinstance(node, Wildcard):
            seen = found.get(node.name)
            if seen is None:
                found[node.name] = node
            elif seen != node:
                raise PatternError(f"wildcard ?{node.name} is used with different kinds, widths or constraints")
    for node in found.values():
        if isinstance(node, WildConst):
            for constraint in node.constraints:
                for ref in constraint.references():
                    target = found.get(ref)
                    if not isinstance(target, WildConst):
                        raise PatternError(f"?{node.name}: complement target ?{ref} is not a constant wildcard of this pattern")
    return found


# ---------------------------------------------------------------------------
# parser
# ---------------------------------------------------------------------------


class RuleParts(NamedTuple):
    """The pieces of a parsed rule line."""

    name: Optional[str]
    pattern: Expr
    replacement: Expr
    widths: Optional[Tuple[int, ...]]
    guards: Tuple[Expr, ...] = ()


class _Slot(Expr):
    """Placeholder for a wildcard occurrence while its declaration is being collected."""

    __slots__ = ("name",)
    _PHI_SOURCE = True

    def __init__(self, name: str) -> None:
        _set(self, "name", name)
        self._finish((name,), ())

    def _own(self) -> tuple:
        return (self.name,)

    def _args(self) -> tuple:
        return (self.name,)


class _Decl:
    __slots__ = ("kind", "constraints", "token", "width")

    def __init__(self, kind: Optional[str], constraints: List[Constraint], token: Token) -> None:
        self.kind = kind
        self.constraints = constraints
        self.token = token
        self.width = 0


_SIDE_NAMES = MappingProxyType({"rhs": "the replacement", "guard": "a where clause"})


class _Parser:
    def __init__(self, text: Any, allow_wildcards: bool = True) -> None:
        self.text = text if isinstance(text, str) else ""
        self.tokens = tokenize(text)
        self.index = 0
        self.depth = 0
        self.allow_wildcards = allow_wildcards
        self.side = "pattern"
        self.rule_mode = False
        self.decls: Dict[str, _Decl] = {}

    # -- token helpers -------------------------------------------------------

    def peek(self, ahead: int = 0) -> Token:
        return self.tokens[min(self.index + ahead, len(self.tokens) - 1)]

    def advance(self) -> Token:
        token = self.peek()
        if token.kind != "eof":
            self.index += 1
        return token

    def at(self, text: str, ahead: int = 0) -> bool:
        token = self.peek(ahead)
        return token.kind == "op" and token.text == text

    def at_keyword(self, word: str) -> bool:
        token = self.peek()
        return token.kind == "ident" and token.value == word

    def fail(self, message: str, token: Optional[Token] = None) -> ParseError:
        token = token if token is not None else self.peek()
        line, column = line_col(self.text, token.pos)
        return ParseError(message, token.pos, line, column)

    def expect(self, text: str) -> Token:
        if not self.at(text):
            found = self.peek()
            shown = "end of input" if found.kind == "eof" else repr(found.text)
            raise self.fail(f"expected {text!r}, found {shown}", found)
        return self.advance()

    def expect_end(self) -> None:
        token = self.peek()
        if token.kind != "eof":
            if token.kind == "op" and token.text == "=>":
                raise self.fail("unexpected '=>' (a pattern cannot contain a rule arrow)", token)
            raise self.fail(f"unexpected {token.text!r} after the expression", token)

    def enter(self, token: Token) -> None:
        self.depth += 1
        if self.depth > MAX_PARSE_DEPTH:
            raise self.fail(f"expression is nested more than {MAX_PARSE_DEPTH} levels deep", token)

    def leave(self) -> None:
        self.depth -= 1

    def build(self, factory: Any, *args: Any, token: Token) -> Expr:
        try:
            return factory(*args)
        except (ExprError, PatternError) as exc:
            raise self.fail(str(exc), token) from None

    # -- entry points ----------------------------------------------------------

    def parse_single(self) -> Expr:
        node = self.top()
        self.expect_end()
        table = self.finish_declarations()
        return self.resolve(node, table)

    def parse_rule(self) -> RuleParts:
        self.rule_mode = True
        name = self.rule_name()
        self.side = "lhs"
        start = self.peek()
        if start.kind == "eof":
            raise self.fail("empty rule", start)
        lhs = self.top()
        if not self.at("=>"):
            found = self.peek()
            shown = "end of input" if found.kind == "eof" else repr(found.text)
            raise self.fail(f"expected '=>' between pattern and replacement, found {shown}", found)
        arrow = self.advance()
        self.side = "rhs"
        if self.peek().kind == "eof":
            raise self.fail("missing replacement after '=>'", arrow)
        rhs = self.top()
        guards = self.where_clause() if self.at_keyword(WHERE_KEYWORD) else []
        widths = self.width_list() if self.at("@") else None
        self.expect_end()
        table = self.finish_declarations()
        pattern = self.resolve(lhs, table)
        replacement = self.resolve(rhs, table)
        resolved = tuple(self.resolve(guard, table) for guard in guards)
        return RuleParts(name, pattern, replacement, widths, resolved)

    def where_clause(self) -> List[Expr]:
        keyword = self.advance()
        self.side = "guard"
        guards: List[Expr] = []
        while True:
            if self.peek().kind == "eof" or self.at("@"):
                raise self.fail("expected a condition after 'where'", self.peek())
            guards.append(self.binary(1))
            if len(guards) > MAX_GUARDS:
                raise self.fail(f"a where clause may have at most {MAX_GUARDS} conditions", keyword)
            if not self.at(","):
                break
            self.advance()
        return guards

    def rule_name(self) -> Optional[str]:
        if self.peek().kind != "ident":
            return None
        ahead = 0
        while self.at(".", ahead + 1) and self.peek(ahead + 2).kind == "ident":
            ahead += 2
        if not self.at(":", ahead + 1):
            return None
        first = self.peek()
        parts = [self.advance().text]
        while self.at("."):
            self.advance()
            parts.append(self.advance().text)
        self.advance()  # ':'
        name = ".".join(parts)
        if not is_valid_rule_name(name):
            raise self.fail(f"invalid rule name {name!r}", first)
        return name

    def width_list(self) -> Tuple[int, ...]:
        self.advance()  # '@'
        widths: List[int] = []
        while True:
            token = self.peek()
            if token.kind != "num":
                raise self.fail("expected a width in bits after '@'", token)
            self.advance()
            if not 1 <= token.value <= MAX_WIDTH:
                raise self.fail(f"rule width must be between 1 and {MAX_WIDTH} bits", token)
            if token.value not in widths:
                widths.append(token.value)
                if len(widths) > MAX_RULE_WIDTHS:
                    raise self.fail(f"a rule may list at most {MAX_RULE_WIDTHS} widths", token)
            if not self.at(","):
                break
            self.advance()
        return tuple(sorted(widths))

    # -- declarations ------------------------------------------------------------

    def declare(self, name: str, kind: Optional[str], constraints: List[Constraint], token: Token) -> None:
        if self.side in _SIDE_NAMES:
            if kind is not None or constraints:
                raise self.fail(f"wildcard kinds and constraints belong in the pattern, not in {_SIDE_NAMES[self.side]}", token)
            if name not in self.decls:
                raise self.fail(f"wildcard ?{name} is not bound by the pattern", token)
            return
        decl = self.decls.get(name)
        if decl is None:
            self.decls[name] = _Decl(kind, list(constraints), token)
            return
        if kind is not None:
            if decl.kind is None:
                decl.kind = kind
            elif decl.kind != kind:
                raise self.fail(f"wildcard ?{name} is declared both as {decl.kind} and as {kind}", token)
        for constraint in constraints:
            if constraint not in decl.constraints:
                decl.constraints.append(constraint)
        if len(decl.constraints) > MAX_CONSTRAINTS:
            raise self.fail(f"a wildcard may have at most {MAX_CONSTRAINTS} constraints", token)

    def declare_width(self, name: str, width: int, token: Token) -> None:
        decl = self.decls[name]
        if self.side in _SIDE_NAMES:
            if decl.width != width:
                raise self.fail(
                    f"the width of ?{name} belongs in the pattern (it is {decl.width or 'unrestricted'} there)", token
                )
            return
        if decl.width and decl.width != width:
            raise self.fail(f"wildcard ?{name} is declared with widths {decl.width} and {width}", token)
        decl.width = width

    def finish_declarations(self) -> Dict[str, Expr]:
        table: Dict[str, Expr] = {}
        for name, decl in self.decls.items():
            kind = decl.kind or "expr"
            if kind == "const":
                table[name] = self.build(WildConst, name, decl.constraints, decl.width, token=decl.token)
            else:
                table[name] = self.build(_KINDS[kind], name, decl.width, token=decl.token)
        for name, node in table.items():
            if isinstance(node, WildConst):
                for constraint in node.constraints:
                    for ref in constraint.references():
                        if not isinstance(table.get(ref), WildConst):
                            raise self.fail(
                                f"?{name}: complement target ?{ref} must be a constant wildcard of the pattern",
                                self.decls[name].token,
                            )
        return table

    def resolve(self, node: Expr, table: Mapping[str, Expr]) -> Expr:
        if isinstance(node, _Slot):
            return table[node.name]
        children = node.children()
        if not children:
            return node
        rebuilt = [self.resolve(child, table) for child in children]
        try:
            return node.with_children(rebuilt)
        except (ExprError, PatternError) as exc:
            raise ParseError(str(exc)) from None

    # -- grammar -------------------------------------------------------------------

    def top(self) -> Expr:
        node = self.binary(1)
        if self.at("="):
            token = self.advance()
            if not isinstance(node, Load):
                raise self.fail("only memory stores of the form [addr] = value are supported", token)
            value = self.binary(1)
            return self.build(Store, node.addr, value, node.size, token=token)
        return node

    def binary(self, min_precedence: int) -> Expr:
        token = self.peek()
        self.enter(token)
        try:
            left = self.unary()
            while True:
                token = self.peek()
                if token.kind != "op" or token.text not in _INFIX:
                    break
                op, precedence = _INFIX[token.text]
                if precedence < min_precedence:
                    break
                self.advance()
                right = self.binary(precedence + 1)
                left = self.build(BinOp, op, left, right, token=token)
            return left
        finally:
            self.leave()

    def unary(self) -> Expr:
        token = self.peek()
        if token.kind == "op" and token.text in ("~", "-"):
            self.enter(token)
            try:
                self.advance()
                if token.text == "-" and self.peek().kind == "num":
                    number = self.advance()
                    width = self.width_suffix()
                    return self.literal(-number.value, width, number)
                operand = self.unary()
                op = Op.NOT if token.text == "~" else Op.NEG
                return self.build(UnaryOp, op, operand, token=token)
            finally:
                self.leave()
        return self.postfix()

    def postfix(self) -> Expr:
        token = self.peek()
        if token.kind == "num":
            self.advance()
            return self.literal(token.value, self.width_suffix(), token)
        node = self.primary()
        if self.at("::"):
            suffix = self.peek()
            node = self.apply_width(node, self.width_suffix(), suffix)
        return node

    def literal(self, value: int, width: int, token: Token) -> Expr:
        if width and not -(1 << (width - 1)) <= value < (1 << width):
            raise self.fail(f"literal {token.text} does not fit in {width} bits", token)
        return self.build(Const, value, width, token=token)

    def width_suffix(self) -> int:
        if not self.at("::"):
            return 0
        self.advance()
        token = self.peek()
        if token.kind != "num":
            raise self.fail("expected a width in bits after '::'", token)
        self.advance()
        if not 1 <= token.value <= MAX_WIDTH:
            raise self.fail(f"width must be between 1 and {MAX_WIDTH} bits", token)
        return token.value

    def apply_width(self, node: Expr, width: int, token: Token) -> Expr:
        if isinstance(node, _Slot):
            self.declare_width(node.name, width, token)
            return node
        if isinstance(node, (Load, Store, Call, Phi, WidthRef)):
            raise self.fail("this expression cannot carry a width suffix (use [addr].d for load sizes)", token)
        if node.width:
            raise self.fail("width is already set", token)
        if isinstance(node, Var):
            return self.build(Var, node.name, width, token=token)
        if isinstance(node, Const):
            return self.literal(node.value, width, token)
        if isinstance(node, BinOp):
            return self.build(BinOp, node.op, node.left, node.right, width, token=token)
        if isinstance(node, UnaryOp):
            return self.build(UnaryOp, node.op, node.expr, width, token=token)
        if isinstance(node, Opaque):
            return self.build(Opaque, node.text, width, node.tag, token=token)
        raise self.fail("this expression cannot carry a width", token)

    def size_suffix(self) -> int:
        if not self.at("."):
            return 0
        self.advance()
        token = self.peek()
        if token.kind != "ident" or token.value not in SIZE_LETTERS:
            raise self.fail("expected a size suffix: .b .w .d .q .t or .o", token)
        self.advance()
        return SIZE_LETTERS[token.value]

    def primary(self) -> Expr:
        token = self.peek()
        if token.kind == "ident":
            if token.value in _FUNCTIONS and (
                self.at("(", 1)
                or (token.value in _SIZED_FUNCTIONS and self.at(".", 1) and self.peek(2).kind == "ident" and self.at("(", 3))
            ):
                return self.function()
            if token.value == WIDTH_NAME and self.rule_mode:
                return self.width_ref(token)
            self.advance()
            return self.build(Var, token.value, token=token)
        if token.kind == "qident":
            self.advance()
            return self.build(Var, token.value, token=token)
        if token.kind == "wild":
            return self.wildcard()
        if token.kind == "op" and token.text == "(":
            self.advance()
            node = self.binary(1)
            self.expect(")")
            return node
        if token.kind == "op" and token.text == "[":
            self.advance()
            addr = self.binary(1)
            self.expect("]")
            size = self.size_suffix()
            return self.build(Load, addr, size, token=token)
        if token.kind == "string":
            raise self.fail("string literals are only allowed inside opaque(...)", token)
        if token.kind == "eof":
            raise self.fail("unexpected end of input", token)
        raise self.fail(f"unexpected {token.text!r}", token)

    def width_ref(self, token: Token) -> Expr:
        if self.side not in _SIDE_NAMES:
            raise self.fail(
                f"{WIDTH_NAME} (the matched width) can only be used in the replacement or a where clause; "
                f"write `{WIDTH_NAME}` for a variable of that name",
                token,
            )
        self.advance()
        return WidthRef()

    def function(self) -> Expr:
        name_token = self.advance()
        kind, op = _FUNCTIONS[name_token.value]
        if name_token.value in _META_NAMES and self.rule_mode and self.side not in _SIDE_NAMES:
            raise self.fail(f"{name_token.value}() can only be used in the replacement or a where clause", name_token)
        size = 0
        if self.at("."):
            size = self.size_suffix()
        self.expect("(")
        if kind == "opaque":
            return self.opaque_call(name_token)
        args: List[Expr] = []
        if not self.at(")"):
            while True:
                args.append(self.binary(1))
                if not self.at(","):
                    break
                self.advance()
        self.expect(")")
        name = name_token.value
        if kind == "binop":
            self.arity(name_token, args, 2, 2)
            return self.build(BinOp, op, args[0], args[1], size * 8, token=name_token)
        if kind == "unop":
            self.arity(name_token, args, 1, 1)
            return self.build(UnaryOp, op, args[0], size * 8, token=name_token)
        if kind == "sugar":
            function, count = SUGAR[name]
            self.arity(name_token, args, count, count)
            return self.build(function, *args, size * 8, token=name_token)
        if kind == "field":
            self.arity(name_token, args, 2, 2)
            offset = args[1]
            if not isinstance(offset, Const) or offset.width or offset.value < 0:
                raise self.fail("field() takes an expression and a byte offset, for example field.b(eax, 1)", name_token)
            return self.build(_field, args[0], offset.value, size * 8, token=name_token)
        if kind == "load":
            self.arity(name_token, args, 1, 2)
            if len(args) == 2:
                size = self.size_argument(name_token, args[1], size)
            return self.build(Load, args[0], size, token=name_token)
        if kind == "store":
            self.arity(name_token, args, 2, 3)
            if len(args) == 3:
                size = self.size_argument(name_token, args[2], size)
            return self.build(Store, args[0], args[1], size, token=name_token)
        if kind == "call":
            self.arity(name_token, args, 1, None)
            return self.build(Call, args[0], args[1:], token=name_token)
        self.arity(name_token, args, 1, None)  # phi
        for arg in args:
            if not arg._PHI_SOURCE:
                raise self.fail(f"{name}() sources must be variables or wildcards", name_token)
        return self.build(Phi, args, token=name_token)

    def arity(self, token: Token, args: Sequence[Expr], low: int, high: Optional[int]) -> None:
        if len(args) < low or (high is not None and len(args) > high):
            if high is None:
                expected = f"at least {low}"
            elif low == high:
                expected = str(low)
            else:
                expected = f"{low} or {high}"
            raise self.fail(f"{token.value}() takes {expected} argument(s), got {len(args)}", token)

    def size_argument(self, token: Token, arg: Expr, suffix_size: int) -> int:
        if suffix_size:
            raise self.fail(f"{token.value}() size given twice", token)
        if not isinstance(arg, Const) or arg.width or not 1 <= arg.value <= MAX_LOAD_SIZE:
            raise self.fail(f"{token.value}() size must be a number of bytes between 1 and {MAX_LOAD_SIZE}", token)
        return arg.value

    def opaque_call(self, name_token: Token) -> Expr:
        strings: List[str] = []
        while True:
            token = self.peek()
            if token.kind != "string":
                raise self.fail("opaque() takes string arguments", token)
            self.advance()
            strings.append(token.value)
            if not self.at(","):
                break
            self.advance()
        self.expect(")")
        if len(strings) > 2:
            raise self.fail("opaque() takes a text and an optional tag", name_token)
        tag = strings[1] if len(strings) == 2 else ""
        return self.build(Opaque, strings[0], 0, tag, token=name_token)

    def wildcard(self) -> Expr:
        token = self.advance()
        if not self.allow_wildcards:
            raise self.fail("wildcards are not allowed in a concrete expression", token)
        kind: Optional[str] = None
        constraints: List[Constraint] = []
        if self.at(":"):
            kind_token = self.peek(1)
            if kind_token.kind != "ident" or kind_token.value not in _KINDS:
                raise self.fail("expected a wildcard kind after ':' (var, const or expr)", kind_token)
            self.advance()
            self.advance()
            kind = kind_token.value
            if self.at("{"):
                if kind != "const":
                    raise self.fail("only const wildcards take constraints", self.peek())
                constraints = self.constraints()
        self.declare(token.value, kind, constraints, token)
        return _Slot(token.value)

    def constraints(self) -> List[Constraint]:
        self.advance()  # '{'
        items: List[Constraint] = []
        while True:
            items.append(self.constraint())
            if len(items) > MAX_CONSTRAINTS:
                raise self.fail(f"a wildcard may have at most {MAX_CONSTRAINTS} constraints")
            if not self.at(","):
                break
            self.advance()
        self.expect("}")
        return items

    def constraint(self) -> Constraint:
        token = self.peek()
        word = token.value if token.kind == "ident" else (token.text if token.kind == "op" else None)
        if word in ("eq", "=="):
            self.advance()
            return self.build(EQ, self.signed_number(), token=token)
        if word in ("ne", "!="):
            self.advance()
            return self.build(NE, self.signed_number(), token=token)
        if word == "mask":
            self.advance()
            bits = self.peek()
            if bits.kind != "num":
                raise self.fail("expected a bit count after 'mask'", bits)
            self.advance()
            return self.build(MASK, bits.value, token=token)
        if word in ("complement", "~"):
            self.advance()
            target = self.peek()
            if target.kind != "wild":
                raise self.fail("expected a wildcard after 'complement'", target)
            self.advance()
            return self.build(COMPLEMENT_OF, target.value, token=token)
        raise self.fail("expected a constraint: eq N, ne N, mask N or complement ?name", token)

    def signed_number(self) -> int:
        negative = False
        if self.at("-"):
            self.advance()
            negative = True
        token = self.peek()
        if token.kind != "num":
            raise self.fail("expected a number", token)
        self.advance()
        return -token.value if negative else token.value


def _run(text: Any, action: str, allow_wildcards: bool = True) -> Any:
    try:
        parser = _Parser(text, allow_wildcards)
        if action == "rule":
            return parser.parse_rule()
        return parser.parse_single()
    except ParseError:
        raise
    except (ExprError, PatternError) as exc:
        raise ParseError(str(exc)) from None
    except RecursionError:  # defensive: depth limits make this unreachable
        raise ParseError("expression is too deeply nested") from None


def parse_pattern(text: str) -> PatternExpr:
    """Parse a pattern such as ``"?x ^ (?y ^ ?x)"`` or ``"?a | ~?a"``.

    Raises :class:`~.errors.ParseError` on any malformed input.
    """
    pattern = _run(text, "pattern")
    try:
        validate_pattern(pattern)
    except PatternError as exc:
        raise ParseError(str(exc)) from None
    return pattern


def parse_expr(text: str) -> Expr:
    """Parse a concrete expression (wildcards are rejected)."""
    return _run(text, "pattern", allow_wildcards=False)


def parse_rule_parts(text: str) -> RuleParts:
    """Parse ``[name:] pattern => replacement [where conditions] [@ widths]`` into its pieces."""
    parts = _run(text, "rule")
    try:
        validate_pattern(parts.pattern)
        validate_pattern(parts.replacement)
        for guard in parts.guards:
            validate_pattern(guard)
    except PatternError as exc:
        raise ParseError(str(exc)) from None
    return parts
