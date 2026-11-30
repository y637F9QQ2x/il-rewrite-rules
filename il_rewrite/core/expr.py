"""Expression trees mirroring Binary Ninja's Medium Level IL value operations.

Nodes are immutable, hashable and compared structurally.  Every node caches
its hash, node count and depth when it is built, so hashing is O(1) and
equality short-circuits on hash mismatch; trees deeper than
:data:`~.limits.MAX_DEPTH` or larger than :data:`~.limits.MAX_NODES` cannot
be built at all, which keeps every recursive algorithm in the core well
inside the interpreter's stack.

Widths are in bits.  A width of ``0`` means "unspecified": a concrete
expression whose width is unknown, or a pattern node that accepts any width.
Constants of a known width are stored canonically as unsigned values
(``Const(-1, 8).value == 0xFF``); constants of width 0 keep their exact
(possibly negative) value.  Load and store sizes are in bytes, as in MLIL.
"""

from __future__ import annotations

import enum
from types import MappingProxyType
from typing import Any, Iterator, List, Mapping, NamedTuple, Optional, Sequence, Tuple

from .errors import ExprError
from .limits import (
    MAX_CALL_ARGS,
    MAX_DEPTH,
    MAX_LOAD_SIZE,
    MAX_NAME_LENGTH,
    MAX_NODES,
    MAX_OPAQUE_TAG,
    MAX_OPAQUE_TEXT,
    MAX_PHI_SOURCES,
    MAX_WIDTH,
)

__all__ = [
    "Op",
    "OpInfo",
    "OP_INFO",
    "BINARY_OPS",
    "UNARY_OPS",
    "COMMUTATIVE_OPS",
    "COMPARISON_OPS",
    "SHIFT_OPS",
    "EXTEND_OPS",
    "META_OPS",
    "FREE_OPERAND_OPS",
    "AC_OPS",
    "Expr",
    "Var",
    "Const",
    "BinOp",
    "UnaryOp",
    "Load",
    "Store",
    "Call",
    "Phi",
    "Opaque",
    "mask",
    "to_signed",
    "to_unsigned",
    "iter_nodes",
    "node_count",
]


class Op(enum.Enum):
    """MLIL value operations.

    The canonical members mirror ``MediumLevelILOperation`` (``MLIL_ADD`` is
    :attr:`ADD`, ``MLIL_CMP_SLT`` is :attr:`CMPSLT` and so on).  ``DIV`` and
    ``MOD`` are aliases of the unsigned operations, ``CMPL`` and ``CMPLE`` of
    the signed comparisons (x86 naming: *less* is signed, *below* unsigned).
    """

    ADD = "add"
    SUB = "sub"
    MUL = "mul"
    DIVU = "divu"
    DIVS = "divs"
    MODU = "modu"
    MODS = "mods"
    AND = "and"
    OR = "or"
    XOR = "xor"
    LSL = "lsl"
    LSR = "lsr"
    ASR = "asr"
    ROL = "rol"
    ROR = "ror"
    CMPE = "cmpe"
    CMPNE = "cmpne"
    CMPSLT = "cmpslt"
    CMPULT = "cmpult"
    CMPSLE = "cmpsle"
    CMPULE = "cmpule"
    CMPSGT = "cmpsgt"
    CMPUGT = "cmpugt"
    CMPSGE = "cmpsge"
    CMPUGE = "cmpuge"
    NOT = "not"
    NEG = "neg"
    SX = "sx"
    ZX = "zx"
    LOW_PART = "low_part"
    BOOL_TO_INT = "bool_to_int"
    # Constant-only helpers (replacements and where clauses of rules).
    POPCOUNT = "popcount"
    LOG2 = "log2"
    POW2 = "pow2"
    # Aliases (same values, so ``Op.DIV is Op.DIVU``).
    DIV = "divu"
    MOD = "modu"
    CMPL = "cmpslt"
    CMPLE = "cmpsle"

    def __repr__(self) -> str:
        return f"Op.{self.name}"


# Binding strength of infix operators (C precedence; higher binds tighter).
PREC_OR = 1
PREC_XOR = 2
PREC_AND = 3
PREC_EQUALITY = 4
PREC_RELATIONAL = 5
PREC_SHIFT = 6
PREC_ADDITIVE = 7
PREC_MULTIPLICATIVE = 8


class OpInfo(NamedTuple):
    """Static facts about an :class:`Op`."""

    arity: int
    symbol: Optional[str]
    function: Optional[str]
    precedence: int
    commutative: bool
    category: str


OP_INFO: Mapping[Op, OpInfo] = MappingProxyType({
    Op.ADD: OpInfo(2, "+", None, PREC_ADDITIVE, True, "arith"),
    Op.SUB: OpInfo(2, "-", None, PREC_ADDITIVE, False, "arith"),
    Op.MUL: OpInfo(2, "*", None, PREC_MULTIPLICATIVE, True, "arith"),
    Op.DIVU: OpInfo(2, "u/", None, PREC_MULTIPLICATIVE, False, "arith"),
    Op.DIVS: OpInfo(2, "s/", None, PREC_MULTIPLICATIVE, False, "arith"),
    Op.MODU: OpInfo(2, "u%", None, PREC_MULTIPLICATIVE, False, "arith"),
    Op.MODS: OpInfo(2, "s%", None, PREC_MULTIPLICATIVE, False, "arith"),
    Op.AND: OpInfo(2, "&", None, PREC_AND, True, "bitwise"),
    Op.OR: OpInfo(2, "|", None, PREC_OR, True, "bitwise"),
    Op.XOR: OpInfo(2, "^", None, PREC_XOR, True, "bitwise"),
    Op.LSL: OpInfo(2, "<<", None, PREC_SHIFT, False, "shift"),
    Op.LSR: OpInfo(2, "u>>", None, PREC_SHIFT, False, "shift"),
    Op.ASR: OpInfo(2, "s>>", None, PREC_SHIFT, False, "shift"),
    Op.ROL: OpInfo(2, None, "rol", 0, False, "shift"),
    Op.ROR: OpInfo(2, None, "ror", 0, False, "shift"),
    Op.CMPE: OpInfo(2, "==", None, PREC_EQUALITY, True, "compare"),
    Op.CMPNE: OpInfo(2, "!=", None, PREC_EQUALITY, True, "compare"),
    Op.CMPSLT: OpInfo(2, "s<", None, PREC_RELATIONAL, False, "compare"),
    Op.CMPULT: OpInfo(2, "u<", None, PREC_RELATIONAL, False, "compare"),
    Op.CMPSLE: OpInfo(2, "s<=", None, PREC_RELATIONAL, False, "compare"),
    Op.CMPULE: OpInfo(2, "u<=", None, PREC_RELATIONAL, False, "compare"),
    Op.CMPSGT: OpInfo(2, "s>", None, PREC_RELATIONAL, False, "compare"),
    Op.CMPUGT: OpInfo(2, "u>", None, PREC_RELATIONAL, False, "compare"),
    Op.CMPSGE: OpInfo(2, "s>=", None, PREC_RELATIONAL, False, "compare"),
    Op.CMPUGE: OpInfo(2, "u>=", None, PREC_RELATIONAL, False, "compare"),
    Op.NOT: OpInfo(1, "~", None, 0, False, "bitwise"),
    Op.NEG: OpInfo(1, "-", None, 0, False, "arith"),
    Op.SX: OpInfo(1, None, "sx", 0, False, "extend"),
    Op.ZX: OpInfo(1, None, "zx", 0, False, "extend"),
    Op.LOW_PART: OpInfo(1, None, "low", 0, False, "extend"),
    Op.BOOL_TO_INT: OpInfo(1, None, "bool_to_int", 0, False, "convert"),
    Op.POPCOUNT: OpInfo(1, None, "popcount", 0, False, "meta"),
    Op.LOG2: OpInfo(1, None, "log2", 0, False, "meta"),
    Op.POW2: OpInfo(1, None, "pow2", 0, False, "meta"),
})

BINARY_OPS = frozenset(op for op, info in OP_INFO.items() if info.arity == 2)
UNARY_OPS = frozenset(op for op, info in OP_INFO.items() if info.arity == 1)
#: Operations whose operands may be swapped (the matcher tries both orders).
COMMUTATIVE_OPS = frozenset(op for op, info in OP_INFO.items() if info.commutative)
COMPARISON_OPS = frozenset(op for op, info in OP_INFO.items() if info.category == "compare")
SHIFT_OPS = frozenset(op for op, info in OP_INFO.items() if info.category == "shift")
#: Width-changing unary operations (their operand has a width of its own).
EXTEND_OPS = frozenset(op for op, info in OP_INFO.items() if info.category == "extend")
#: Unary operations whose operand has a width of its own (the matcher leaves it free).
FREE_OPERAND_OPS = EXTEND_OPS | frozenset({Op.BOOL_TO_INT})
#: Helpers that only make sense on constants (``popcount``, ``log2``, ``pow2``).
META_OPS = frozenset(op for op, info in OP_INFO.items() if info.category == "meta")
#: Associative and commutative operations (chains of them may be regrouped).
AC_OPS = frozenset({Op.ADD, Op.MUL, Op.AND, Op.OR, Op.XOR})

_set = object.__setattr__


def mask(width: int) -> int:
    """All-ones value of ``width`` bits; ``-1`` (no masking) for width 0."""
    return (1 << width) - 1 if width > 0 else -1


def to_unsigned(value: int, width: int) -> int:
    """``value`` reduced modulo ``2**width`` (unchanged for width 0)."""
    return value & mask(width) if width > 0 else value


def to_signed(value: int, width: int) -> int:
    """Two's-complement interpretation of ``value`` at ``width`` bits (unchanged for width 0)."""
    if width <= 0:
        return value
    value &= mask(width)
    return value - (1 << width) if value >> (width - 1) else value


def _check_int(value: Any, what: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ExprError(f"{what} must be an integer, not {type(value).__name__}")
    return int(value)


def _check_width(width: Any, what: str = "width") -> int:
    width = _check_int(width, what)
    if not 0 <= width <= MAX_WIDTH:
        raise ExprError(f"{what} must be between 0 and {MAX_WIDTH} bits, got {width}")
    return width


def _check_size(size: Any) -> int:
    size = _check_int(size, "size")
    if not 0 <= size <= MAX_LOAD_SIZE:
        raise ExprError(f"memory access size must be between 0 and {MAX_LOAD_SIZE} bytes, got {size}")
    return size


def _check_text(text: Any, what: str, limit: int, allow_empty: bool = False) -> str:
    if not isinstance(text, str):
        raise ExprError(f"{what} must be a string, not {type(text).__name__}")
    if not text and not allow_empty:
        raise ExprError(f"{what} must not be empty")
    if len(text) > limit:
        raise ExprError(f"{what} is longer than {limit} characters")
    for char in text:
        code = ord(char)
        if code < 0x20 or code == 0x7F:
            raise ExprError(f"{what} contains a control character")
        if 0xD800 <= code <= 0xDFFF:
            raise ExprError(f"{what} contains an unpaired surrogate")
    return str(text)


def _check_operand(child: Any, what: str) -> "Expr":
    if not isinstance(child, Expr):
        raise ExprError(f"{what} must be an expression, not {type(child).__name__}")
    if isinstance(child, Store):
        raise ExprError("a store is a statement and cannot be an operand")
    return child


def _check_op(op: Any, allowed: frozenset, what: str) -> Op:
    if not isinstance(op, Op):
        raise ExprError(f"operation must be an Op, not {type(op).__name__}")
    if op not in allowed:
        raise ExprError(f"{op.name} is not a {what} operation")
    return op


def _repr_value(value: Any) -> str:
    if isinstance(value, tuple):
        inner = ", ".join(_repr_value(item) for item in value)
        return f"({inner},)" if len(value) == 1 else f"({inner})"
    return repr(value)


class Expr:
    """Base class of every expression node (concrete or pattern)."""

    __slots__ = ("_hash", "_size", "_depth")

    #: Whether the node may appear as a source of a :class:`Phi`.
    _PHI_SOURCE = False

    def __init__(self) -> None:
        raise TypeError("Expr is an abstract base class")

    # -- construction helpers -------------------------------------------------

    def _finish(self, own: tuple, children: Tuple["Expr", ...]) -> None:
        size = 1
        depth = 1
        hashes = []
        for child in children:
            size += child._size
            if child._depth >= depth:
                depth = child._depth + 1
            hashes.append(child._hash)
        if depth > MAX_DEPTH:
            raise ExprError(f"expression is nested more than {MAX_DEPTH} levels deep")
        if size > MAX_NODES:
            raise ExprError(f"expression has more than {MAX_NODES} nodes")
        _set(self, "_size", size)
        _set(self, "_depth", depth)
        _set(self, "_hash", hash((type(self).__name__, own, tuple(hashes))))

    # -- structure -----------------------------------------------------------

    def children(self) -> Tuple["Expr", ...]:
        """Direct sub-expressions, in source order."""
        return ()

    def with_children(self, children: Sequence["Expr"]) -> "Expr":
        """A node with the same fields as this one and the given children."""
        if tuple(children):
            raise ExprError(f"{type(self).__name__} has no children")
        return self

    def _own(self) -> tuple:
        """Fields other than children (compared by equality)."""
        return ()

    def _args(self) -> tuple:
        """Constructor arguments that rebuild this node."""
        return ()

    def _repr_args(self) -> tuple:
        return self._args()

    @property
    def width(self) -> int:
        """Value width in bits (0 when unspecified)."""
        return 0

    @property
    def node_count(self) -> int:
        """Number of nodes in this tree."""
        return self._size

    @property
    def depth(self) -> int:
        """Depth of this tree (a leaf has depth 1)."""
        return self._depth

    def walk(self) -> Iterator["Expr"]:
        """Pre-order iteration over every node of the tree (iterative)."""
        return iter_nodes(self)

    # -- value semantics -------------------------------------------------------

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError(f"{type(self).__name__} objects are immutable")

    def __delattr__(self, name: str) -> None:
        raise AttributeError(f"{type(self).__name__} objects are immutable")

    def __hash__(self) -> int:
        return self._hash

    def __eq__(self, other: object) -> bool:
        if self is other:
            return True
        if not isinstance(other, Expr):
            return NotImplemented
        return _structurally_equal(self, other)

    def __ne__(self, other: object) -> bool:
        result = self.__eq__(other)
        if result is NotImplemented:
            return result
        return not result

    def __repr__(self) -> str:
        args = ", ".join(_repr_value(arg) for arg in self._repr_args())
        return f"{type(self).__name__}({args})"

    def __reduce__(self) -> tuple:
        return (type(self), self._args())

    def __copy__(self) -> "Expr":
        return self

    def __deepcopy__(self, memo: dict) -> "Expr":
        return self


def _structurally_equal(left: Expr, right: Expr) -> bool:
    stack = [(left, right)]
    while stack:
        a, b = stack.pop()
        if a is b:
            continue
        if type(a) is not type(b) or a._hash != b._hash or a._size != b._size:
            return False
        if a._own() != b._own():
            return False
        a_children = a.children()
        b_children = b.children()
        if len(a_children) != len(b_children):
            return False
        stack.extend(zip(a_children, b_children))
    return True


class Var(Expr):
    """A variable read (``MLIL_VAR`` / ``MLIL_VAR_SSA``)."""

    __slots__ = ("name", "width")
    _PHI_SOURCE = True

    def __init__(self, name: str, width: int = 0) -> None:
        name = _check_text(name, "variable name", MAX_NAME_LENGTH)
        width = _check_width(width)
        _set(self, "name", name)
        _set(self, "width", width)
        self._finish((name, width), ())

    def _own(self) -> tuple:
        return (self.name, self.width)

    def _args(self) -> tuple:
        return (self.name, self.width)

    def _repr_args(self) -> tuple:
        return (self.name,) if self.width == 0 else (self.name, self.width)


class Const(Expr):
    """An integer constant (``MLIL_CONST`` / ``MLIL_CONST_PTR``)."""

    __slots__ = ("value", "width")

    def __init__(self, value: int, width: int = 0) -> None:
        value = _check_int(value, "constant value")
        width = _check_width(width)
        if width:
            value &= (1 << width) - 1
        elif value.bit_length() > MAX_WIDTH:
            raise ExprError(f"constant does not fit in {MAX_WIDTH} bits")
        _set(self, "value", value)
        _set(self, "width", width)
        self._finish((value, width), ())

    @property
    def signed_value(self) -> int:
        """Two's-complement value at this constant's width."""
        return to_signed(self.value, self.width)

    def _own(self) -> tuple:
        return (self.value, self.width)

    def _args(self) -> tuple:
        return (self.value, self.width)

    def _repr_args(self) -> tuple:
        return (self.value,) if self.width == 0 else (self.value, self.width)


class BinOp(Expr):
    """A binary operation.

    For comparisons ``width`` is the width of the *operands*; the result is a
    boolean (0 or 1) that takes the width of whatever consumes it, as in MLIL.
    """

    __slots__ = ("op", "left", "right", "width")

    def __init__(self, op: Op, left: Expr, right: Expr, width: int = 0) -> None:
        op = _check_op(op, BINARY_OPS, "binary")
        left = _check_operand(left, "left operand")
        right = _check_operand(right, "right operand")
        width = _check_width(width)
        _set(self, "op", op)
        _set(self, "left", left)
        _set(self, "right", right)
        _set(self, "width", width)
        self._finish((op, width), (left, right))

    def children(self) -> Tuple[Expr, ...]:
        return (self.left, self.right)

    def with_children(self, children: Sequence[Expr]) -> Expr:
        left, right = _unpack(children, 2, "BinOp")
        if left is self.left and right is self.right:
            return self
        return BinOp(self.op, left, right, self.width)

    def _own(self) -> tuple:
        return (self.op, self.width)

    def _args(self) -> tuple:
        return (self.op, self.left, self.right, self.width)

    def _repr_args(self) -> tuple:
        return self._args() if self.width else self._args()[:3]


class UnaryOp(Expr):
    """A unary operation (NOT, NEG, SX, ZX, LOW_PART, BOOL_TO_INT...); ``width`` is the result width."""

    __slots__ = ("op", "expr", "width")

    def __init__(self, op: Op, expr: Expr, width: int = 0) -> None:
        op = _check_op(op, UNARY_OPS, "unary")
        expr = _check_operand(expr, "operand")
        width = _check_width(width)
        _set(self, "op", op)
        _set(self, "expr", expr)
        _set(self, "width", width)
        self._finish((op, width), (expr,))

    def children(self) -> Tuple[Expr, ...]:
        return (self.expr,)

    def with_children(self, children: Sequence[Expr]) -> Expr:
        (operand,) = _unpack(children, 1, "UnaryOp")
        if operand is self.expr:
            return self
        return UnaryOp(self.op, operand, self.width)

    def _own(self) -> tuple:
        return (self.op, self.width)

    def _args(self) -> tuple:
        return (self.op, self.expr, self.width)

    def _repr_args(self) -> tuple:
        return self._args() if self.width else self._args()[:2]


class Load(Expr):
    """A memory read of ``size`` bytes (0 = unspecified)."""

    __slots__ = ("addr", "size")

    def __init__(self, addr: Expr, size: int = 0) -> None:
        addr = _check_operand(addr, "address")
        size = _check_size(size)
        _set(self, "addr", addr)
        _set(self, "size", size)
        self._finish((size,), (addr,))

    @property
    def width(self) -> int:
        return self.size * 8

    def children(self) -> Tuple[Expr, ...]:
        return (self.addr,)

    def with_children(self, children: Sequence[Expr]) -> Expr:
        (addr,) = _unpack(children, 1, "Load")
        if addr is self.addr:
            return self
        return Load(addr, self.size)

    def _own(self) -> tuple:
        return (self.size,)

    def _args(self) -> tuple:
        return (self.addr, self.size)


class Store(Expr):
    """A memory write of ``size`` bytes; only valid as the root of a tree."""

    __slots__ = ("addr", "value", "size")

    def __init__(self, addr: Expr, value: Expr, size: int = 0) -> None:
        addr = _check_operand(addr, "address")
        value = _check_operand(value, "stored value")
        size = _check_size(size)
        _set(self, "addr", addr)
        _set(self, "value", value)
        _set(self, "size", size)
        self._finish((size,), (addr, value))

    def children(self) -> Tuple[Expr, ...]:
        return (self.addr, self.value)

    def with_children(self, children: Sequence[Expr]) -> Expr:
        addr, value = _unpack(children, 2, "Store")
        if addr is self.addr and value is self.value:
            return self
        return Store(addr, value, self.size)

    def _own(self) -> tuple:
        return (self.size,)

    def _args(self) -> tuple:
        return (self.addr, self.value, self.size)


class Call(Expr):
    """A call of ``target`` with ``args``; its result is uninterpreted."""

    __slots__ = ("target", "args")

    def __init__(self, target: Expr, args: Sequence[Expr] = ()) -> None:
        target = _check_operand(target, "call target")
        if isinstance(args, (str, bytes)) or not hasattr(args, "__iter__"):
            raise ExprError("call arguments must be a sequence of expressions")
        items: List[Expr] = []
        for item in args:
            if len(items) >= MAX_CALL_ARGS:
                raise ExprError(f"a call may have at most {MAX_CALL_ARGS} arguments")
            items.append(_check_operand(item, "call argument"))
        arguments = tuple(items)
        _set(self, "target", target)
        _set(self, "args", arguments)
        self._finish((len(arguments),), (target,) + arguments)

    def children(self) -> Tuple[Expr, ...]:
        return (self.target,) + self.args

    def with_children(self, children: Sequence[Expr]) -> Expr:
        items = tuple(children)
        if len(items) != 1 + len(self.args):
            raise ExprError(f"Call needs {1 + len(self.args)} children, got {len(items)}")
        if all(a is b for a, b in zip(items, self.children())):
            return self
        return Call(items[0], items[1:])

    def _own(self) -> tuple:
        return (len(self.args),)

    def _args(self) -> tuple:
        return (self.target, self.args)


class Phi(Expr):
    """An SSA phi of variables (``MLIL_VAR_PHI`` sources)."""

    __slots__ = ("vars",)

    def __init__(self, vars: Sequence[Expr]) -> None:  # noqa: A002 - mirrors the MLIL field name
        if isinstance(vars, (str, bytes)) or not hasattr(vars, "__iter__"):
            raise ExprError("phi sources must be a sequence of variables")
        items: List[Expr] = []
        for item in vars:
            if len(items) >= MAX_PHI_SOURCES:
                raise ExprError(f"a phi may have at most {MAX_PHI_SOURCES} sources")
            if not isinstance(item, Expr) or not item._PHI_SOURCE:
                raise ExprError("phi sources must be variables or wildcards")
            items.append(item)
        if not items:
            raise ExprError("a phi needs at least one source")
        sources = tuple(items)
        _set(self, "vars", sources)
        self._finish((len(sources),), sources)

    @property
    def width(self) -> int:
        widths = {item.width for item in self.vars}
        return widths.pop() if len(widths) == 1 else 0

    def children(self) -> Tuple[Expr, ...]:
        return self.vars

    def with_children(self, children: Sequence[Expr]) -> Expr:
        items = tuple(children)
        if len(items) != len(self.vars):
            raise ExprError(f"Phi needs {len(self.vars)} children, got {len(items)}")
        if all(a is b for a, b in zip(items, self.vars)):
            return self
        return Phi(items)

    def _own(self) -> tuple:
        return (len(self.vars),)

    def _args(self) -> tuple:
        return (self.vars,)


class Opaque(Expr):
    """A value the core does not model (an unsupported MLIL operation).

    Two opaque nodes are equal only if text, width and tag are all equal; the
    Binary Ninja adapter puts a unique tag on operations whose results may
    differ between evaluations (``undefined``, intrinsics...).
    """

    __slots__ = ("text", "width", "tag")

    def __init__(self, text: str, width: int = 0, tag: str = "") -> None:
        text = _check_text(text, "opaque text", MAX_OPAQUE_TEXT)
        width = _check_width(width)
        tag = _check_text(tag, "opaque tag", MAX_OPAQUE_TAG, allow_empty=True)
        _set(self, "text", text)
        _set(self, "width", width)
        _set(self, "tag", tag)
        self._finish((text, width, tag), ())

    def _own(self) -> tuple:
        return (self.text, self.width, self.tag)

    def _args(self) -> tuple:
        return (self.text, self.width, self.tag)

    def _repr_args(self) -> tuple:
        if self.tag:
            return self._args()
        return (self.text,) if self.width == 0 else (self.text, self.width)


def _unpack(children: Sequence[Expr], count: int, owner: str) -> Tuple[Expr, ...]:
    items = tuple(children)
    if len(items) != count:
        raise ExprError(f"{owner} needs {count} children, got {len(items)}")
    return items


def iter_nodes(expr: Expr) -> Iterator[Expr]:
    """Pre-order traversal of ``expr`` without recursion."""
    stack = [expr]
    while stack:
        node = stack.pop()
        yield node
        children = node.children()
        if children:
            stack.extend(reversed(children))


def node_count(expr: Expr) -> int:
    """Number of nodes in ``expr``."""
    return expr._size
