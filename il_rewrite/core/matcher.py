"""Unification of patterns against concrete expressions.

:func:`match` returns the first set of :data:`Bindings` (wildcard name to
matched sub-expression) under which ``pattern`` equals ``expr``, or ``None``.

* Operands of commutative operations (ADD, MUL, AND, OR, XOR and the
  equality comparisons) are tried in both orders, with full backtracking, so
  ``?x ^ ?y`` matches ``b ^ a`` and repeated wildcards stay consistent across
  swapped sub-trees.
* With ``associative=True`` (what the rewrite engine uses), a chain of one
  associative operation in the pattern (``(?a + ?b) + ?c``) also matches a
  chain with the same number of operands grouped and ordered differently
  (``b + (c + a)``).
* A wildcard name that occurs more than once must bind structurally equal
  sub-expressions.
* Width discipline: below a node of known width ``w``, every operand that
  MLIL requires to have the same width (both sides of arithmetic, bitwise and
  comparison operations, the operand of NOT/NEG) must have width ``w`` or an
  unknown width.  A comparison is a boolean that adapts to its consumer, so
  it is accepted at any width.  Shift amounts, extension operands, addresses
  and call arguments are free: their widths are recorded as *operand-width
  slots* (see :func:`free_slots`) so the caller can tell exactly which widths
  a match used.  Pattern nodes with width 0 accept any width; a pattern
  constant of width 0 matches a concrete constant that is equal modulo the
  constant's width (``-1`` matches ``0xff`` of width 8).
* An optional ``predicate(bindings, width)`` (a rule's ``where`` clause) must
  accept a match.
* The search is bounded by ``max_steps``; when the budget runs out the
  matcher reports no match instead of searching on.

A :class:`Matcher` holds no per-call state, so one instance may be shared by
threads.
"""

from __future__ import annotations

from types import MappingProxyType
from typing import Callable, Dict, Iterator, List, NamedTuple, Optional, Sequence, Tuple

from .errors import ConfigError, ExprError
from .expr import (
    AC_OPS,
    COMMUTATIVE_OPS,
    COMPARISON_OPS,
    FREE_OPERAND_OPS,
    SHIFT_OPS,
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
    mask,
)
from .limits import MAX_MATCH_STEPS
from .pattern import WildConst, Wildcard, validate_pattern

__all__ = [
    "Bindings",
    "MatchResult",
    "Matcher",
    "Slot",
    "free_slots",
    "root_check_width",
    "match",
    "iter_matches",
    "matches",
]

#: Maps wildcard names (without the ``?``) to the sub-expressions they matched.
Bindings = Dict[str, Expr]
Predicate = Callable[[Bindings, int], bool]

_SLOT_PREFIX = "#"
#: Child index of a slot that records the width of the node itself (a comparison's operand width).
SELF = -1


class MatchResult(NamedTuple):
    bindings: Optional[Bindings]
    steps: int
    exhausted: bool
    #: Width of every operand-width slot of the pattern (see :func:`free_slots`), in slot order.
    slots: Tuple[int, ...] = ()


class Slot(NamedTuple):
    """A position whose width the parent does not determine.

    ``kind`` is ``"sx"``, ``"zx"``, ``"low"``, ``"bool"`` (extension operands),
    ``"compare"`` (the operand width of a nested comparison), ``"shift"`` (a
    shift or rotation amount), ``"address"`` or ``"call"``.
    """

    parent: Expr
    index: int
    kind: str


_EXTEND_KIND = MappingProxyType({Op.SX: "sx", Op.ZX: "zx", Op.LOW_PART: "low", Op.BOOL_TO_INT: "bool"})


def free_slots(pattern: Expr) -> Tuple[Slot, ...]:
    """Operand-width slots of ``pattern`` in pre-order (positions whose pattern node has no width)."""
    slots: List[Slot] = []
    seen: set = set()
    stack: List[Tuple[Expr, bool]] = [(pattern, True)]
    while stack:
        node, root = stack.pop()
        if id(node) in seen:
            continue  # a node object shared by several positions has one set of slots
        seen.add(id(node))
        if isinstance(node, BinOp):
            if node.op in COMPARISON_OPS and not root and not node.width:
                slots.append(Slot(node, SELF, "compare"))
            if node.op in SHIFT_OPS and not node.right.width:
                slots.append(Slot(node, 1, "shift"))
        elif isinstance(node, UnaryOp) and node.op in FREE_OPERAND_OPS and not node.expr.width:
            slots.append(Slot(node, 0, _EXTEND_KIND[node.op]))
        elif isinstance(node, (Load, Store)) and not node.addr.width:
            slots.append(Slot(node, 0, "address"))
        elif isinstance(node, Call):
            for index, child in enumerate(node.children()):
                if not child.width:
                    slots.append(Slot(node, index, "call"))
        children = node.children()
        for child in reversed(children):
            stack.append((child, False))
    return tuple(slots)


def root_check_width(expr: Expr) -> int:
    """The width a rule's ``where`` clause and checks use for a match rooted at ``expr``.

    A value's own width; a store's size; 64 bits for a call (it has no width
    of its own, and all its operands are operand-width slots).
    """
    if expr.width:
        return expr.width
    if isinstance(expr, Store):
        return expr.size * 8
    if isinstance(expr, Call):
        return 64
    return 0


class _BudgetExceeded(Exception):
    pass


class _State:
    __slots__ = ("steps", "limit")

    def __init__(self, limit: int) -> None:
        self.steps = 0
        self.limit = limit


def _check_steps(max_steps: object) -> int:
    if isinstance(max_steps, bool) or not isinstance(max_steps, int) or max_steps < 1:
        raise ConfigError("max_steps must be a positive integer")
    return int(max_steps)


def _const_matches(pattern: Const, expr: Const) -> bool:
    if pattern.width:
        return expr.width == pattern.width and expr.value == pattern.value
    if expr.width:
        return pattern.value & mask(expr.width) == expr.value
    return pattern.value == expr.value


def _is_comparison(node: Expr) -> bool:
    return isinstance(node, BinOp) and node.op in COMPARISON_OPS


def _chain(node: Expr, op: Op, width: int, pattern: bool) -> List[Expr]:
    found: List[Expr] = []
    stack = [node]
    while stack:
        item = stack.pop()
        if isinstance(item, BinOp) and item.op is op and (item.width == width or (pattern and not item.width)):
            stack.append(item.right)
            stack.append(item.left)
        else:
            found.append(item)
    return found


def _public(bindings: Bindings, count: int) -> Tuple[Bindings, Tuple[int, ...]]:
    public = {key: value for key, value in bindings.items() if not key.startswith(_SLOT_PREFIX)}
    widths = []
    for number in range(count):
        captured = bindings.get(f"{_SLOT_PREFIX}{number}")
        widths.append(captured.value if isinstance(captured, Const) else 0)
    return public, tuple(widths)


class Matcher:
    """A validated pattern ready to be matched many times."""

    __slots__ = ("pattern", "wildcards", "commutative", "associative", "max_steps", "predicate", "slots",
                 "_deferred", "_slot_map", "_chains")

    def __init__(
        self,
        pattern: Expr,
        commutative: bool = True,
        max_steps: int = MAX_MATCH_STEPS,
        associative: bool = False,
        predicate: Optional[Predicate] = None,
    ) -> None:
        self.wildcards = validate_pattern(pattern)
        self.pattern = pattern
        self.commutative = bool(commutative)
        self.associative = bool(associative) and self.commutative
        self.max_steps = _check_steps(max_steps)
        if predicate is not None and not callable(predicate):
            raise ConfigError("predicate must be callable")
        self.predicate = predicate
        self._deferred: Tuple[WildConst, ...] = tuple(
            node
            for node in self.wildcards.values()
            if isinstance(node, WildConst) and any(c.references() for c in node.constraints)
        )
        self.slots = free_slots(pattern)
        slot_map: Dict[int, List[Tuple[int, str]]] = {}
        for number, slot in enumerate(self.slots):
            slot_map.setdefault(id(slot.parent), []).append((slot.index, f"{_SLOT_PREFIX}{number}"))
        self._slot_map = {key: tuple(value) for key, value in slot_map.items()}
        chains: Dict[int, Tuple[Expr, ...]] = {}
        if self.associative:
            for node in pattern.walk():
                if isinstance(node, BinOp) and node.op in AC_OPS and id(node) not in chains:
                    items = _chain(node, node.op, node.width, True)
                    if len(items) >= 3:
                        chains[id(node)] = tuple(items)
        self._chains = chains

    # -- public API -------------------------------------------------------------

    def search(self, expr: Expr, max_steps: Optional[int] = None) -> MatchResult:
        """First match together with the number of steps spent and the slot widths."""
        state = _State(self.max_steps if max_steps is None else _check_steps(max_steps))
        try:
            for bindings in self._matches(expr, state):
                public, widths = _public(bindings, len(self.slots))
                return MatchResult(public, state.steps, False, widths)
        except _BudgetExceeded:
            return MatchResult(None, state.steps, True)
        return MatchResult(None, state.steps, False)

    def match(self, expr: Expr) -> Optional[Bindings]:
        return self.search(expr).bindings

    def iter_matches(self, expr: Expr) -> Iterator[Bindings]:
        """Every distinct match, in deterministic order."""
        state = _State(self.max_steps)
        seen = set()
        try:
            for bindings in self._matches(expr, state):
                public, _ = _public(bindings, len(self.slots))
                key = tuple(sorted(public.items()))
                if key not in seen:
                    seen.add(key)
                    yield public
        except _BudgetExceeded:
            return

    # -- search -------------------------------------------------------------------

    def _matches(self, expr: Expr, state: _State) -> Iterator[Bindings]:
        if not isinstance(expr, Expr):
            raise ExprError(f"cannot match against {type(expr).__name__}")
        root_width = root_check_width(expr)
        for bindings in self._gen(self.pattern, expr, {}, expr.width, state):
            if self._deferred_ok(bindings) and (self.predicate is None or self._predicate_ok(bindings, root_width)):
                yield dict(bindings)

    def _predicate_ok(self, bindings: Bindings, width: int) -> bool:
        public = {key: value for key, value in bindings.items() if not key.startswith(_SLOT_PREFIX)}
        return bool(self.predicate(public, width))  # type: ignore[misc]

    def _deferred_ok(self, bindings: Bindings) -> bool:
        for node in self._deferred:
            bound = bindings.get(node.name)
            if not isinstance(bound, Const):
                return False
            for constraint in node.constraints:
                if constraint.check(bound, bindings) is not True:
                    return False
        return True

    def _capture(self, pattern: Expr, expr: Expr, bindings: Bindings) -> Optional[Bindings]:
        entries = self._slot_map.get(id(pattern))
        if not entries:
            return bindings
        children = expr.children()
        extended = dict(bindings)
        for index, key in entries:
            target = expr if index == SELF else children[index]
            width = Const(target.width)
            known = extended.get(key)
            if known is not None and known != width:
                return None  # a pattern node shared by two positions saw two different widths
            extended[key] = width
        return extended

    def _gen(self, pattern: Expr, expr: Expr, bindings: Bindings, uniform: int, state: _State) -> Iterator[Bindings]:
        state.steps += 1
        if state.steps > state.limit:
            raise _BudgetExceeded()
        width = expr.width
        if uniform and width and width != uniform and not _is_comparison(expr):
            return
        if isinstance(pattern, Wildcard):
            if not pattern.accepts(expr):
                return
            bound = bindings.get(pattern.name)
            if bound is not None:
                if bound == expr:
                    yield bindings
                return
            if isinstance(pattern, WildConst):
                for constraint in pattern.constraints:
                    if constraint.check(expr, bindings) is False:  # type: ignore[arg-type]
                        return
            extended = dict(bindings)
            extended[pattern.name] = expr
            yield extended
            return
        if type(pattern) is not type(expr):
            return
        if isinstance(pattern, BinOp):
            assert isinstance(expr, BinOp)
            if pattern.op is not expr.op or (pattern.width and pattern.width != expr.width):
                return
            captured = self._capture(pattern, expr, bindings)
            if captured is not None:
                yield from self._gen_binop(pattern, expr, captured, width or uniform, state)
        elif isinstance(pattern, UnaryOp):
            assert isinstance(expr, UnaryOp)
            if pattern.op is not expr.op or (pattern.width and pattern.width != width):
                return
            captured = self._capture(pattern, expr, bindings)
            if captured is None:
                return
            child = 0 if pattern.op in FREE_OPERAND_OPS else (width or uniform)
            yield from self._gen(pattern.expr, expr.expr, captured, child, state)
        elif isinstance(pattern, Var):
            assert isinstance(expr, Var)
            if pattern.name == expr.name and (not pattern.width or pattern.width == width):
                yield bindings
        elif isinstance(pattern, Const):
            assert isinstance(expr, Const)
            if _const_matches(pattern, expr):
                yield bindings
        elif isinstance(pattern, Load):
            assert isinstance(expr, Load)
            if not pattern.size or pattern.size == expr.size:
                captured = self._capture(pattern, expr, bindings)
                if captured is not None:
                    yield from self._gen(pattern.addr, expr.addr, captured, 0, state)
        elif isinstance(pattern, Store):
            assert isinstance(expr, Store)
            if not pattern.size or pattern.size == expr.size:
                captured = self._capture(pattern, expr, bindings)
                if captured is not None:
                    yield from self._seq(
                        (pattern.addr, pattern.value), (expr.addr, expr.value), 0, captured, (0, expr.size * 8), state
                    )
        elif isinstance(pattern, Call):
            assert isinstance(expr, Call)
            if len(pattern.args) == len(expr.args):
                captured = self._capture(pattern, expr, bindings)
                if captured is not None:
                    items = pattern.children()
                    yield from self._seq(items, expr.children(), 0, captured, (0,) * len(items), state)
        elif isinstance(pattern, Phi):
            assert isinstance(expr, Phi)
            if len(pattern.vars) == len(expr.vars):
                child = width or uniform
                yield from self._seq(pattern.vars, expr.vars, 0, bindings, (child,) * len(pattern.vars), state)
        elif isinstance(pattern, Opaque):
            assert isinstance(expr, Opaque)
            if pattern.text == expr.text and pattern.tag == expr.tag and (not pattern.width or pattern.width == width):
                yield bindings

    def _gen_binop(self, pattern: BinOp, expr: BinOp, bindings: Bindings, child: int, state: _State) -> Iterator[Bindings]:
        chain = self._chains.get(id(pattern))
        if chain is not None:
            operands = _chain(expr, expr.op, expr.width, False)
            if len(operands) == len(chain):
                yield from self._permutations(chain, operands, 0, 0, bindings, child, state)
                return
        right_uniform = 0 if pattern.op in SHIFT_OPS else child
        orders: List[Tuple[Expr, Expr]] = [(expr.left, expr.right)]
        if self.commutative and pattern.op in COMMUTATIVE_OPS and expr.left != expr.right:
            orders.append((expr.right, expr.left))
        for left, right in orders:
            for partial in self._gen(pattern.left, left, bindings, child, state):
                yield from self._gen(pattern.right, right, partial, right_uniform, state)

    def _permutations(
        self,
        patterns: Sequence[Expr],
        exprs: Sequence[Expr],
        index: int,
        used: int,
        bindings: Bindings,
        uniform: int,
        state: _State,
    ) -> Iterator[Bindings]:
        if index == len(patterns):
            yield bindings
            return
        tried: List[Expr] = []
        for position, expr in enumerate(exprs):
            if used >> position & 1 or any(expr == other for other in tried):
                continue
            tried.append(expr)
            for partial in self._gen(patterns[index], expr, bindings, uniform, state):
                yield from self._permutations(patterns, exprs, index + 1, used | 1 << position, partial, uniform, state)

    def _seq(
        self,
        patterns: Sequence[Expr],
        exprs: Sequence[Expr],
        index: int,
        bindings: Bindings,
        uniforms: Sequence[int],
        state: _State,
    ) -> Iterator[Bindings]:
        if index == len(patterns):
            yield bindings
            return
        for partial in self._gen(patterns[index], exprs[index], bindings, uniforms[index], state):
            yield from self._seq(patterns, exprs, index + 1, partial, uniforms, state)


def match(
    pattern: Expr,
    expr: Expr,
    commutative: bool = True,
    max_steps: int = MAX_MATCH_STEPS,
) -> Optional[Bindings]:
    """Unify ``pattern`` with ``expr``; ``None`` when they do not match."""
    return Matcher(pattern, commutative, max_steps).match(expr)


def iter_matches(
    pattern: Expr,
    expr: Expr,
    commutative: bool = True,
    max_steps: int = MAX_MATCH_STEPS,
) -> Iterator[Bindings]:
    """Every distinct way ``pattern`` matches ``expr``."""
    return Matcher(pattern, commutative, max_steps).iter_matches(expr)


def matches(pattern: Expr, expr: Expr, commutative: bool = True) -> bool:
    """Whether ``pattern`` matches ``expr``."""
    return match(pattern, expr, commutative) is not None
