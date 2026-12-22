"""Rewrite rules and the engine that applies them.

A :class:`RewriteRule` pairs a pattern with a replacement template, and may
restrict where it applies with a ``where`` clause (conditions over the
constants it bound and the matched width ``W``) and a width list
(``@ 32``).  Rules are applied at the root of an expression by
:meth:`RewriteRule.apply`; :class:`RewriteEngine` applies a list of rules
everywhere in a tree.

Matching
--------
Each rule matches through every spelling of its pattern that
:func:`~.canonical.pattern_variants` produces (``2*e`` also matches
``e << 1`` and ``e + e``, ``e - 5`` also matches ``e + -5``, ``a u< b`` also
matches ``b u> a``), and with associative matching, so a chain
``a + b + c`` matches a pattern ``?x + (?y + ?z)`` in any grouping.  At the
top of a chain the engine also tries every sub-chain:
``((a ^ b) + c) + 2*(a & b)`` is simplified by the rule for
``(?x ^ ?y) + 2*(?x & ?y)`` to ``(a + b) + c``.

Termination
-----------
A rule is *shrinking* when every instance of its replacement is strictly
smaller than the matched instance of each spelling of its pattern: it has
fewer nodes, or as many nodes and fewer unary operations (``-~x => x + 1``).
This is checked statically: no wildcard occurs more often in the replacement
than in the pattern, and the replacement is smaller when each wildcard
stands for a single node and each constant-only part of the replacement for
one constant.  Every rewrite with a shrinking rule decreases the pair (node
count, unary-operation count) of the tree, so rewriting with shrinking rules
alone always terminates.
Non-shrinking rules are allowed, but each may fire at most ``max_fires``
times per :meth:`RewriteEngine.simplify` call.  On top of that, every call
is bounded by ``max_iterations`` rounds and ``max_steps`` rule applications,
so the engine halts for any rule set.

Widths
------
New nodes introduced by a replacement take the width of the matched
expression; operands of extensions, shift amounts and comparison operands
take the width of the wildcard they contain.  Constant-only parts of a
replacement (``?a + ?b``, ``log2(?c)``, ``W - 1``) are always evaluated when
the rule fires.  A rewrite that would change the width of the expression,
or that would build operands of mismatched widths, is discarded.  When a
comparison is rewritten into a plain value inside a larger expression, the
value is converted to the width its consumer expects.

Soundness guard
---------------
An optional *guard* (see :mod:`.guard`) is asked before every rewrite
whether the rule is known to be correct at the exact widths of the match
(the root width and the width of every free operand); the plugin uses it to
verify rules lazily at widths that were not checked when they were loaded.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from .canonical import NARROW_RULE_NAME, flatten, has_low_part, is_comparison, is_consistent, narrow, pattern_variants
from .errors import ConfigError, EvalError, ExprError, ParseError, PatternError, RuleError
from .evaluate import EvalEnv, binary_value, compile_expr, unary_value
from .expr import (
    AC_OPS,
    COMPARISON_OPS,
    FREE_OPERAND_OPS,
    META_OPS,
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
    iter_nodes,
)
from .limits import (
    DEFAULT_MAX_FIRES,
    MAX_AC_OPERANDS,
    MAX_ITERATIONS,
    MAX_MATCH_STEPS,
    MAX_REWRITE_STEPS,
    MAX_RULE_WIDTHS,
    MAX_WIDTH,
)
from .matcher import Bindings, Matcher, root_check_width
from .pattern import (
    WidthRef,
    WildConst,
    Wildcard,
    is_valid_rule_name,
    parse_rule_parts,
    validate_pattern,
    value_width,
    wildcard_counts,
)
from .printer import format_rule_text

__all__ = [
    "RewriteRule",
    "RewriteStep",
    "RewriteResult",
    "RewriteEngine",
    "RuleMatch",
    "instantiate",
    "parse_rule",
    "is_shrinking",
    "fold_constant",
    "FOLD_RULE_NAME",
    "NARROW_RULE_NAME",
]

#: Rule name recorded in traces for constant folding.
FOLD_RULE_NAME = "constant_fold"
#: Most sub-chains tried per rule at the top of one associative chain.
_MAX_SUBCHAINS = 64


def _replace_wildcards(node: Expr, table: Mapping[str, Expr]) -> Expr:
    if isinstance(node, Wildcard):
        return table[node.name]
    children = node.children()
    if not children:
        return node
    return node.with_children([_replace_wildcards(child, table) for child in children])


def _constant_only(node: Expr) -> bool:
    """Whether ``node`` is built from constants, constant wildcards and ``W`` only."""
    for item in iter_nodes(node):
        if isinstance(item, (Const, WildConst, WidthRef)):
            continue
        if isinstance(item, (BinOp, UnaryOp)):
            continue
        return False
    return True


def _effective_size(node: Expr) -> Tuple[int, int]:
    """Node count and unary-operation count, with every constant-only subtree counted as one constant."""
    if _constant_only(node):
        return 1, 0
    nodes, unary = 1, int(isinstance(node, UnaryOp))
    for child in node.children():
        child_nodes, child_unary = _effective_size(child)
        nodes += child_nodes
        unary += child_unary
    return nodes, unary


def is_shrinking(pattern: Expr, replacement: Expr) -> bool:
    """Whether every instance of ``replacement`` is smaller than the matching instance of ``pattern``.

    *Smaller* is lexicographic: fewer nodes, or as many nodes and fewer unary
    operations (``-~x => x + 1``).  No wildcard may occur more often in the
    replacement than in the pattern, so the bound parts cannot make the
    replacement grow, and every rewrite with shrinking rules decreases the
    pair (node count, unary-operation count) of the whole tree.
    """
    pattern_counts = wildcard_counts(pattern)
    replacement_counts = wildcard_counts(replacement)
    for name, count in replacement_counts.items():
        if count > pattern_counts.get(name, 0):
            return False
    pattern_unary = sum(1 for node in iter_nodes(pattern) if isinstance(node, UnaryOp))
    return (pattern.node_count, pattern_unary) > _effective_size(replacement)


def _infer_width(template: Expr, bindings: Mapping[str, Expr]) -> int:
    """Width a width-less template subtree will have, judged from the wildcards it contains (0 if unknown)."""
    stack = [template]
    while stack:
        node = stack.pop()
        if isinstance(node, Wildcard):
            bound = bindings.get(node.name)
            found = value_width(bound) if isinstance(bound, Expr) else 0
            if found:
                return found
            continue
        if isinstance(node, (BinOp, UnaryOp)) and node.width and not is_comparison(node):
            return node.width
        if isinstance(node, (Var, Opaque)) and node.width:
            return node.width
        if isinstance(node, BinOp):
            if node.op in COMPARISON_OPS:
                continue
            stack.append(node.left)
        elif isinstance(node, UnaryOp) and node.op not in FREE_OPERAND_OPS:
            stack.append(node.expr)
    return 0


class _Instantiation:
    __slots__ = ("bindings", "root_width", "matched")

    def __init__(self, bindings: Mapping[str, Expr], root_width: int, matched: Optional[Expr] = None) -> None:
        self.bindings = bindings
        self.root_width = root_width
        self.matched = matched

    def build(self, template: Expr, width: int) -> Tuple[Expr, bool]:
        """The instantiated node and whether ``template`` was constant-only."""
        if isinstance(template, Wildcard):
            try:
                bound = self.bindings[template.name]
            except KeyError:
                raise RuleError(f"no binding for ?{template.name}") from None
            return bound, isinstance(template, WildConst) and isinstance(bound, Const)
        if isinstance(template, WidthRef):
            if not self.root_width:
                raise RuleError("W is unknown for an expression of unknown width")
            return Const(self.root_width, width), True
        if isinstance(template, Const):
            return (template if template.width or not width else Const(template.value, width)), True
        if isinstance(template, Var):
            return (template if template.width or not width else Var(template.name, width)), False
        if isinstance(template, Opaque):
            return (template if template.width or not width else Opaque(template.text, width, template.tag)), False
        if isinstance(template, BinOp):
            return self._binop(template, width)
        if isinstance(template, UnaryOp):
            node_width = template.width or width
            if template.op in FREE_OPERAND_OPS:
                operand_width = template.expr.width or _infer_width(template.expr, self.bindings)
            else:
                operand_width = node_width
            operand, constant = self.build(template.expr, operand_width)
            return self._fold(UnaryOp(template.op, operand, node_width), constant)
        if isinstance(template, Load):
            size = template.size or (width // 8 if width and width % 8 == 0 else 0)
            return Load(self.build(template.addr, 0)[0], size), False
        if isinstance(template, Store):
            addr = self.build(template.addr, 0)[0]
            value = self.build(template.value, template.size * 8)[0]
            return Store(addr, value, template.size), False
        if isinstance(template, Call):
            # A call rewritten into a call keeps its parameter positions, so new arguments take the width of
            # the argument they replace.
            original = self.matched if isinstance(self.matched, Call) and len(self.matched.args) == len(template.args) else None
            self.matched = None
            target = self.build(template.target, original.target.width if original is not None else 0)[0]
            args = [self.build(arg, original.args[index].width if original is not None else 0)[0]
                    for index, arg in enumerate(template.args)]
            return Call(target, args), False
        if isinstance(template, Phi):
            return Phi([self.build(item, width)[0] for item in template.vars]), False
        raise RuleError(f"cannot instantiate {type(template).__name__}")

    def _binop(self, template: BinOp, width: int) -> Tuple[Expr, bool]:
        if template.op in COMPARISON_OPS:
            node_width = template.width or _infer_width(template.left, self.bindings) or _infer_width(
                template.right, self.bindings) or width
            left, left_const = self.build(template.left, node_width)
            right, right_const = self.build(template.right, node_width)
        else:
            node_width = template.width or width
            left, left_const = self.build(template.left, node_width)
            if template.op in SHIFT_OPS:
                amount_width = template.right.width or _infer_width(template.right, self.bindings) or node_width
                right, right_const = self.build(template.right, amount_width)
            else:
                right, right_const = self.build(template.right, node_width)
        return self._fold(BinOp(template.op, left, right, node_width), left_const and right_const)

    @staticmethod
    def _fold(node: Expr, constant: bool) -> Tuple[Expr, bool]:
        if not constant:
            return node, False
        if _undefined(node):
            raise RuleError("a constant expression in the replacement is undefined here")
        folded = fold_constant(node, strict=True)
        return (node if folded is None else folded), True


def _undefined(node: Expr) -> bool:
    """Whether a constant-only operation is undefined (division by zero, ``log2(0)``...)."""
    try:
        if isinstance(node, BinOp) and node.width and isinstance(node.left, Const) and isinstance(node.right, Const):
            binary_value(node.op, node.left.value, node.right.value, node.width)
        elif isinstance(node, UnaryOp) and node.width and isinstance(node.expr, Const):
            unary_value(node.op, node.expr.value, node.width, node.expr.width or node.width)
    except EvalError:
        return True
    return False


def instantiate(
    template: Expr,
    bindings: Mapping[str, Expr],
    width: int = 0,
    root_width: Optional[int] = None,
    matched: Optional[Expr] = None,
) -> Expr:
    """Substitute ``bindings`` into ``template``; new nodes of width 0 get ``width``.

    ``root_width`` is the value of ``W`` (default: ``width``).  Constant-only
    subtrees of the template are evaluated; one that is undefined (``log2(0)``,
    a division by zero) raises :class:`~.errors.RuleError`.  ``matched`` is
    the expression the rule matched; when both it and the template are calls
    with the same number of arguments, new arguments take the widths of the
    arguments they replace.
    """
    builder = _Instantiation(bindings, width if root_width is None else root_width, matched)
    return builder.build(template, width)[0]


def _check_widths(widths: Any) -> Optional[Tuple[int, ...]]:
    if widths is None:
        return None
    if isinstance(widths, (str, bytes)) or not hasattr(widths, "__iter__"):
        raise RuleError("widths must be a sequence of bit widths")
    found = set()
    for width in widths:
        if isinstance(width, bool) or not isinstance(width, int) or not 1 <= width <= MAX_WIDTH:
            raise RuleError(f"rule widths must be integers between 1 and {MAX_WIDTH}")
        found.add(int(width))
        if len(found) > MAX_RULE_WIDTHS:
            raise RuleError(f"a rule may list at most {MAX_RULE_WIDTHS} widths")
    if not found:
        raise RuleError("widths must not be empty (use None for every width)")
    return tuple(sorted(found))


def _check_pattern_nodes(pattern: Expr) -> None:
    for node in iter_nodes(pattern):
        if isinstance(node, WidthRef):
            raise RuleError("W (the matched width) can only be used in the replacement or a where clause")
        if isinstance(node, UnaryOp) and node.op in META_OPS:
            raise RuleError(f"{node.op.value}() can only be used in the replacement or a where clause")


def _check_replacement_nodes(replacement: Expr) -> None:
    stack = [replacement]
    while stack:
        node = stack.pop()
        if _constant_only(node):
            continue
        if isinstance(node, WidthRef) or (isinstance(node, UnaryOp) and node.op in META_OPS):
            raise RuleError(f"{'W' if isinstance(node, WidthRef) else node.op.value + '()'} in the replacement "
                            "may only be applied to constants")
        stack.extend(node.children())


def _check_guards(guards: Any, pattern_wildcards: Mapping[str, Wildcard]) -> Tuple[Expr, ...]:
    if isinstance(guards, (str, bytes)) or not hasattr(guards, "__iter__"):
        raise RuleError("where conditions must be a sequence of expressions")
    checked: List[Expr] = []
    for guard in guards:
        if not isinstance(guard, Expr):
            raise RuleError("where conditions must be expressions")
        for node in iter_nodes(guard):
            if isinstance(node, Wildcard):
                if not isinstance(pattern_wildcards.get(node.name), WildConst):
                    raise RuleError(f"where clauses can only use constant wildcards of the pattern, not ?{node.name}")
            elif not isinstance(node, (Const, WidthRef, BinOp, UnaryOp)):
                raise RuleError("where clauses can only use constants, constant wildcards, W and operators")
        try:
            checked.append(_replace_wildcards(guard, pattern_wildcards))
        except ExprError as exc:
            raise RuleError(str(exc)) from None
    return tuple(checked)


def _root_key(node: Expr) -> tuple:
    if isinstance(node, (BinOp, UnaryOp)):
        return (type(node), node.op)
    return (type(node), None)


def _guard_width(expr: Expr, width: int) -> int:
    """The root width a rule is checked at for ``expr``.

    Stores are checked at their size; a call has no width of its own (every
    operand is an operand-width slot), so a call rewritten into a call is
    checked at 64 bits and one rewritten into a value at the value's width.
    """
    return width or root_check_width(expr)


@dataclass(frozen=True)
class RuleMatch:
    """One successful application of a rule at the root of an expression."""

    result: Expr
    bindings: Mapping[str, Expr]
    variant: int
    slots: Tuple[int, ...]


class RewriteRule:
    """``pattern => replacement [where guards]``, optionally restricted to some widths."""

    __slots__ = ("pattern", "replacement", "name", "widths", "guards", "shrinking", "variants", "_keys",
                 "_matchers", "_plain_matchers", "_guard_cache", "_hash")

    def __init__(
        self,
        pattern: Expr,
        replacement: Expr,
        name: str = "rule",
        widths: Optional[Iterable[int]] = None,
        guards: Iterable[Expr] = (),
    ) -> None:
        if not isinstance(pattern, Expr) or not isinstance(replacement, Expr):
            raise RuleError("pattern and replacement must be expressions")
        if isinstance(pattern, Wildcard):
            raise RuleError("the pattern must not be a bare wildcard (it would rewrite every expression)")
        if isinstance(pattern, Store) != isinstance(replacement, Store):
            raise RuleError("a store can only be rewritten into a store, and a value into a value")
        if not is_valid_rule_name(name):
            raise RuleError(f"invalid rule name {name!r} (use letters, digits, '_' and '.')")
        try:
            pattern_wildcards = validate_pattern(pattern)
            replacement_wildcards = validate_pattern(replacement)
        except PatternError as exc:
            raise RuleError(str(exc)) from None
        for wildcard in replacement_wildcards:
            if wildcard not in pattern_wildcards:
                raise RuleError(f"the replacement uses ?{wildcard}, which the pattern does not bind")
        _check_pattern_nodes(pattern)
        try:
            replacement = _replace_wildcards(replacement, pattern_wildcards)
        except ExprError as exc:
            raise RuleError(str(exc)) from None
        _check_replacement_nodes(replacement)
        checked_guards = _check_guards(guards, pattern_wildcards)
        variants = pattern_variants(pattern)
        set_ = object.__setattr__
        set_(self, "pattern", pattern)
        set_(self, "replacement", replacement)
        set_(self, "name", name)
        set_(self, "widths", _check_widths(widths))
        set_(self, "guards", checked_guards)
        set_(self, "variants", variants)
        set_(self, "_keys", tuple(_root_key(variant) for variant in variants))
        set_(self, "shrinking", all(is_shrinking(variant, replacement) for variant in variants))
        predicate = self._guards_hold if checked_guards else None
        set_(self, "_matchers", tuple(Matcher(v, True, associative=True, predicate=predicate) for v in variants))
        set_(self, "_plain_matchers", tuple(Matcher(v, False, predicate=predicate) for v in variants))
        set_(self, "_guard_cache", {})
        set_(self, "_hash", hash((pattern, replacement, name, self.widths, checked_guards)))

    @classmethod
    def parse(cls, text: str, default_name: str = "rule") -> "RewriteRule":
        """Parse ``[name:] pattern => replacement [where conditions] [@ widths]``."""
        return parse_rule(text, default_name)

    @property
    def text(self) -> str:
        """Canonical rule text (parses back to an equal rule)."""
        return format_rule_text(self.name, self.pattern, self.replacement, self.widths, self.guards)

    @property
    def root_keys(self) -> Tuple[tuple, ...]:
        """Root operation of each pattern spelling (used to index rules)."""
        return tuple(dict.fromkeys(self._keys))

    def applies_to_width(self, width: int) -> bool:
        return self.widths is None or width in self.widths

    def _guards_hold(self, bindings: Bindings, width: int) -> bool:
        if not width:
            return False
        compiled = self._guard_cache.get(width)
        if compiled is None:
            compiled = tuple(compile_expr(guard, width) for guard in self.guards)
            self._guard_cache[width] = compiled
        values = {}
        for name, bound in bindings.items():
            if isinstance(bound, Const):
                values["?" + name] = bound.value
        env = EvalEnv(values, width)
        try:
            return all(evaluate(env) != 0 for evaluate in compiled)
        except EvalError:
            return False

    def match(self, expr: Expr, commutative: bool = True) -> Optional[Bindings]:
        matchers = self._matchers if commutative else self._plain_matchers
        for matcher in matchers:
            found = matcher.match(expr)
            if found is not None:
                return found
        return None

    def apply(self, expr: Expr, commutative: bool = True, max_match_steps: int = MAX_MATCH_STEPS) -> Optional[Expr]:
        """Rewrite ``expr`` at its root; ``None`` when the rule does not apply."""
        return self.apply_detailed(expr, commutative, max_match_steps)[0]

    def apply_detailed(
        self, expr: Expr, commutative: bool = True, max_match_steps: int = MAX_MATCH_STEPS
    ) -> Tuple[Optional[Expr], bool]:
        """Like :meth:`apply`, plus whether a match search ran out of budget."""
        found, exhausted = self.rewrite(expr, commutative, max_match_steps)
        return (None if found is None else found.result), exhausted

    def rewrite(
        self,
        expr: Expr,
        commutative: bool = True,
        max_match_steps: int = MAX_MATCH_STEPS,
        guard: Any = None,
    ) -> Tuple[Optional[RuleMatch], bool]:
        """Rewrite ``expr`` at its root through any spelling of the pattern.

        ``guard`` (optional) must accept ``(rule, variant, width, slots)``
        before a rewrite is returned.  Returns the match (or ``None``) and
        whether a search ran out of budget.
        """
        if not isinstance(expr, Expr):
            raise ExprError(f"cannot rewrite {type(expr).__name__}")
        if not self.applies_to_width(root_check_width(expr)):
            return None, False
        key = _root_key(expr)
        matchers = self._matchers if commutative else self._plain_matchers
        exhausted = False
        for variant, matcher in enumerate(matchers):
            if self._keys[variant] != key:
                continue
            found = matcher.search(expr, max_match_steps)
            exhausted = exhausted or found.exhausted
            if found.bindings is None:
                continue
            width = expr.width
            if not width and isinstance(expr, Call) and not isinstance(self.replacement, Call):
                width = _infer_width(self.replacement, found.bindings)  # a call rewritten into a value
            if guard is not None and not guard.allows(self, variant, _guard_width(expr, width), found.slots):
                continue
            try:
                result = instantiate(self.replacement, found.bindings, width, matched=expr)
            except (ExprError, RuleError):
                continue
            expected, produced = value_width(expr), value_width(result)
            if expected and produced and produced != expected:
                continue
            if not is_consistent(result):
                continue
            return RuleMatch(result, found.bindings, variant, found.slots), exhausted
        return None, exhausted

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError("RewriteRule objects are immutable")

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, RewriteRule):
            return NotImplemented
        return (
            self.name == other.name
            and self.widths == other.widths
            and self.pattern == other.pattern
            and self.replacement == other.replacement
            and self.guards == other.guards
        )

    def __ne__(self, other: object) -> bool:
        result = self.__eq__(other)
        return result if result is NotImplemented else not result

    def __hash__(self) -> int:
        return self._hash

    def __repr__(self) -> str:
        return f"RewriteRule.parse({self.text!r})"


def parse_rule(text: str, default_name: str = "rule") -> RewriteRule:
    """Parse one rule line; ``default_name`` is used when the text has no ``name:`` prefix."""
    parts = parse_rule_parts(text)
    try:
        return RewriteRule(parts.pattern, parts.replacement, parts.name or default_name, parts.widths, parts.guards)
    except RuleError as exc:
        raise ParseError(str(exc)) from None


class RewriteStep(tuple):
    """One rule application: ``(rule, before, after)``."""

    __slots__ = ()

    def __new__(cls, rule: str, before: Expr, after: Expr) -> "RewriteStep":
        return tuple.__new__(cls, (rule, before, after))

    @property
    def rule(self) -> str:
        return self[0]

    @property
    def before(self) -> Expr:
        return self[1]

    @property
    def after(self) -> Expr:
        return self[2]


@dataclass(frozen=True)
class RewriteResult:
    """Outcome of :meth:`RewriteEngine.simplify`.

    ``reason`` is ``"fixpoint"`` (no rule applies anywhere), ``"max_fires"``
    (a non-shrinking rule reached its fire limit), ``"max_steps"``,
    ``"max_iterations"`` or ``"stopped"`` (the caller's stop signal fired;
    ``expr`` holds the rewrites made until then).
    """

    original: Expr
    expr: Expr
    steps: Tuple[RewriteStep, ...] = ()
    iterations: int = 0
    reason: str = "fixpoint"
    match_budget_exhausted: int = field(default=0)

    @property
    def changed(self) -> bool:
        return self.expr != self.original

    @property
    def rules_applied(self) -> Tuple[str, ...]:
        """Names of the rules that fired, in first-use order."""
        seen: Dict[str, None] = {}
        for step in self.steps:
            seen.setdefault(step.rule, None)
        return tuple(seen)


def fold_constant(node: Expr, strict: bool = False) -> Optional[Const]:
    """Evaluate an operation whose operands are all constants (width must be known).

    Shifts by the width or more are left alone (processors disagree on their
    result).  ``popcount``/``log2``/``pow2`` and ``W`` are folded only with
    ``strict=True`` (constant parts of a replacement); elsewhere they cannot
    occur.
    """
    if isinstance(node, BinOp):
        if not node.width:
            return None
        if not isinstance(node.left, Const) or not isinstance(node.right, Const):
            return None
        if node.op in (Op.LSL, Op.LSR, Op.ASR) and not 0 <= node.right.value < node.width:
            return None
        try:
            return Const(binary_value(node.op, node.left.value, node.right.value, node.width), node.width)
        except EvalError:
            return None
    if isinstance(node, UnaryOp):
        if not node.width or not isinstance(node.expr, Const):
            return None
        if node.op in META_OPS and not strict:
            return None
        operand_width = node.expr.width
        if node.op in FREE_OPERAND_OPS:
            if not operand_width:
                return None
        else:
            operand_width = operand_width or node.width
        try:
            return Const(unary_value(node.op, node.expr.value, node.width, operand_width), node.width)
        except EvalError:
            return None
    return None


class _StoppableGuard:
    """Hands the caller's stop signal of one :meth:`RewriteEngine.simplify` call to a guard that accepts it."""

    __slots__ = ("guard", "should_stop")

    def __init__(self, guard: Any, should_stop: Callable[[], bool]) -> None:
        self.guard = guard
        self.should_stop = should_stop

    def allows(self, rule: "RewriteRule", variant: int, width: int, slots: Sequence[int]) -> bool:
        return bool(self.guard.allows(rule, variant, width, slots, should_stop=self.should_stop))


class _Run:
    __slots__ = ("fires", "steps", "trace", "fired", "normal", "changed", "steps_exhausted", "fire_limited",
                 "budget_exhausted", "should_stop", "stopped", "guard")

    def __init__(self, rule_count: int, guard: Any = None, should_stop: Optional[Callable[[], bool]] = None) -> None:
        self.fires = [0] * rule_count
        self.steps = 0
        self.trace: List[RewriteStep] = []
        #: Rule position behind each trace entry (None for a constant fold), for :meth:`rollback`.
        self.fired: List[Optional[int]] = []
        self.normal: set = set()
        self.changed = False
        self.steps_exhausted = False
        self.fire_limited = False
        self.budget_exhausted = 0
        self.should_stop = should_stop
        self.stopped = False
        if guard is not None and should_stop is not None and getattr(guard, "accepts_should_stop", False):
            guard = _StoppableGuard(guard, should_stop)
        self.guard = guard

    def record(self, step: RewriteStep, position: Optional[int]) -> None:
        """Append a rewrite to the trace (``position`` None: a constant fold)."""
        self.trace.append(step)
        self.fired.append(position)

    def rollback(self, length: int) -> None:
        """Undo every rewrite recorded after the first ``length`` trace entries."""
        while len(self.trace) > length:
            self.trace.pop()
            position = self.fired.pop()
            self.steps -= 1
            if position is not None:
                self.fires[position] -= 1

    def halted(self) -> bool:
        """Whether the caller's stop signal fired (polled before every match attempt)."""
        if not self.stopped and self.should_stop is not None and self.should_stop():
            self.stopped = True
        return self.stopped


def _check_positive(value: Any, what: str, upper: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= upper:
        raise ConfigError(f"{what} must be an integer between 1 and {upper}")
    return int(value)


def _child_contexts(node: Expr) -> Tuple[int, ...]:
    """Width each child's value must have inside ``node`` (0: free or unknown)."""
    if isinstance(node, BinOp):
        if node.op in SHIFT_OPS:
            return (node.width, 0)
        return (node.width, node.width)
    if isinstance(node, UnaryOp):
        return (0,) if node.op in FREE_OPERAND_OPS else (node.width,)
    if isinstance(node, Store):
        return (0, node.size * 8)
    if isinstance(node, Phi):
        return (node.width,) * len(node.vars)
    return (0,) * len(node.children())


def _adapt(before: Expr, after: Expr, context: int) -> Expr:
    """Give a value that replaced a comparison the width its consumer expects."""
    if not context or not is_comparison(before) or is_comparison(after):
        return after
    width = after.width
    if not width or width == context:
        return after
    if isinstance(after, Const):
        return Const(after.value, context)
    return UnaryOp(Op.LOW_PART if width > context else Op.ZX, after, context)


class RewriteEngine:
    """Applies an ordered list of rules everywhere in an expression.

    Each round walks the tree bottom-up; at every node the first applicable
    rule (in list order) fires once, and the parent is then examined with its
    new children.  Rounds repeat until nothing changes.  The engine keeps no
    state between calls, so one instance may be shared by threads.

    ``guard`` (see :mod:`.guard`) is consulted before every rule rewrite;
    ``associative`` enables matching sub-chains of associative operations;
    ``narrow`` lets the engine retry an expression with its low parts pushed
    down (:func:`~.canonical.narrow`) and keep that result when it is smaller.
    """

    def __init__(
        self,
        rules: Iterable[RewriteRule],
        commutative: bool = True,
        max_fires: int = DEFAULT_MAX_FIRES,
        max_steps: int = MAX_REWRITE_STEPS,
        fold_constants: bool = False,
        match_steps: int = MAX_MATCH_STEPS,
        guard: Any = None,
        associative: bool = True,
        narrow: bool = True,
    ) -> None:
        items = tuple(rules)
        names = set()
        for rule in items:
            if not isinstance(rule, RewriteRule):
                raise RuleError(f"expected RewriteRule objects, got {type(rule).__name__}")
            if rule.name in names:
                raise RuleError(f"duplicate rule name {rule.name!r}")
            names.add(rule.name)
        if guard is not None and not callable(getattr(guard, "allows", None)):
            raise ConfigError("guard must have an allows(rule, variant, width, slots) method")
        self.rules: Tuple[RewriteRule, ...] = items
        self.commutative = bool(commutative)
        self.max_fires = _check_positive(max_fires, "max_fires", MAX_REWRITE_STEPS)
        self.max_steps = _check_positive(max_steps, "max_steps", 10 * MAX_REWRITE_STEPS)
        self.fold_constants = bool(fold_constants)
        self.match_steps = _check_positive(match_steps, "match_steps", 100 * MAX_MATCH_STEPS)
        self.guard = guard
        self.associative = bool(associative) and self.commutative
        self.narrow = bool(narrow)
        index: Dict[tuple, List[int]] = {}
        chain_sizes: Dict[Tuple[int, Op], Tuple[int, ...]] = {}
        for position, rule in enumerate(items):
            for key in rule.root_keys:
                index.setdefault(key, []).append(position)
                if key[0] is BinOp and key[1] in AC_OPS:
                    sizes = sorted({len(chain) for chain in _pattern_chains(rule, key[1])})
                    chain_sizes[(position, key[1])] = tuple(size for size in sizes if size >= 2)
        self._index = {key: tuple(value) for key, value in index.items()}
        self._chain_sizes = chain_sizes
        #: Node types some rule matches at its root (``Store``, ``Call``, ``BinOp``...).
        self.root_kinds = frozenset(key[0] for key in self._index)

    def apply_all(self, expr: Expr, max_iterations: int = 100) -> Expr:
        """The simplified expression (see :meth:`simplify`)."""
        return self.simplify(expr, max_iterations).expr

    def simplify(self, expr: Expr, max_iterations: int = 100,
                 should_stop: Optional[Callable[[], bool]] = None) -> RewriteResult:
        """Rewrite ``expr`` until no rule applies or a limit is reached.

        ``should_stop`` (a callable, for example a task's cancel flag) is
        polled before every match attempt and handed to a guard that accepts
        it; once it returns true the rewrites made so far are returned with
        reason ``"stopped"``.
        """
        if not isinstance(expr, Expr):
            raise ExprError(f"cannot simplify {type(expr).__name__}")
        max_iterations = _check_positive(max_iterations, "max_iterations", MAX_ITERATIONS)
        if should_stop is not None and not callable(should_stop):
            raise ConfigError("should_stop must be callable")
        result = self._simplify(expr, max_iterations, should_stop)
        if self.narrow and result.reason != "stopped" and has_low_part(expr):
            narrowed = narrow(expr)
            if narrowed != expr:
                alternative = self._simplify(narrowed, max_iterations, should_stop)
                if alternative.expr.node_count < result.expr.node_count:
                    steps = (RewriteStep(NARROW_RULE_NAME, expr, narrowed),) + alternative.steps
                    result = RewriteResult(
                        expr, alternative.expr, steps, alternative.iterations, alternative.reason,
                        result.match_budget_exhausted + alternative.match_budget_exhausted,
                    )
        return result

    def _simplify(self, expr: Expr, max_iterations: int,
                  should_stop: Optional[Callable[[], bool]] = None) -> RewriteResult:
        run = _Run(len(self.rules), self.guard, should_stop)
        current = expr
        iterations = 0
        reason = "max_iterations"
        for _ in range(max_iterations):
            iterations += 1
            run.changed = False
            current = self._round(current, run, 0)
            if run.stopped:
                reason = "stopped"
                break
            if run.steps_exhausted:
                reason = "max_steps"
                break
            if not run.changed:
                reason = "max_fires" if run.fire_limited else "fixpoint"
                break
        return RewriteResult(expr, current, tuple(run.trace), iterations, reason, run.budget_exhausted)

    def _round(self, node: Expr, run: _Run, context: int) -> Expr:
        if node in run.normal:
            return node
        children = node.children()
        settled = True
        if children:
            contexts = _child_contexts(node)
            mark, changed = len(run.trace), run.changed
            rebuilt = [self._round(child, run, ctx) for child, ctx in zip(children, contexts)]
            settled = all(child in run.normal for child in rebuilt)
            if any(new is not old for new, old in zip(rebuilt, children)):
                try:
                    node = node.with_children(rebuilt)
                except ExprError:
                    # A non-shrinking rule grew the tree past a limit: keep the old subtree and
                    # forget the discarded child rewrites, so the trace matches the result.
                    run.rollback(mark)
                    run.changed = changed
                    run.fire_limited = True
                    return node
        rewritten = self._rewrite_here(node, run)
        if rewritten is None:
            if settled and not run.stopped:
                run.normal.add(node)
            return node
        try:
            adapted = _adapt(node, rewritten, context)
        except ExprError:
            # The replacement cannot take its consumer's width within the size limits: keep the old node.
            run.rollback(len(run.trace) - 1)
            run.fire_limited = True
            return node
        run.changed = True
        return adapted

    def _rewrite_here(self, node: Expr, run: _Run) -> Optional[Expr]:
        if run.steps >= self.max_steps:
            run.steps_exhausted = True
            return None
        if run.halted():
            return None
        if self.fold_constants:
            folded = fold_constant(node)
            if folded is not None and folded != node:
                run.steps += 1
                run.record(RewriteStep(FOLD_RULE_NAME, node, folded), None)
                return folded
        positions = self._index.get(_root_key(node), ())
        for position in positions:
            result = self._try(position, node, run)
            if result is not None:
                run.record(RewriteStep(self.rules[position].name, node, result), position)
                return result
        if self.associative and isinstance(node, BinOp) and node.op in AC_OPS and positions:
            return self._rewrite_subchain(node, positions, run)
        return None

    def _try(self, position: int, node: Expr, run: _Run) -> Optional[Expr]:
        rule = self.rules[position]
        if not rule.shrinking and run.fires[position] >= self.max_fires:
            run.fire_limited = True
            return None
        found, exhausted = rule.rewrite(node, self.commutative, self.match_steps, run.guard)
        if exhausted:
            run.budget_exhausted += 1
        if found is None or found.result == node:
            return None
        run.fires[position] += 1
        run.steps += 1
        return found.result

    def _rewrite_subchain(self, node: BinOp, positions: Sequence[int], run: _Run) -> Optional[Expr]:
        operands = flatten(node)
        count = len(operands)
        if not 3 <= count <= MAX_AC_OPERANDS:
            return None
        op, width = node.op, node.width
        for position in positions:
            rule = self.rules[position]
            for size in self._chain_sizes.get((position, op), ()):
                if size >= count:
                    continue
                for chosen in itertools.islice(itertools.combinations(range(count), size), _MAX_SUBCHAINS):
                    if run.steps >= self.max_steps:
                        run.steps_exhausted = True
                        return None
                    if run.halted():
                        return None
                    picked = [operands[i] for i in chosen]
                    try:
                        sub = picked[0]
                        for item in picked[1:]:
                            sub = BinOp(op, sub, item, width)
                    except ExprError:
                        continue  # this grouping would be too deep or too large
                    result = self._try(position, sub, run)
                    if result is None:
                        continue
                    rest = [operands[i] for i in range(count) if i not in chosen]
                    try:
                        new = result
                        for item in rest:
                            new = BinOp(op, new, item, width)
                    except ExprError:
                        # Re-associated, the chain would pass a size limit: skip this sub-chain rewrite.
                        run.fires[position] -= 1
                        run.steps -= 1
                        continue
                    run.record(RewriteStep(rule.name, node, new), position)
                    return new
        return None


def _pattern_chains(rule: RewriteRule, op: Op) -> List[List[Expr]]:
    chains = []
    for variant in rule.variants:
        if isinstance(variant, BinOp) and variant.op is op:
            stack: List[Expr] = [variant]
            items: List[Expr] = []
            while stack:
                item = stack.pop()
                if isinstance(item, BinOp) and item.op is op and (not item.width or item.width == variant.width):
                    stack.append(item.right)
                    stack.append(item.left)
                else:
                    items.append(item)
            chains.append(items)
    return chains


def rules_by_name(rules: Sequence[RewriteRule]) -> Dict[str, RewriteRule]:
    """Index rules by name (later duplicates are ignored)."""
    table: Dict[str, RewriteRule] = {}
    for rule in rules:
        table.setdefault(rule.name, rule)
    return table
