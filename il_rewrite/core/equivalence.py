"""Randomised (and, for small domains, exhaustive) equivalence checking of rules.

:func:`verify_rule` evaluates both sides of a rule under many assignments
of the wildcards (and of any literal variables) at a fixed root width and
reports whether they always agree.  Evaluation follows :mod:`.evaluate`;
undefined behaviour must match exactly: a rule whose pattern is undefined
(say, divides by zero) where its replacement is defined, or the other way
round, is *not* equivalent.  Loads, calls and opaque nodes are
uninterpreted functions shared by both sides of one sample.

Operand widths
--------------
Some positions of a pattern do not get their width from their parent: the
operand of ``sx``/``zx``/``low``/``bool_to_int``, the operands of a nested
comparison, shift amounts, addresses and call arguments (the matcher's
*operand-width slots*, :func:`~.matcher.free_slots`).  A rule is checked
for each assignment of widths to those slots (a *signature*): with
``sx(?x) => zx(?x)`` at 32 bits, ``?x`` is also tried at 8 and 16 bits,
which shows the rule is wrong.  :func:`signatures` lists the assignments
checked up front (8, 16, 32, 64 and 128 bits for extension operands, the
root width and 8 bits for shift amounts...); the rewrite engine's guard
(:mod:`.guard`) checks the exact signature of any other match before the
rule may fire there.  Signatures under which the rule cannot match, or
under which its replacement cannot be built consistently, are skipped.

Shifts by the width or more are checked under both conventions processors
use (a saturating result, and the amount taken modulo the width), so a rule
must hold whatever the architecture does.

A sized node in a same-width position fixes the width of the whole pattern
(:func:`forced_width`): ``?x::32 & 0xffffffff`` can only match 32-bit
expressions, so at any other root width the rule "does not apply" and
nothing is checked (``equivalent=True``, :attr:`EquivalenceResult.vacuous`).

Sampling
--------
Values are drawn deterministically from a generator seeded with the rule
text, the width and ``seed``: a mix of uniform values, corner cases (0, 1,
all-ones, sign bit...), values related to earlier ones (equal, complement,
negation, successor), small shift amounts and, for constant wildcards,
powers of two.  ``where`` conditions filter the draws; a condition of the
form ``?a == expr`` (or ``?a + ?b == expr`` and similar) is solved for one
wildcard instead of waiting for a lucky draw.  The rule's own literals
seed the draws as well: values derived from each constant ``c`` (``c``,
``c +- 1``, ``~c``, ``-c``, and ``c ^ k``, ``c + k``, ``c - k`` for two
constants) and, for every comparison in the rule, inputs solved so that its
operands are equal or one apart (:class:`_Inverter` undoes ``+ - ^ ~``,
negation, multiplication by a constant through a modular inverse, squares
through a modular square root, masks, known shifts and rotations, signed
and unsigned division and remainder on either side, and the extensions;
when that walk cannot hit the target, because a symbol occurs more than
once as in ``x * (x + 1)``, the input is searched for bit by bit from the
least significant bit, which is complete for ``+ - * & | ^ ~`` and
negation).  Those values are also checked deterministically on top of the
random samples (``literal``), so ``?x == 0xdeadbeef => 0 @ 32`` and
``(?x * ?x) == 0x10000 => 0 @ 32`` cannot slip through at 32 bits.  When
the whole input space has at most ``samples`` points, or at most 65,536
points of at most 8-bit values (two 8-bit wildcards), every point is
checked instead (``exhaustive=True``), which is a proof for that
signature.  Otherwise, for up to four inputs, every combination of the
values 0..15 is checked at the real width too (``small``): for rules built
from ``+ - * & | ^ ~`` and negation, whose low bits depend only on the low
bits of their inputs, that is an exhaustive proof at 4 bits.  Beyond that
a pass is strong evidence, not a proof, unless an optional decision
procedure (``prover``, such as the z3 back end in :mod:`il_rewrite.smt`)
proves the signature (``proved=True``).  Its counterexamples are confirmed
by evaluating both sides before a rule is rejected.

Stopping
--------
A check can take long (many signatures, many samples, ``where`` conditions
that are rarely met), so :func:`verify_rule` takes an optional stop signal
(``should_stop``) and an optional :class:`VerifyBudget` of check steps that
several checks may share.  Both are polled once per signature and every
:data:`_POLL_EVERY` iterations of each pass, including draws that did not
meet the constraints; when the signal fires or the budget runs out,
:class:`~.errors.VerificationStoppedError` is raised and there is no
verdict.  Neither changes a result that finishes.
"""

from __future__ import annotations

import dataclasses
import functools
import itertools
import random
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

from .canonical import is_consistent
from .errors import ConfigError, EvalError, ExprError, RuleError, VerificationStoppedError
from .evaluate import EvalEnv, Value, binary_value, compile_expr
from .expr import (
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
    iter_nodes,
    to_signed,
)
from .limits import MAX_SAMPLES, MAX_VERIFY_WORK, MAX_WIDTH
from .matcher import SELF, free_slots
from .pattern import COMPLEMENT_OF, EQ, MASK, WildConst, Wildcard, WildExpr, WildVar, value_width
from .printer import format_number, format_pattern
from .rewriter import RewriteRule, instantiate, parse_rule

__all__ = [
    "EquivalenceResult",
    "ProofProblem",
    "ProofVerdict",
    "Prover",
    "PROVED",
    "REFUTED",
    "UNKNOWN",
    "DEFAULT_WIDTHS",
    "STANDARD_WIDTHS",
    "MAX_SIGNATURES",
    "VerifyBudget",
    "check_equivalence",
    "verify_rule",
    "verify_rule_widths",
    "signatures",
    "checked_signatures",
    "forced_width",
]

#: Widths checked when a rule does not restrict its widths.
DEFAULT_WIDTHS = (8, 16, 32, 64)
#: Widths tried for free operands (extension operands, nested comparisons).
STANDARD_WIDTHS = (8, 16, 32, 64, 128)
#: Most operand-width signatures checked per rule and width up front.
MAX_SIGNATURES = 12
_SIGNATURE_DRAWS = 256
#: Largest input space that is always enumerated when every value has at most 8 bits.
EXHAUSTIVE_POINTS = 1 << 16
_EXHAUSTIVE_BUDGET = 6_000_000
_ATTEMPTS = 64
_SMALL_VALUES = 16
#: Distinct literal constants of a rule that seed the sampler.
_MAX_LITERALS = 12
#: Most assignments of the literal pass (see :func:`_check_literals`).
_LITERAL_POINTS = 2048
#: Most comparison operands solved for a symbol (see :class:`_Inverter`).
_MAX_SEEDERS = 16
#: Base assignments each comparison operand is solved from in the literal pass.
_SEED_BASES = 6
_SEED_DELTAS = (0, -1, 1)
#: Attempts of the randomised walk of :class:`_Inverter` per solved comparison before searching bit by bit.
_SOLVE_TRIES = 6
#: Evaluations one bit-by-bit search may use (see :meth:`_Inverter.lift`), and all searches of one check.
_LIFT_CALL_BUDGET = 4096
_LIFT_BUDGET = 32_768
#: Iterations of a check pass between two polls of the stop signal and charges of the work budget.
_POLL_EVERY = 64
#: Nodes of both sides that one check step stands for: evaluating a larger rule charges several steps.
_NODES_PER_STEP = 16
_UNDEFINED = object()
_SHIFTS = frozenset({Op.LSL, Op.LSR, Op.ASR})


@dataclass(frozen=True)
class EquivalenceResult:
    """Outcome of one equivalence check at one root width."""

    equivalent: bool
    width: int
    samples: int
    undefined: int = 0
    exhaustive: bool = False
    counterexample: Optional[Tuple[Tuple[str, int], ...]] = None
    lhs: Optional[Value] = None
    rhs: Optional[Value] = None
    reason: str = ""
    #: Operand-width signature of a failure (see the module docstring).
    operand_widths: Tuple[int, ...] = ()
    #: Width of each counterexample symbol that differs from ``width``.
    symbol_widths: Tuple[Tuple[str, int], ...] = ()
    #: Shift convention of a failure ("saturate" or "modulo"), when the rule shifts.
    shift_mode: str = ""
    #: Pattern spelling that failed, when it is not the rule's own pattern.
    spelling: str = ""
    #: Signatures that passed: ``(variant, operand widths)`` pairs.
    checked: Tuple[Tuple[int, Tuple[int, ...]], ...] = ()
    #: Assignments of small values (every combination of 0..15) checked on top of the random samples.
    small: int = 0
    #: Assignments built from the rule's literal constants and solved comparisons, checked on top of the samples.
    literal: int = 0
    #: Every signature was proved by the optional decision procedure (``prover`` of :func:`verify_rule`)
    #: or checked exhaustively, with at least one proof.
    proved: bool = False
    #: The counterexample came from the decision procedure (and was confirmed by evaluating both sides).
    solver_counterexample: bool = False

    @property
    def vacuous(self) -> bool:
        """Whether nothing was checked because the rule cannot apply (at this width or with these operand widths)."""
        return self.equivalent and self.samples == 0 and bool(self.reason)

    @property
    def counterexample_dict(self) -> Dict[str, int]:
        return dict(self.counterexample or ())

    def describe(self) -> str:
        """One-line human readable summary."""
        if self.exhaustive:
            how = "exhaustively"
        else:
            parts = [f"proved with an SMT solver, and checked on {self.samples} samples" if self.proved
                     else f"on {self.samples} samples"]
            if self.small:
                parts.append(f"{self.small} small-value combinations")
            if self.literal:
                parts.append(f"{self.literal} assignments built from the rule's constants")
            how = ", ".join(parts[:-1]) + " and " + parts[-1] if len(parts) > 1 else parts[0]
        if self.equivalent:
            if self.vacuous:
                return f"does not apply at {self.width} bits ({self.reason})"
            return f"equivalent at {self.width} bits ({how})"
        text = f"NOT equivalent at {self.width} bits"
        if self.reason:
            text += f": {self.reason}"
        if self.counterexample is not None:
            sizes = dict(self.symbol_widths)
            values = ", ".join(
                f"{name} = {format_number(value)}" + (f" ({sizes[name]}-bit)" if name in sizes else "")
                for name, value in self.counterexample
            )
            text += f"; counterexample {values or '(no inputs)'}"
            text += f" gives {_show(self.lhs)} vs {_show(self.rhs)}"
            if self.solver_counterexample:
                text += " (found by the SMT solver)"
        if self.shift_mode == "modulo":
            text += " (shift amounts taken modulo the width)"
        if self.spelling:
            text += f" [pattern spelling {self.spelling}]"
        return text


def _show(value: Optional[Value]) -> str:
    if value is None:
        return "undefined"
    if isinstance(value, tuple):
        return "store(" + ", ".join(format_number(item) if isinstance(item, int) else str(item) for item in value[1:]) + ")"
    return format_number(value)


#: Statuses of a :class:`ProofVerdict`.
PROVED = "proved"
REFUTED = "refuted"
UNKNOWN = "unknown"


@dataclass(frozen=True)
class ProofProblem:
    """One signature check, as handed to an optional decision procedure (see ``prover`` of :func:`verify_rule`).

    ``lhs`` and ``rhs`` are the pattern and replacement as the matcher sees
    them under one operand-width signature (every width explicit), evaluated
    at ``width`` bits with the semantics of :mod:`.evaluate`.  The question
    is whether, for every value of the ``symbols`` (``(key, width,
    constraints)``: ``"?name"`` for wildcards, the name for variables) that
    satisfies the constraints of constant wildcards and every guard (each
    defined and non-zero), and every interpretation of loads, calls, opaque
    nodes and the phi choice, both sides are undefined together or defined
    and equal, under each shift convention of ``modes``.
    """

    rule: str
    lhs: Expr
    rhs: Expr
    guards: Tuple[Expr, ...]
    width: int
    symbols: Tuple[Tuple[str, int, tuple], ...]
    modes: Tuple[str, ...]


@dataclass(frozen=True)
class ProofVerdict:
    """Answer of a decision procedure: :data:`PROVED`, :data:`REFUTED` (with a counterexample) or :data:`UNKNOWN`."""

    status: str
    counterexample: Tuple[Tuple[str, int], ...] = ()
    phi_choice: int = 0
    detail: str = ""


#: A decision procedure for :class:`ProofProblem` (for example :func:`il_rewrite.smt.prove`).
Prover = Callable[[ProofProblem], ProofVerdict]


def _as_rule(rule: Union[RewriteRule, str]) -> RewriteRule:
    if isinstance(rule, RewriteRule):
        return rule
    if isinstance(rule, str):
        return parse_rule(rule)
    raise ConfigError(f"expected a RewriteRule or rule text, got {type(rule).__name__}")


def _check_int(value: Any, what: str, low: int, high: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
        raise ConfigError(f"{what} must be an integer between {low} and {high}")
    return int(value)


class VerifyBudget:
    """Check steps that several verifications may spend together (see "Stopping" in the module docstring).

    A step is one evaluation of both sides of the rule, or one draw of an
    assignment (including draws that did not meet the constraints).  A
    larger rule is charged several steps for each: one per
    :data:`_NODES_PER_STEP` nodes of both sides (in every shift convention)
    for an evaluation, and one per :data:`_NODES_PER_STEP` nodes of its
    ``where`` conditions for a draw, which evaluates them.  So steps cost
    roughly comparable time, but the count is deterministic and is not a
    measure of time: the searches a draw makes to solve comparisons have
    their own bounds (:data:`_LIFT_BUDGET`), and the time of an optional
    prover is not counted (it has its own time limits).  :func:`verify_rule`
    charges the budget as it goes and raises
    :class:`~.errors.VerificationStoppedError` (``cancelled=False``) once
    more than ``limit`` steps were spent (at most one poll interval late),
    so the steps of a batch of checks are bounded whatever the rules,
    widths and sample counts.  Not thread-safe: use one budget per thread.
    """

    __slots__ = ("limit", "spent")

    def __init__(self, limit: int = MAX_VERIFY_WORK) -> None:
        self.limit = _check_int(limit, "work limit", 1, 1 << 62)
        self.spent = 0

    @property
    def exhausted(self) -> bool:
        return self.spent > self.limit

    def charge(self, steps: int) -> None:
        """Count ``steps``; raise once more than ``limit`` were spent."""
        self.spent += steps
        if self.spent > self.limit:
            raise VerificationStoppedError(f"verification exceeded its work budget of {self.limit} steps",
                                           cancelled=False)


class _Work:
    """What one :func:`verify_rule` call polls: a shared :class:`VerifyBudget` and the caller's stop signal."""

    __slots__ = ("budget", "should_stop")

    def __init__(self, budget: Optional[VerifyBudget], should_stop: Optional[Callable[[], bool]]) -> None:
        self.budget = budget
        self.should_stop = should_stop

    def charge(self, steps: int) -> None:
        if self.budget is not None:
            self.budget.charge(steps)
        if self.should_stop is not None and self.should_stop():
            raise VerificationStoppedError("verification was stopped before it finished")


def _work(should_stop: Any, budget: Any) -> Optional[_Work]:
    if should_stop is not None and not callable(should_stop):
        raise ConfigError("should_stop must be callable")
    if budget is not None and not isinstance(budget, VerifyBudget):
        raise ConfigError("budget must be a VerifyBudget")
    if should_stop is None and budget is None:
        return None
    return _Work(budget, should_stop)


# ---------------------------------------------------------------------------
# signatures and concrete widths
# ---------------------------------------------------------------------------


def _candidates(kind: str, width: int) -> Tuple[int, ...]:
    if kind in ("sx", "zx", "low", "bool", "compare"):
        preferred = (width,) + STANDARD_WIDTHS
    elif kind == "shift":
        preferred = (width, 8)
    elif kind == "address":
        preferred = (64,)
    else:  # call
        preferred = (width, 64)
    return tuple(dict.fromkeys(w for w in preferred if 1 <= w <= MAX_WIDTH))


def signatures(pattern: Expr, width: int) -> List[Tuple[int, ...]]:
    """Operand-width signatures of ``pattern`` considered at root ``width`` (identity first)."""
    slots = free_slots(pattern)
    if not slots:
        return [()]
    options = [_candidates(slot.kind, width) for slot in slots]
    total = 1
    for option in options:
        total *= len(option)
    if total <= _SIGNATURE_DRAWS:
        return list(itertools.product(*options))
    rng = random.Random(f"il-rewrite-signatures:{width}:{format_pattern(pattern)}")
    found: Dict[Tuple[int, ...], None] = {tuple(option[0] for option in options): None}
    for _ in range(_SIGNATURE_DRAWS):
        found.setdefault(tuple(rng.choice(option) for option in options), None)
    return list(found)


class _Vacuous(Exception):
    """The rule cannot match (or cannot be applied) with this signature."""


def _with_width(node: Wildcard, width: int) -> Wildcard:
    if isinstance(node, WildConst):
        return WildConst(node.name, node.constraints, width)
    if isinstance(node, WildVar):
        return WildVar(node.name, width)
    return WildExpr(node.name, width)


class _Concretizer:
    """The pattern as the matcher would see it under one signature (every width explicit)."""

    def __init__(self, pattern: Expr, width: int, signature: Sequence[int]) -> None:
        self.width = width
        self.signature = tuple(signature)
        self.slots = {(id(slot.parent), slot.index): number for number, slot in enumerate(free_slots(pattern))}
        if len(self.slots) > len(self.signature):
            raise _Vacuous()
        self.wildcards: Dict[str, int] = {}
        self.nodes: Dict[str, Wildcard] = {}

    def slot(self, node: Expr, index: int) -> int:
        return self.signature[self.slots[(id(node), index)]]

    @staticmethod
    def _width(node: Expr, context: int) -> int:
        own = node.width
        if own and context and own != context:
            raise _Vacuous()
        return own or context

    def run(self, node: Expr, context: int, root: bool = False) -> Expr:
        if isinstance(node, Wildcard):
            width = self._width(node, context)
            known = self.wildcards.get(node.name)
            if known is not None and known != width:
                raise _Vacuous()
            self.wildcards[node.name] = width
            self.nodes[node.name] = node
            return _with_width(node, width)
        if isinstance(node, Var):
            return Var(node.name, self._width(node, context))
        if isinstance(node, Const):
            return Const(node.value, self._width(node, context))
        if isinstance(node, Opaque):
            return Opaque(node.text, self._width(node, context), node.tag)
        if isinstance(node, BinOp):
            return self.binop(node, context, root)
        if isinstance(node, UnaryOp):
            return self.unary(node, context)
        if isinstance(node, Load):
            if node.size and context and node.size * 8 != context:
                raise _Vacuous()
            size = node.size or (context // 8 if context % 8 == 0 else 0)
            address = node.addr.width or self.slot(node, 0)
            return Load(self.run(node.addr, address), size)
        if isinstance(node, Store):
            address = node.addr.width or self.slot(node, 0)
            return Store(self.run(node.addr, address), self.run(node.value, node.size * 8 or self.width), node.size)
        if isinstance(node, Call):
            items = [self.run(child, child.width or self.slot(node, index)) for index, child in enumerate(node.children())]
            return Call(items[0], items[1:])
        if isinstance(node, Phi):
            return Phi([self.run(item, context) for item in node.vars])
        raise _Vacuous()  # pragma: no cover - every pattern node type is handled above

    def binop(self, node: BinOp, context: int, root: bool) -> Expr:
        if node.op in COMPARISON_OPS:
            if root and node.width and node.width != self.width:
                raise _Vacuous()
            operands = node.width or (self.width if root else self.slot(node, SELF))
            return BinOp(node.op, self.run(node.left, operands), self.run(node.right, operands), operands)
        width = self._width(node, context)
        left = self.run(node.left, width)
        if node.op in SHIFT_OPS:
            right = self.run(node.right, node.right.width or self.slot(node, 1))
        else:
            right = self.run(node.right, width)
        return BinOp(node.op, left, right, width)

    def unary(self, node: UnaryOp, context: int) -> Expr:
        width = self._width(node, context)
        if node.op not in FREE_OPERAND_OPS:
            return UnaryOp(node.op, self.run(node.expr, width), width)
        operand = node.expr.width or self.slot(node, 0)
        if node.op in (Op.SX, Op.ZX) and operand > width:
            raise _Vacuous()
        if node.op is Op.LOW_PART and operand < width:
            raise _Vacuous()
        return UnaryOp(node.op, self.run(node.expr, operand), width)


class _Plan:
    __slots__ = ("lhs", "rhs", "signature", "variant")

    def __init__(self, lhs: Expr, rhs: Expr, signature: Tuple[int, ...], variant: int) -> None:
        self.lhs = lhs
        self.rhs = rhs
        self.signature = signature
        self.variant = variant


def _plan(rule: RewriteRule, variant: int, width: int, signature: Sequence[int]) -> Optional[_Plan]:
    pattern = rule.variants[variant]
    try:
        concretizer = _Concretizer(pattern, width, signature)
        lhs = concretizer.run(pattern, width, root=True)
        bindings = {name: _with_width(node, concretizer.wildcards[name]) for name, node in concretizer.nodes.items()}
        rhs = instantiate(rule.replacement, bindings, width, matched=lhs)
    except (_Vacuous, ExprError, RuleError, KeyError, IndexError):
        return None
    if not isinstance(lhs, Store):
        expected, produced = value_width(lhs), value_width(rhs)
        if expected and produced and expected != produced:
            return None
    if not is_consistent(rhs):
        return None
    return _Plan(lhs, rhs, tuple(signature), variant)


def checked_signatures(rule: RewriteRule, width: int, variant: int = 0) -> List[Tuple[int, ...]]:
    """The signatures :func:`verify_rule` checks for one spelling at ``width`` (at most :data:`MAX_SIGNATURES`)."""
    found: List[Tuple[int, ...]] = []
    for signature in signatures(rule.variants[variant], width):
        if _plan(rule, variant, width, signature) is not None:
            found.append(signature)
            if len(found) >= MAX_SIGNATURES:
                break
    return found


# ---------------------------------------------------------------------------
# sampling
# ---------------------------------------------------------------------------


class _Symbol:
    __slots__ = ("key", "width", "constraints", "shift", "const")

    def __init__(self, key: str, width: int, constraints: tuple, shift: bool, const: bool) -> None:
        self.key = key
        self.width = width
        self.constraints = constraints
        self.shift = shift
        self.const = const


def _symbols(lhs: Expr, rhs: Expr, width: int) -> List[_Symbol]:
    shift_keys = set()
    order: Dict[str, List[Any]] = {}
    for side in (lhs, rhs):
        for node in iter_nodes(side):
            if isinstance(node, BinOp) and node.op in SHIFT_OPS:
                amount = node.right
                if isinstance(amount, Wildcard):
                    shift_keys.add("?" + amount.name)
                elif isinstance(amount, Var):
                    shift_keys.add(amount.name)
            if isinstance(node, Wildcard):
                key = "?" + node.name
                constraints = node.constraints if isinstance(node, WildConst) else ()
                entry = order.setdefault(key, [node.width or width, constraints, isinstance(node, WildConst)])
                entry[0] = max(entry[0], node.width or width)
            elif isinstance(node, Var):
                entry = order.setdefault(node.name, [node.width or width, (), False])
                entry[0] = max(entry[0], node.width or width)
    return [_Symbol(key, w, constraints, key in shift_keys, const) for key, (w, constraints, const) in order.items()]


def _uninterpreted(*sides: Expr) -> bool:
    for side in sides:
        for node in iter_nodes(side):
            if isinstance(node, (Load, Call, Opaque, Phi)):
                return True
    return False


def _shifts(*sides: Expr) -> bool:
    for side in sides:
        for node in iter_nodes(side):
            if isinstance(node, BinOp) and node.op in _SHIFTS:
                return True
    return False


@functools.lru_cache(maxsize=256)
def _corners(width: int) -> Tuple[int, ...]:
    m = (1 << width) - 1
    raw = (0, 1, 2, 3, m, m - 1, m >> 1, (m >> 1) + 1, int("55" * (width // 8 + 1), 16) & m,
           int("aa" * (width // 8 + 1), 16) & m, 1 << (width // 2), (1 << (width // 2)) - 1)
    unique: Dict[int, None] = {}
    for value in raw:
        unique[value & m] = None
    return tuple(unique)


def _dependency_order(symbols: Sequence[_Symbol]) -> List[_Symbol]:
    """Symbols ordered so that complement partners are drawn before their dependants."""
    remaining = list(symbols)
    placed: List[_Symbol] = []
    keys = {symbol.key for symbol in symbols}
    while remaining:
        done = {symbol.key for symbol in placed}
        for index, symbol in enumerate(remaining):
            needs = {"?" + c.other for c in symbol.constraints if isinstance(c, COMPLEMENT_OF)}
            if all(key in done or key not in keys for key in needs):
                placed.append(remaining.pop(index))
                break
        else:
            placed.append(remaining.pop(0))  # a cycle: draw one freely, the others follow
    return placed


def _isolate(side: Expr, other: Expr) -> Optional[Tuple[str, Expr]]:
    """``?v`` and an expression for it, when ``side == other`` can be solved for one constant wildcard."""
    if isinstance(side, WildConst):
        return "?" + side.name, other
    if not isinstance(side, BinOp):
        return None
    left, right = side.left, side.right
    if side.op is Op.ADD:
        if isinstance(right, WildConst):
            return "?" + right.name, BinOp(Op.SUB, other, left)
        if isinstance(left, WildConst):
            return "?" + left.name, BinOp(Op.SUB, other, right)
    elif side.op is Op.SUB:
        if isinstance(left, WildConst):
            return "?" + left.name, BinOp(Op.ADD, other, right)
        if isinstance(right, WildConst):
            return "?" + right.name, BinOp(Op.SUB, left, other)
    elif side.op is Op.XOR:
        if isinstance(right, WildConst):
            return "?" + right.name, BinOp(Op.XOR, other, left)
        if isinstance(left, WildConst):
            return "?" + left.name, BinOp(Op.XOR, other, right)
    return None


def _symbol_keys(expr: Expr) -> List[str]:
    """Keys of the wildcards (``?name``) and variables of ``expr``, in order of appearance."""
    keys: Dict[str, None] = {}
    for node in iter_nodes(expr):
        if isinstance(node, Wildcard):
            keys.setdefault("?" + node.name, None)
        elif isinstance(node, Var):
            keys.setdefault(node.name, None)
    return list(keys)


def _references(expr: Expr) -> set:
    return {"?" + node.name for node in iter_nodes(expr) if isinstance(node, Wildcard)}


def _literal_bases(sides: Iterable[Expr], width: int) -> Tuple[Tuple[int, int], ...]:
    """Distinct literal constants of ``sides`` as ``(value, width)`` pairs (at most :data:`_MAX_LITERALS`)."""
    found: Dict[Tuple[int, int], None] = {}
    for side in sides:
        for node in iter_nodes(side):
            if isinstance(node, Const):
                own = node.width or width
                found.setdefault((node.value & ((1 << own) - 1), own), None)
                if len(found) >= _MAX_LITERALS:
                    return tuple(found)
    return tuple(found)


@functools.lru_cache(maxsize=512)
def _derived(bases: Tuple[Tuple[int, int], ...], width: int) -> Tuple[int, ...]:
    """Values worth trying for a ``width``-bit input of a rule with these literals.

    Each literal ``c`` (zero- and sign-extended to ``width``), ``c + 1``,
    ``c - 1``, ``~c`` and ``-c``, and for two literals ``c`` and ``k``:
    ``c ^ k``, ``c + k`` and ``c - k`` -- the inputs at which ``x == c``,
    ``(x ^ k) == c``, ``x + k u< c`` and the like change value.
    """
    m = (1 << width) - 1
    values: Dict[int, None] = {}
    singles: Dict[int, None] = {}
    for value, own in bases:
        extended = value - (1 << own) if own < width and value >> (own - 1) & 1 else value
        for item in (value, extended):
            singles.setdefault(item, None)
            for derived in (item, item + 1, item - 1, ~item, -item):
                values.setdefault(derived & m, None)
    for c, k in itertools.permutations(singles, 2):
        for derived in (c ^ k, c + k, c - k):
            values.setdefault(derived & m, None)
    return tuple(values)


class _Inverter:
    """Solves ``node == target`` for one symbol of a concretized pattern (every width explicit).

    The walk goes down from ``node`` towards a wildcard or variable: the
    sibling of each step is evaluated under the current assignment and the
    operation is undone (``x + k``, ``x - k``, ``x ^ k``, ``~x``, ``-x``,
    ``x * k`` through the modular inverse of the odd part of ``k``, ``x * x``
    through a square root modulo ``2**w``, masks ``x & k`` / ``x | k``,
    shifts and rotations by a known amount, signed and unsigned division and
    remainder with ``x`` on either side, and the extensions).  Free bits are
    drawn at random.  The result is only a candidate: the caller evaluates
    both sides as usual, and falls back to :meth:`lift` when the walk cannot
    hit the target (a symbol that occurs on both sides of an operation).
    """

    def __init__(self, width: int, rng: random.Random) -> None:
        self.width = width
        self.rng = rng
        self._compiled: Dict[int, Tuple[Expr, Callable[[EvalEnv], Value]]] = {}
        self._symbolic: Dict[int, Tuple[Expr, bool]] = {}

    def symbolic(self, node: Expr) -> bool:
        """Whether ``node`` contains a wildcard or a variable."""
        cached = self._symbolic.get(id(node))
        if cached is None or cached[0] is not node:
            cached = (node, any(isinstance(item, (Wildcard, Var)) for item in iter_nodes(node)))
            self._symbolic[id(node)] = cached
        return cached[1]

    def value(self, node: Expr, env: EvalEnv) -> int:
        cached = self._compiled.get(id(node))
        if cached is None or cached[0] is not node:
            cached = (node, compile_expr(node, self.width))
            self._compiled[id(node)] = cached
        return int(cached[1](env))  # type: ignore[arg-type]

    def solve(self, node: Expr, target: int, env: EvalEnv) -> Optional[Tuple[str, int]]:
        """``(symbol key, value)`` that should make ``node`` evaluate to ``target``, or ``None``."""
        while True:
            width = node.width or self.width
            target &= (1 << width) - 1
            if isinstance(node, Wildcard):
                return "?" + node.name, target
            if isinstance(node, Var):
                return node.name, target
            found: Optional[int]
            if isinstance(node, UnaryOp):
                found = self._unary(node, target, width)
                child = node.expr
            elif isinstance(node, BinOp) and node.op is Op.MUL and node.left == node.right and self.symbolic(node.left):
                found = self._square_root(target, width)
                child = node.left
            elif isinstance(node, BinOp) and node.op not in COMPARISON_OPS:
                left, right = self.symbolic(node.left), self.symbolic(node.right)
                if node.op in SHIFT_OPS or not right:
                    solve_left = True
                elif not left:
                    solve_left = False
                else:
                    solve_left = self.rng.random() < 0.5
                child, other = (node.left, node.right) if solve_left else (node.right, node.left)
                found = self._binary(node.op, target, self.value(other, env), width, solve_left)
            else:
                return None
            if found is None:
                return None
            node, target = child, found

    def _unary(self, node: UnaryOp, target: int, width: int) -> Optional[int]:
        op = node.op
        if op is Op.NOT:
            return ~target
        if op is Op.NEG:
            return -target
        operand = node.expr.width or self.width
        if op is Op.ZX:
            return None if target >> operand else target
        if op is Op.SX:
            return target & ((1 << operand) - 1)
        if op is Op.LOW_PART:
            return target | (self.rng.getrandbits(operand - width) << width) if operand > width else target
        if op is Op.BOOL_TO_INT:
            if target > 1:
                return None
            return (self.rng.getrandbits(operand) or 1) if target else 0
        return None  # popcount, log2, pow2: not inverted

    def _binary(self, op: Op, t: int, k: int, width: int, left: bool) -> Optional[int]:
        m = (1 << width) - 1
        rng = self.rng
        k &= m
        if op is Op.ADD:
            return t - k
        if op is Op.SUB:
            return t + k if left else k - t
        if op is Op.XOR:
            return t ^ k
        if op is Op.AND:
            return None if t & ~k else t | (rng.getrandbits(width) & ~k)
        if op is Op.OR:
            return None if t & k != k else (t & ~k) | (rng.getrandbits(width) & k)
        if op is Op.MUL:
            if k == 0:
                return None
            zeros = (k & -k).bit_length() - 1
            if t & ((1 << zeros) - 1):
                return None
            modulus = 1 << (width - zeros)
            low = (t >> zeros) * pow(k >> zeros, -1, modulus) % modulus
            return low | (rng.getrandbits(zeros) << (width - zeros)) if zeros else low
        if op is Op.DIVU and left:
            if k == 0 or t * k > m:
                return None
            return t * k + rng.randrange(min(k, m - t * k + 1))
        if op in (Op.DIVU, Op.DIVS, Op.MODU, Op.MODS):
            return self._division(op, t & m, k, width, left)
        if op in (Op.LSL, Op.LSR, Op.ASR):
            if k >= width:
                return None
            if op is Op.LSL:
                if t & ((1 << k) - 1):
                    return None
                return (t >> k) | (rng.getrandbits(k) << (width - k)) if k else t
            return ((t << k) | rng.getrandbits(k)) & m if k else t
        if op is Op.ROL or op is Op.ROR:
            amount = k % width
            if op is Op.ROR:
                amount = (width - amount) % width
            return ((t >> amount) | (t << (width - amount))) & m if amount else t
        return None  # pragma: no cover - every binary operation that reaches here is handled above

    def _square_root(self, t: int, width: int) -> Optional[int]:
        """A square root of ``t`` modulo ``2**width`` (``x * x == t``), or ``None`` when there is none.

        ``t = 2**e * s`` with ``s`` odd has a root only for even ``e`` and
        ``s`` a square modulo ``2**(width - e)`` (``s % 8 == 1`` from three
        bits on); the odd root is lifted one bit at a time (if ``y * y``
        and ``s`` differ in bit ``i``, ``y + 2**(i-1)`` fixes it).
        """
        m = (1 << width) - 1
        t &= m
        if t == 0:
            half = (width + 1) // 2
            return self.rng.getrandbits(width - half) << half if width > half else 0
        e = (t & -t).bit_length() - 1
        if e % 2:
            return None
        s, n = t >> e, width - e
        if (n == 2 and s & 3 != 1) or (n >= 3 and s & 7 != 1):
            return None
        y = 1
        for i in range(3, n):
            if (y * y - s) >> i & 1:
                y += 1 << (i - 1)
        root_mask = (1 << n) - 1
        roots = [y, -y, y + (1 << max(n - 1, 0)), -y + (1 << max(n - 1, 0))]
        self.rng.shuffle(roots)
        for root in roots:
            x = (((root & root_mask) << (e // 2)) | (self.rng.getrandbits(e // 2) << (width - e // 2) if e else 0)) & m
            if x * x & m == t:
                return x
        return None  # pragma: no cover - y itself is always a root

    def _division(self, op: Op, t: int, k: int, width: int, left: bool) -> Optional[int]:
        """Solve ``x op k == t`` (``left``) or ``k op x == t`` for a division or remainder.

        Candidates are built from the quotient/remainder identities (signed
        operations truncate toward zero, the remainder takes the sign of the
        dividend) and the first one that really gives ``t`` is returned.
        """
        m = (1 << width) - 1
        rng = self.rng
        half = 1 << (width - 1)
        st, sk = to_signed(t, width), to_signed(k, width)
        candidates: List[int] = []
        if op is Op.DIVU:  # k u/ x == t (the dividend case is solved in _binary)
            if t == 0:
                if k < m:
                    candidates.append(rng.randint(k + 1, m))
            else:
                low, high = k // (t + 1) + 1, k // t
                if low <= high:
                    candidates += [rng.randint(low, high), high]
        elif op is Op.MODU:
            if left:  # x u% k == t
                if k and t < k:
                    candidates.append(t + k * rng.randrange((m - t) // k + 1))
            elif k == t:  # k u% x == k for every x > k
                if k < m:
                    candidates.append(rng.randint(k + 1, m))
            elif k > t:  # x divides k - t and exceeds t
                candidates += self._divisors(k - t, t)
        elif op is Op.DIVS:
            if left:  # x s/ k == t: x = t * k + r, |r| < |k|, r of the sign of x
                product = st * sk
                if sk and -half <= product < half:
                    spread = abs(sk) - 1
                    if product > 0 or (product == 0 and rng.random() < 0.5):
                        r = rng.randint(0, min(spread, half - 1 - product))
                    else:
                        r = -rng.randint(0, min(spread, product + half))
                    candidates += [product + r, product]
            elif st:  # k s/ x == t: |k| // |x| == |t|, and x takes the sign that gives t its sign
                low, high = abs(sk) // (abs(st) + 1) + 1, abs(sk) // abs(st)
                if low <= high:
                    sign = -1 if (sk < 0) != (st < 0) else 1
                    candidates += [sign * rng.randint(low, high), sign * high, sign * low]
            else:  # k s/ x == 0 for |x| > |k|
                candidates += self._beyond(sk, half)
        else:  # MODS
            if left:  # x s% k == t: x = t + q * |k|, keeping the sign of t
                if sk and abs(st) < abs(sk):
                    step = abs(sk)
                    if st > 0:
                        count = (half - 1 - st) // step
                    elif st < 0:
                        count = (st + half) // step
                    else:
                        count = (half - 1) // step
                    sign = -1 if st < 0 or (st == 0 and rng.random() < 0.5) else 1
                    candidates += [st + sign * step * rng.randint(0, count), st]
            else:  # k s% x == t: x divides k - t
                difference = sk - st
                if difference:
                    candidates += [sign * item for item in self._divisors(abs(difference), abs(st)) for sign in (1, -1)]
                else:  # k s% x == k for |x| > |k|
                    candidates += self._beyond(sk, half)
        valid: Dict[int, None] = {}
        for candidate in candidates:
            candidate &= m
            a, b = (candidate, k) if left else (k, candidate)
            try:
                if binary_value(op, a, b, width) == t:
                    valid.setdefault(candidate, None)
            except EvalError:
                continue
        # Any of them: the operand may have to satisfy more further down (``x | 1`` must be odd).
        return rng.choice(list(valid)) if valid else None

    def _divisors(self, value: int, floor: int) -> List[int]:
        """Some divisors of ``value`` that exceed ``floor`` (``value`` itself, when it does, and smaller ones).

        The others (``value`` with factors of 2, 3, 5 and 7 divided out) give
        the walk a choice when the divisor itself must satisfy more (``x | 1``).
        """
        found: Dict[int, None] = {}
        for prime in (2, 3, 5, 7):
            item = value
            while item % prime == 0 and item // prime > floor:
                item //= prime
                found.setdefault(item, None)
        return [value] + list(found) if value > floor else []

    def _beyond(self, sk: int, half: int) -> List[int]:
        """Signed values whose magnitude exceeds ``|sk|`` (``-half`` always does unless ``sk == -half``)."""
        if abs(sk) >= half:
            return []
        found = [-half]
        if abs(sk) + 1 < half:
            found.insert(0, (abs(sk) + 1 + self.rng.randrange(half - abs(sk) - 1)) * self.rng.choice((1, -1)))
        return found

    def lift(self, solved: Expr, other: Expr, delta: int, env: EvalEnv, key: str, bits: int,
             budget: int) -> Tuple[Optional[int], int]:
        """Solve ``solved == other + delta`` for symbol ``key`` bit by bit, from the least significant bit.

        For operations whose low result bits depend only on the low bits of
        their operands (``+ - * & | ^ ~``, negation, left shifts by a known
        amount), a solution modulo ``2**(i+1)`` extends a solution modulo
        ``2**i``, so a depth-first search that prunes on the low bits finds
        a solution whenever one exists, even when ``key`` occurs several
        times (``x * x``, ``x * (x + 1)``).  Other operations make it a
        heuristic.  Returns the value (or ``None``) and the evaluations
        left of ``budget``.
        """
        width = solved.width or self.width
        m = (1 << width) - 1

        def residue(value: int) -> Optional[int]:
            env.values[key] = value
            try:
                return (self.value(solved, env) - self.value(other, env) - delta) & m
            except EvalError:
                return None

        stack: List[Tuple[int, int]] = [(0, 0)]
        while stack and budget > 0:
            prefix, bit = stack.pop()
            if bit >= bits or bit >= width:
                candidate = prefix | (self.rng.getrandbits(bits - bit) << bit) if bit < bits else prefix
                budget -= 1
                if residue(candidate) == 0:
                    return candidate, budget
                continue
            low = (1 << (bit + 1)) - 1
            order = (0, 1) if self.rng.random() < 0.5 else (1, 0)
            for choice in reversed(order):  # the first choice is explored first
                if budget <= 0:
                    break
                value = prefix | (choice << bit)
                budget -= 1
                found = residue(value)
                if found is not None and found & low == 0:
                    stack.append((value, bit + 1))
        return None, budget


def _seeders(sides: Iterable[Expr], inverter: _Inverter) -> Tuple[Tuple[Expr, Expr], ...]:
    """``(operand to solve, operand it must meet)`` for each side of each comparison in ``sides``."""
    found: List[Tuple[Expr, Expr]] = []
    for side in sides:
        for node in iter_nodes(side):
            if isinstance(node, BinOp) and node.op in COMPARISON_OPS:
                for solved, other in ((node.left, node.right), (node.right, node.left)):
                    if inverter.symbolic(solved):
                        found.append((solved, other))
                        if len(found) >= _MAX_SEEDERS:
                            return tuple(found)
    return tuple(found)


class _Sampler:
    def __init__(self, rng: random.Random, width: int, symbols: Sequence[_Symbol], guards: Sequence[Expr],
                 sides: Sequence[Expr] = ()) -> None:
        self.rng = rng
        self.width = width
        #: Literal constants of the rule (``(value, width)``) and comparison operands to solve for a symbol.
        self.literals = _literal_bases(tuple(sides) + tuple(guards), width)
        self.inverter = _Inverter(width, rng)
        self.seeders = _seeders(sides, self.inverter)
        #: Evaluations left for bit-by-bit searches (:meth:`_lift`), so that they stay cheap.
        self.lift_budget = _LIFT_BUDGET
        #: Loads, calls and opaque nodes get their values from a per-assignment salt, so that a comparison
        #: with one of them can be solved before the sample is evaluated (``salt`` is that of the last one).
        self.uninterpreted = _uninterpreted(*sides)
        self.salt: Optional[int] = None
        self.symbols = _dependency_order(symbols)
        self.by_key = {symbol.key: symbol for symbol in symbols}
        self.constrained = [symbol for symbol in symbols if symbol.constraints]
        self.guards = tuple(compile_expr(guard, width) for guard in guards)
        self.solvers: List[Tuple[str, Callable[[EvalEnv], Value]]] = []
        solved = set()
        for guard in guards:
            if not (isinstance(guard, BinOp) and guard.op is Op.CMPE):
                continue
            for side, other in ((guard.left, guard.right), (guard.right, guard.left)):
                found = _isolate(side, other)
                if found is None:
                    continue
                key, formula = found
                needs = _references(formula)
                if key in solved or key not in self.by_key or key in needs or needs & solved:
                    continue
                solved.add(key)
                self.solvers.append((key, compile_expr(formula, width)))
                break
        self.drawn = [symbol for symbol in self.symbols if symbol.key not in solved]
        #: Assignments drawn so far by :meth:`assignment`, including those that did not meet the constraints.
        self.attempts = 0

    def draw(self, symbol: _Symbol, previous: List[int]) -> int:
        rng = self.rng
        width = symbol.width
        roll = rng.random()
        if symbol.shift and roll < 0.6:
            return rng.randrange(width + 2) & ((1 << width) - 1)
        if symbol.const and roll < 0.2:
            return (1 << rng.randrange(width)) if rng.random() < 0.5 else rng.randrange(min(width, self.width) + 2)
        if roll < 0.25:
            return rng.choice(_corners(width))
        mask = (1 << width) - 1
        if roll < 0.40 and previous:
            base = rng.choice(previous) & mask
            variant = rng.randrange(4)
            if variant == 0:
                return base
            if variant == 1:
                return ~base & mask
            if variant == 2:
                return -base & mask
            return (base + 1) & mask
        if roll < 0.55 and self.literals:
            return rng.choice(_derived(self.literals, width))
        return rng.getrandbits(width)

    def assignment(self) -> Optional[Dict[str, int]]:
        for _ in range(_ATTEMPTS):
            self.attempts += 1
            values: Dict[str, int] = {}
            previous: List[int] = []
            self.new_salt()
            for symbol in self.drawn:
                value = self._candidate(symbol, values, previous)
                values[symbol.key] = value
                previous.append(value)
            if self.seeders and self.rng.random() < 0.35:
                solved, other = self.rng.choice(self.seeders)
                self.seed(values, solved, other, self.rng.choice(_SEED_DELTAS))
            if not self._solve(values):
                continue
            if self.satisfied(values):
                return values
        return None

    def new_salt(self) -> Optional[int]:
        """Pick the salt of the uninterpreted values of the next assignment (``None`` when there are none)."""
        self.salt = self.rng.getrandbits(64) if self.uninterpreted else None
        return self.salt

    def seed(self, values: Dict[str, int], solved: Expr, other: Expr, delta: int) -> bool:
        """Set one symbol so that ``solved`` evaluates to ``other + delta`` (where a comparison changes value).

        The constraints of constant wildcards are applied again afterwards
        (a complement partner follows its new value).  Returns whether a
        symbol was changed.
        """
        env = EvalEnv(values, self.width, salt=self.salt)
        found: Optional[Tuple[str, int]] = None
        exact = False
        for _ in range(_SOLVE_TRIES):  # the walk makes random choices (which operand, which divisor...)
            try:
                target = self.inverter.value(other, env) + delta
                attempt = self.inverter.solve(solved, target, env)
            except EvalError:
                return False
            if attempt is None or attempt[0] not in self.by_key:
                continue
            found = found or attempt
            if self._hits(values, attempt, solved, other, delta):
                found, exact = attempt, True
                break
        if not exact:
            # The walk could not undo the operation exactly (the symbol occurs on both sides of a product,
            # say): search for a value bit by bit instead, keeping the walk's candidate if that fails too.
            found = self._lift(values, solved, other, delta) or found
        if found is None:
            return False
        key, value = found
        values[key] = value & ((1 << self.by_key[key].width) - 1)
        self.conform(values)
        return True

    def _hits(self, values: Mapping[str, int], found: Tuple[str, int], solved: Expr, other: Expr, delta: int) -> bool:
        """Whether setting ``found`` really makes ``solved`` evaluate to ``other + delta``."""
        key, value = found
        trial = dict(values)
        trial[key] = value & ((1 << self.by_key[key].width) - 1)
        env = EvalEnv(trial, self.width, salt=self.salt)
        width = solved.width or self.width
        try:
            difference = self.inverter.value(solved, env) - self.inverter.value(other, env) - delta
        except EvalError:
            return False
        return difference & ((1 << width) - 1) == 0

    def _lift(self, values: Mapping[str, int], solved: Expr, other: Expr, delta: int) -> Optional[Tuple[str, int]]:
        """Bit-by-bit search (:meth:`_Inverter.lift`) over each symbol of the comparison, within the budget."""
        keys = [key for key in dict.fromkeys(_symbol_keys(solved) + _symbol_keys(other)) if key in self.by_key]
        self.rng.shuffle(keys)
        for key in keys:
            if self.lift_budget <= 0:
                break
            env = EvalEnv(values, self.width, salt=self.salt)
            value, left = self.inverter.lift(solved, other, delta, env, key, self.by_key[key].width,
                                             min(self.lift_budget, _LIFT_CALL_BUDGET))
            self.lift_budget -= min(self.lift_budget, _LIFT_CALL_BUDGET) - left
            if value is not None:
                return key, value
        return None

    def conform(self, values: Dict[str, int]) -> None:
        """Apply the ``eq``, ``complement`` and ``mask`` constraints of constant wildcards to ``values``."""
        for symbol in self.drawn:
            mask = (1 << symbol.width) - 1
            for constraint in symbol.constraints:
                if isinstance(constraint, EQ):
                    values[symbol.key] = constraint.value & mask
                elif isinstance(constraint, COMPLEMENT_OF):
                    partner = values.get("?" + constraint.other)
                    if partner is not None:
                        values[symbol.key] = ~partner & mask
                elif isinstance(constraint, MASK) and symbol.key in values:
                    values[symbol.key] &= (1 << min(constraint.bits, symbol.width)) - 1

    def complete(self, values: Dict[str, int]) -> bool:
        """Constraints, then the symbols solved from ``where`` equations; whether ``values`` is a valid input."""
        self.conform(values)
        return self._solve(values) and self.satisfied(values)

    def _solve(self, values: Dict[str, int]) -> bool:
        if not self.solvers:
            return True
        env = EvalEnv(width=self.width)
        for key, formula in self.solvers:
            env.values.clear()
            env.values.update(values)
            try:
                result = formula(env)
            except EvalError:
                return False
            values[key] = int(result) & ((1 << self.by_key[key].width) - 1)  # type: ignore[arg-type]
        return True

    def _candidate(self, symbol: _Symbol, values: Mapping[str, int], previous: List[int]) -> int:
        mask = (1 << symbol.width) - 1
        for constraint in symbol.constraints:
            if isinstance(constraint, EQ):
                return constraint.value & mask
            if isinstance(constraint, COMPLEMENT_OF):
                partner = values.get("?" + constraint.other)
                if partner is not None:
                    return ~partner & mask
        value = self.draw(symbol, previous)
        for constraint in symbol.constraints:
            if isinstance(constraint, MASK):
                value &= (1 << min(constraint.bits, symbol.width)) - 1
        return value

    def satisfied(self, values: Mapping[str, int]) -> bool:
        if self.constrained:
            consts = {
                key[1:]: Const(value, self.by_key[key].width) for key, value in values.items() if key.startswith("?")
            }
            for symbol in self.constrained:
                const = consts[symbol.key[1:]]
                for constraint in symbol.constraints:
                    if constraint.check(const, consts) is not True:
                        return False
        if self.guards:
            env = EvalEnv(values, self.width)
            try:
                return all(guard(env) != 0 for guard in self.guards)
            except EvalError:
                return False
        return True


def _run_sample(lhs: Any, rhs: Any, env: EvalEnv) -> Tuple[Any, Any]:
    try:
        left = lhs(env)
    except EvalError:
        left = _UNDEFINED
    try:
        right = rhs(env)
    except EvalError:
        right = _UNDEFINED
    return left, right


class _Context:
    """Everything one signature check needs."""

    def __init__(self, rule: RewriteRule, plan: _Plan, width: int, samples: int, seed: int,
                 work: Optional[_Work] = None) -> None:
        self.rule = rule
        self.plan = plan
        self.width = width
        self.samples = samples
        #: Budget and stop signal polled by the passes (``None``: run to the end).
        self.work = work
        self._charged_attempts = 0
        self.lhs = compile_expr(plan.lhs, width)
        self.rhs = compile_expr(plan.rhs, width)
        self.symbols = _symbols(plan.lhs, plan.rhs, width)
        self.modes = ("saturate", "modulo") if _shifts(plan.lhs, plan.rhs) else ("saturate",)
        #: Work steps charged per iteration of a pass (one evaluation of both sides in every shift convention).
        self.unit = 1 + (plan.lhs.node_count + plan.rhs.node_count) * len(self.modes) // _NODES_PER_STEP
        #: Work steps charged per drawn assignment (a draw evaluates the ``where`` conditions).
        self.draw_unit = 1 + sum(guard.node_count for guard in rule.guards) // _NODES_PER_STEP
        signature = ",".join(str(item) for item in plan.signature)
        self.rng = random.Random(f"il-rewrite:{seed}:{width}:{plan.variant}:{signature}:{rule.text}")
        self.env = EvalEnv(width=width, rng=self.rng)
        self.sampler = _Sampler(self.rng, width, self.symbols, rule.guards, (plan.lhs, plan.rhs))

    def compare(self, assignment: Mapping[str, int], phi_choice: int,
                salt: Optional[int] = None) -> Tuple[Optional[Tuple[Any, Any, str]], bool]:
        """A disagreement (``None`` if both sides agree in every shift convention) and whether both are undefined.

        ``salt`` fixes the values of loads, calls and opaque nodes (see :class:`~.evaluate.EvalEnv`);
        without one they are drawn at random.
        """
        both_undefined = False
        for index, mode in enumerate(self.modes):
            env = self.env
            env.reset(phi_choice, salt)
            env.shift_mode = mode
            env.values.update(assignment)
            left, right = _run_sample(self.lhs, self.rhs, env)
            if left is _UNDEFINED and right is _UNDEFINED:
                both_undefined = both_undefined or index == 0
                continue
            if left is _UNDEFINED or right is _UNDEFINED or left != right:
                return (left, right, mode), False
        return None, both_undefined

    def exhaustive(self) -> bool:
        if _uninterpreted(self.plan.lhs, self.plan.rhs):
            return False
        bits = sum(symbol.width for symbol in self.symbols)
        if bits > MAX_WIDTH:
            return False
        space = 1 << bits
        if space <= self.samples:
            return True
        if space > EXHAUSTIVE_POINTS or any(symbol.width > 8 for symbol in self.symbols):
            return False
        cost = space * (self.plan.lhs.node_count + self.plan.rhs.node_count) * len(self.modes)
        return cost <= _EXHAUSTIVE_BUDGET

    def charge(self, iterations: int) -> None:
        """Charge ``iterations`` loop iterations and the draws made since the last charge; poll the stop signal."""
        if self.work is not None:
            attempts = self.sampler.attempts
            self.work.charge(iterations * self.unit + (attempts - self._charged_attempts) * self.draw_unit)
            self._charged_attempts = attempts


def _polled(items: Iterable[Any], context: _Context) -> Iterable[Any]:
    """``items``, charging the work and polling the stop signal every :data:`_POLL_EVERY` of them.

    Without a budget or stop signal ``items`` is returned as it is, so an
    unbounded check runs exactly as before.
    """
    if context.work is None:
        return items
    return _charging(items, context)


def _charging(items: Iterable[Any], context: _Context) -> Iterable[Any]:
    for index, item in enumerate(items):
        if index and not index % _POLL_EVERY:
            context.charge(_POLL_EVERY)
        yield item


def _result(context: _Context, equivalent: bool, compared: int, undefined: int, exhaustive: bool,
            assignment: Optional[Mapping[str, int]] = None, outcome: Optional[Tuple[Any, Any, str]] = None,
            reason: str = "") -> EquivalenceResult:
    plan = context.plan
    spelling = "" if plan.variant == 0 else format_pattern(context.rule.variants[plan.variant])
    if equivalent:
        return EquivalenceResult(True, context.width, compared, undefined, exhaustive,
                                 checked=((plan.variant, plan.signature),))
    if outcome is None:
        return EquivalenceResult(False, context.width, compared, undefined, exhaustive, reason=reason,
                                 operand_widths=plan.signature, spelling=spelling)
    left, right, mode = outcome
    if left is _UNDEFINED:
        reason = "the pattern is undefined where the replacement is defined"
    elif right is _UNDEFINED:
        reason = "the replacement is undefined where the pattern is defined"
    else:
        reason = "the two sides differ"
    assert assignment is not None
    sizes = tuple((symbol.key, symbol.width) for symbol in context.symbols
                  if symbol.width != context.width and symbol.key in assignment)
    return EquivalenceResult(
        False,
        context.width,
        compared + 1,
        undefined,
        exhaustive,
        tuple(assignment.items()),
        None if left is _UNDEFINED else left,
        None if right is _UNDEFINED else right,
        reason,
        plan.signature,
        sizes,
        mode if len(context.modes) > 1 else "",
        spelling,
    )


def _check_sampled(context: _Context) -> EquivalenceResult:
    sampler = context.sampler
    compared = undefined = failures = 0
    for _ in _polled(range(context.samples), context):
        assignment = sampler.assignment()
        if assignment is None:
            failures += 1
            if failures > max(16, context.samples // 2):
                return _result(context, False, compared, undefined, False,
                               reason="the constant constraints could not be satisfied")
            continue
        phi_choice = context.rng.randrange(64)
        outcome, both_undefined = context.compare(assignment, phi_choice, sampler.salt)
        if outcome is not None:
            return _result(context, False, compared, undefined, False, assignment, outcome)
        if both_undefined:
            undefined += 1
        compared += 1
    if compared == 0:
        return _result(context, False, 0, 0, False, reason="the constant constraints could not be satisfied")
    return _result(context, True, compared, undefined, False)


def _check_exhaustive(context: _Context) -> EquivalenceResult:
    sampler = context.sampler
    keys = [symbol.key for symbol in context.symbols]
    ranges = [range(1 << symbol.width) for symbol in context.symbols]
    compared = undefined = 0
    for combo in _polled(itertools.product(*ranges), context):
        assignment = dict(zip(keys, combo))
        if not sampler.satisfied(assignment):
            continue
        outcome, both_undefined = context.compare(assignment, 0)
        if outcome is not None:
            return _result(context, False, compared, undefined, True, assignment, outcome)
        if both_undefined:
            undefined += 1
        compared += 1
    if compared == 0:
        return _result(context, False, 0, 0, True, reason="the constant constraints cannot be satisfied")
    return _result(context, True, compared, undefined, True)


def _small_values(context: _Context) -> Optional[List[range]]:
    """Value ranges of the small-value pass, or ``None`` when it would be too expensive."""
    symbols = context.symbols
    if not symbols or len(symbols) > 4:
        return None
    ranges = [range(min(_SMALL_VALUES, 1 << symbol.width)) for symbol in symbols]
    points = 1
    for item in ranges:
        points *= len(item)
    cost = points * (context.plan.lhs.node_count + context.plan.rhs.node_count) * len(context.modes)
    return ranges if cost <= _EXHAUSTIVE_BUDGET else None


def _check_small(context: _Context) -> Tuple[Optional[EquivalenceResult], int]:
    """Every combination of the values 0..15, evaluated at the real width (a failure is a real counterexample).

    For rules built from operations whose low bits depend only on the low
    bits of their operands (``+ - * & | ^ ~`` and negation) this covers
    every 4-bit input, so it is an exhaustive proof at 4 bits.
    """
    ranges = _small_values(context)
    if ranges is None:
        return None, 0
    keys = [symbol.key for symbol in context.symbols]
    compared = 0
    for combo in _polled(itertools.product(*ranges), context):
        assignment = dict(zip(keys, combo))
        if not context.sampler.satisfied(assignment):
            continue
        outcome, _ = context.compare(assignment, 0)
        if outcome is not None:
            return _result(context, False, compared, 0, False, assignment, outcome), compared
        compared += 1
    return None, compared


def _literal_points(context: _Context) -> Iterable[Tuple[Dict[str, int], Optional[int]]]:
    """Assignments of the literal pass: inputs built from the rule's constants, then solved comparisons."""
    sampler = context.sampler
    drawn = sampler.drawn
    if not drawn:
        return
    count = 0
    if sampler.literals:
        options = [_derived(sampler.literals, symbol.width) + _corners(symbol.width)[:3] for symbol in drawn]
        total = 1
        for option in options:
            total *= len(option)
        if total <= _LITERAL_POINTS:
            for combo in itertools.product(*options):
                yield dict(zip((symbol.key for symbol in drawn), combo)), sampler.new_salt()
            count = total
        else:
            # One input at a time takes every literal-derived value; the others stay at a base value.
            for base in (0, -1, 1):
                for index, symbol in enumerate(drawn):
                    for value in options[index]:
                        if count >= _LITERAL_POINTS:
                            break
                        point = {item.key: base & ((1 << item.width) - 1) for item in drawn}
                        point[symbol.key] = value
                        count += 1
                        yield point, sampler.new_salt()
    if not sampler.seeders:
        return
    bases: List[Dict[str, int]] = [{symbol.key: 0 for symbol in drawn}]
    for _ in range(_SEED_BASES - 1):
        bases.append({symbol.key: context.rng.getrandbits(symbol.width) for symbol in drawn})
    for base in bases:
        for solved, other in sampler.seeders:
            for delta in _SEED_DELTAS:
                point = dict(base)
                salt = sampler.new_salt()
                if sampler.seed(point, solved, other, delta):
                    yield point, salt


def _check_literals(context: _Context) -> Tuple[Optional[EquivalenceResult], int]:
    """Inputs at which the rule's own constants and comparisons change value (a failure is a real counterexample).

    Random values almost never hit ``x == 0xdeadbeef`` or ``(x ^ k) == c``
    at 32 or 64 bits.  This pass tries every value derived from the rule's
    literals (:func:`_derived`) and, for each comparison, inputs solved so
    that its operands are equal or one apart (:class:`_Inverter`).
    """
    compared = 0
    for point, salt in _polled(_literal_points(context), context):
        if not context.sampler.complete(point):
            continue
        outcome, _ = context.compare(point, 0, salt)
        if outcome is not None:
            return _result(context, False, compared, 0, False, point, outcome), compared
        compared += 1
    return None, compared


def _check_signature(rule: RewriteRule, plan: _Plan, width: int, samples: int, seed: int,
                     prover: Optional[Prover] = None, work: Optional[_Work] = None) -> EquivalenceResult:
    if work is not None:
        work.charge(1)  # once per signature, before any pass starts
    context = _Context(rule, plan, width, samples, seed, work)
    if context.exhaustive():
        return _check_exhaustive(context)
    failure, small = _check_small(context)
    if failure is not None:
        return failure
    failure, literal = _check_literals(context)
    if failure is not None:
        return failure
    result = _check_sampled(context)
    if small or literal:
        result = dataclasses.replace(result, small=small, literal=literal)
    if prover is None or not result.equivalent:
        return result
    return _check_proof(context, result, prover)


def _check_proof(context: _Context, result: EquivalenceResult, prover: Prover) -> EquivalenceResult:
    """Ask ``prover`` about a signature the sampling passes accepted.

    A proof marks the result :attr:`~EquivalenceResult.proved`.  A
    counterexample is evaluated on both sides like any sample and rejects
    the rule only if they really differ there (so a solver that models
    something differently can never reject a correct rule); otherwise, and
    on any other answer or error, the sampled result stands.
    """
    plan = context.plan
    problem = ProofProblem(
        context.rule.text,
        plan.lhs,
        plan.rhs,
        tuple(context.rule.guards),
        context.width,
        tuple((symbol.key, symbol.width, tuple(symbol.constraints)) for symbol in context.symbols),
        context.modes,
    )
    try:
        verdict = prover(problem)
    except Exception:  # noqa: BLE001 - an optional, pluggable procedure must not break verification
        return result
    if not isinstance(verdict, ProofVerdict):
        return result
    if verdict.status == PROVED:
        return dataclasses.replace(result, proved=True)
    if verdict.status != REFUTED or context.sampler.uninterpreted:
        return result  # uninterpreted values of a model cannot be replayed by evaluation
    widths = {symbol.key: symbol.width for symbol in context.symbols}
    assignment: Dict[str, int] = {}
    for key, value in verdict.counterexample:
        if key not in widths or isinstance(value, bool) or not isinstance(value, int):
            return result
        assignment[key] = value & ((1 << widths[key]) - 1)
    if set(assignment) != set(widths) or not context.sampler.satisfied(assignment):
        return result
    phi_choice = verdict.phi_choice if isinstance(verdict.phi_choice, int) and verdict.phi_choice >= 0 else 0
    outcome, _ = context.compare(assignment, phi_choice)
    if outcome is None:
        return result
    failure = _result(context, False, result.samples, result.undefined, False, assignment, outcome)
    return dataclasses.replace(failure, small=result.small, literal=result.literal, solver_counterexample=True)


def verify_rule(
    rule: Union[RewriteRule, str],
    width: int,
    samples: int = 10000,
    seed: int = 0,
    slots: Optional[Sequence[int]] = None,
    variant: int = 0,
    prover: Optional[Prover] = None,
    should_stop: Optional[Callable[[], bool]] = None,
    budget: Optional[VerifyBudget] = None,
) -> EquivalenceResult:
    """Check ``rule`` at root ``width``; see the module docstring.

    By default every signature of :func:`checked_signatures` is checked for
    the rule's own pattern; ``slots`` checks exactly one signature and
    ``variant`` selects another spelling of the pattern
    (:attr:`~.rewriter.RewriteRule.variants`).  ``prover``, when given, is
    asked about every signature the sampling passes accepted and was not
    checked exhaustively (see :func:`_check_proof`).  ``should_stop`` (a
    callable) and ``budget`` (a :class:`VerifyBudget`) bound the work: when
    the callable returns true or the budget runs out,
    :class:`~.errors.VerificationStoppedError` is raised.
    """
    if prover is not None and not callable(prover):
        raise ConfigError("prover must be callable")
    work = _work(should_stop, budget)
    rule = _as_rule(rule)
    width = _check_int(width, "width", 1, MAX_WIDTH)
    samples = _check_int(samples, "samples", 1, MAX_SAMPLES)
    seed = _check_int(seed, "seed", -(1 << 63), (1 << 63) - 1)
    variant = _check_int(variant, "variant", 0, len(rule.variants) - 1)
    pattern = rule.variants[variant]
    forced = forced_width(pattern)
    if forced and forced != width:
        return EquivalenceResult(True, width, 0, reason="the rule cannot match an expression of this width")
    lhs_width = _side_width(pattern, width)
    rhs_width = _side_width(rule.replacement, width)
    if lhs_width != rhs_width and not _comparison_root(pattern, rule.replacement):
        return EquivalenceResult(
            False, width, 0, reason=f"the pattern yields {lhs_width} bits but the replacement yields {rhs_width}"
        )
    if slots is not None:
        signature = tuple(_check_int(item, "operand width", 0, MAX_WIDTH) for item in slots)
        plan = _plan(rule, variant, width, signature) if all(signature) else None
        if plan is None:
            if signature and not all(signature):
                return EquivalenceResult(False, width, 0, reason="an operand has an unknown width",
                                         operand_widths=signature)
            return EquivalenceResult(True, width, 0, reason="the rule cannot apply with these operand widths")
        return _check_signature(rule, plan, width, samples, seed, prover, work)
    total = undefined = small = literal = 0
    exhaustive = True
    proved = proofs = 0
    checked: List[Tuple[int, Tuple[int, ...]]] = []
    for signature in checked_signatures(rule, width, variant):
        plan = _plan(rule, variant, width, signature)
        assert plan is not None
        result = _check_signature(rule, plan, width, samples, seed, prover, work)
        if not result.equivalent:
            return result
        proved += result.proved or result.exhaustive
        proofs += result.proved
        total += result.samples
        undefined += result.undefined
        small += result.small
        literal += result.literal
        exhaustive = exhaustive and result.exhaustive
        checked.extend(result.checked)
    if not checked:
        return EquivalenceResult(True, width, 0, reason="the rule cannot match an expression of this width")
    return EquivalenceResult(True, width, total, undefined, exhaustive, checked=tuple(checked), small=small,
                             literal=literal, proved=bool(proofs) and proved == len(checked))


def forced_width(expr: Expr) -> int:
    """Width ``expr`` must have, from its own width or a sized operand in a same-width position (0 if free).

    This follows the matcher's width discipline: below a node, both operands
    of arithmetic, bitwise and (at the root) comparison operations and the
    operand of ``~``/``-`` share its width, so ``?x::32 & 0xffffffff`` and
    ``zx.q(?x) & 0xffffffff`` can only match 32- and 64-bit expressions.
    Extension operands, shift amounts, nested comparisons, addresses and call
    arguments are free positions and force nothing.  For a comparison at the
    root it is the width of the operands (the width a rule is checked at).
    """
    stack = [expr]
    while stack:
        node = stack.pop()
        if isinstance(node, Load):
            if node.size:
                return node.size * 8
            continue
        if isinstance(node, (Store, Call)):
            continue
        if isinstance(node, BinOp) and node.op in COMPARISON_OPS and node is not expr:
            continue  # a nested comparison is a boolean that adapts to its consumer
        if node.width:
            return node.width
        if isinstance(node, BinOp):
            if node.op not in SHIFT_OPS:
                stack.append(node.right)
            stack.append(node.left)
        elif isinstance(node, UnaryOp):
            if node.op not in FREE_OPERAND_OPS:
                stack.append(node.expr)
        elif isinstance(node, Phi):
            stack.extend(reversed(node.vars))
    return 0


def _side_width(expr: Expr, width: int) -> Union[int, str]:
    """Width of one side of a rule checked at ``width`` ("store" for stores)."""
    if isinstance(expr, Store):
        return "store"
    return forced_width(expr) or width


def _comparison_root(pattern: Expr, replacement: Expr) -> bool:
    """A boolean root (a comparison on either side) has no width of its own to compare."""
    return (isinstance(pattern, BinOp) and pattern.op in COMPARISON_OPS) or (
        isinstance(replacement, BinOp) and replacement.op in COMPARISON_OPS
    )


def check_equivalence(rule: Union[RewriteRule, str], width: int, samples: int = 10000, seed: int = 0) -> bool:
    """Whether both sides of ``rule`` agree on every sampled input at ``width`` bits."""
    return verify_rule(rule, width, samples, seed).equivalent


def verify_rule_widths(
    rule: Union[RewriteRule, str],
    widths: Optional[Iterable[int]] = None,
    samples: int = 10000,
    seed: int = 0,
    prover: Optional[Prover] = None,
    should_stop: Optional[Callable[[], bool]] = None,
    budget: Optional[VerifyBudget] = None,
) -> Dict[int, EquivalenceResult]:
    """Check ``rule`` at each width (default: the rule's own widths, else 8/16/32/64); see :func:`verify_rule`.

    Every width is checked, also after one fails.  ``should_stop`` and
    ``budget`` apply to all of them together.
    """
    rule = _as_rule(rule)
    chosen = tuple(widths) if widths is not None else (rule.widths or DEFAULT_WIDTHS)
    return {width: verify_rule(rule, width, samples, seed, prover=prover, should_stop=should_stop, budget=budget)
            for width in chosen}
