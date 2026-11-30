"""Optional SMT proofs of rule signatures with z3 (the ``z3-solver`` package).

:func:`prove` answers a :class:`~.core.equivalence.ProofProblem`: it
translates both sides of one operand-width signature into bit-vector terms
with the semantics of :mod:`.core.evaluate`, and asks z3 whether an input
exists that satisfies the constraints and guards and on which the two
sides differ, or only one of them is undefined.  Loads, calls and opaque
nodes become uninterpreted functions (a proof then holds for every memory
and every callee), and the phi choice is a free value.  ``unsat`` is a
proof; ``sat`` yields a counterexample, which the checker re-evaluates
before it rejects anything; a timeout, an unsupported node or any error is
"unknown", and the sampled verdict stands.

z3 is not part of Binary Ninja's Python.  When it cannot be imported,
:func:`available` is false and :func:`make_prover` returns ``None``, so the
plugin works exactly as without this module.  Each query uses its own z3
context, so proofs may run on several analysis threads at once.  This module
is pure Python apart from that optional import; it never imports
``binaryninja``.
"""

from __future__ import annotations

import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

from .core.equivalence import PROVED, REFUTED, UNKNOWN, ProofProblem, ProofVerdict
from .core.evaluate import effective_width
from .core.expr import (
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
)
from .core.pattern import COMPLEMENT_OF, EQ, MASK, NE, WidthRef, Wildcard

__all__ = ["available", "prove", "make_prover", "TIMEOUT_MS", "RULE_BUDGET_MS"]

#: Time z3 may spend on one signature and shift convention.
TIMEOUT_MS = 1000
#: Time all queries about one rule may take before the rest are answered "unknown" at once.
RULE_BUDGET_MS = 8000
_MAX_RULES_TRACKED = 4096

_z3: Any = None
_z3_lock = threading.Lock()
_budget_lock = threading.Lock()
_spent: Dict[str, float] = {}


def _module() -> Any:
    """The z3 module, or ``None`` when it cannot be imported (looked up once)."""
    global _z3
    with _z3_lock:
        if _z3 is None:
            try:
                import z3  # noqa: PLC0415 - optional dependency, imported on first use
            except Exception:  # noqa: BLE001 - missing, or broken native library
                _z3 = False
            else:
                _z3 = z3
        return _z3 or None


def available() -> bool:
    """Whether z3 can be used."""
    return _module() is not None


class _Unsupported(Exception):
    """The problem contains something this translation does not model."""


_Term = Any  # a z3 bit-vector expression
_Cond = Any  # a z3 boolean expression


class _Store:
    __slots__ = ("addr", "value", "size")

    def __init__(self, addr: _Term, value: _Term, size: int) -> None:
        self.addr = addr
        self.value = value
        self.size = size


class _Translator:
    """Bit-vector terms for expressions evaluated at ``base`` bits under one shift convention."""

    def __init__(self, z3: Any, ctx: Any, problem: ProofProblem, mode: str) -> None:
        self.z3 = z3
        self.ctx = ctx
        self.base = problem.width
        self.mode = mode
        self.true = z3.BoolVal(True, ctx)
        # z3 identifies constants by name, so every name is generated: a variable called "phi" or "uf0"
        # must not become the phi choice or an uninterpreted value.
        self.symbols: Dict[str, _Term] = {}
        for number, (key, width, _) in enumerate(problem.symbols):
            self.symbols[key] = z3.BitVec(f"s{number}", width, ctx)
        # Uninterpreted values are as wide as anything in the problem, then cut to the width each use reads.
        top = self.base
        for side in (problem.lhs, problem.rhs) + tuple(problem.guards):
            for node in iter_nodes(side):
                top = max(top, node.width or 0, (node.size * 8) if isinstance(node, (Load, Store)) else 0)
        self.top = top
        self.functions: Dict[Tuple[Any, ...], Any] = {}
        self.phi = z3.BitVec("phi", 16, ctx)

    # -- helpers ---------------------------------------------------------------------------

    def const(self, value: int, width: int) -> _Term:
        return self.z3.BitVecVal(value & ((1 << width) - 1), width, self.ctx)

    def resize(self, term: _Term, width: int) -> _Term:
        """``term`` zero-extended or cut to ``width`` bits (what masking a non-negative value does)."""
        size = term.size()
        if size == width:
            return term
        if size < width:
            return self.z3.ZeroExt(width - size, term)
        return self.z3.Extract(width - 1, 0, term)

    def both(self, first: Optional[_Cond], second: Optional[_Cond]) -> Optional[_Cond]:
        if first is None:
            return second
        if second is None:
            return first
        return self.z3.And(first, second)

    def boolean(self, condition: _Cond) -> _Term:
        return self.z3.If(condition, self.const(1, 1), self.const(0, 1))

    def function(self, key: Tuple[Any, ...], arity: int) -> Any:
        found = self.functions.get(key)
        if found is None:
            sorts = [self.z3.BitVecSort(self.top, self.ctx)] * (arity + 1)
            found = self.z3.Function(f"uf{len(self.functions)}", *sorts)
            self.functions[key] = found
        return found

    # -- translation -----------------------------------------------------------------------

    def run(self, node: Expr, width: int) -> Tuple[Any, Optional[_Cond]]:
        """``(value, defined)`` of ``node`` in a context of ``width`` bits (``defined`` ``None`` means always)."""
        z3 = self.z3
        base = self.base
        if isinstance(node, Wildcard):
            return self.leaf("?" + node.name, node.width or width), None
        if isinstance(node, WidthRef):
            return self.const(base, width), None
        if isinstance(node, Var):
            return self.leaf(node.name, node.width or width), None
        if isinstance(node, Const):
            own = node.width or width
            return self.const(node.value, own), None
        if isinstance(node, BinOp):
            return self.binop(node, node.width or width)
        if isinstance(node, UnaryOp):
            return self.unary(node, node.width or width)
        if isinstance(node, Load):
            addr, defined = self.run(node.addr, base)
            read = node.size * 8 or width
            value = self.function(("load", node.size), 1)(self.resize(addr, self.top))
            return self.resize(value, read), defined
        if isinstance(node, Store):
            addr, first = self.run(node.addr, base)
            value, second = self.run(node.value, node.size * 8 or base)
            return _Store(addr, value, node.size), self.both(first, second)
        if isinstance(node, Call):
            parts = [self.run(child, base) for child in (node.target,) + tuple(node.args)]
            defined = None
            for _, condition in parts:
                defined = self.both(defined, condition)
            function = self.function(("call", len(node.args)), len(node.args) + 1)
            value = function(*(self.resize(item, self.top) for item, _ in parts))
            return self.resize(value, width), defined
        if isinstance(node, Opaque):
            key = ("opaque", node.text, node.tag)
            value = self.functions.get(key)
            if value is None:
                value = z3.BitVec(f"opaque{len(self.functions)}", self.top, self.ctx)
                self.functions[key] = value
            return self.resize(value, node.width or width), None
        if isinstance(node, Phi):
            own = node.width or width
            sources = [self.run(item, own) for item in node.vars]
            # Phi sources are variables or wildcards; the evaluator returns the chosen one as it is
            # (reduced to its own width), so every source is zero-extended to the widest.
            size = max(item.size() for item, _ in sources)
            index = z3.URem(self.phi, self.z3.BitVecVal(len(sources), 16, self.ctx))
            value, defined = sources[-1]
            value = self.resize(value, size)
            defined = self.true if defined is None else defined
            for number in range(len(sources) - 2, -1, -1):
                item, condition = sources[number]
                chosen = index == number
                value = z3.If(chosen, self.resize(item, size), value)
                defined = z3.If(chosen, self.true if condition is None else condition, defined)
            return value, defined
        raise _Unsupported(type(node).__name__)

    def leaf(self, key: str, width: int) -> _Term:
        term = self.symbols.get(key)
        if term is None:
            raise _Unsupported(f"symbol {key} has no value")
        return self.resize(term, width)

    def value(self, node: Expr, width: int) -> Tuple[_Term, Optional[_Cond]]:
        term, defined = self.run(node, width)
        if isinstance(term, _Store):
            raise _Unsupported("a store used as a value")
        return term, defined

    def binop(self, node: BinOp, width: int) -> Tuple[_Term, Optional[_Cond]]:
        z3 = self.z3
        op = node.op
        left, first = self.value(node.left, width)
        right, second = self.value(node.right, self.base if op in SHIFT_OPS else width)
        defined = self.both(first, second)
        if op in (Op.DIVU, Op.MODU):
            # The evaluator divides the operands as they are, then reduces the result.
            size = max(width, left.size(), right.size())
            a, b = self.resize(left, size), self.resize(right, size)
            result = z3.UDiv(a, b) if op is Op.DIVU else z3.URem(a, b)
            return self.resize(result, width), self.both(defined, b != 0)
        if op in SHIFT_OPS or op in (Op.ROL, Op.ROR):
            return self.shift(op, self.resize(left, width), right, width), defined
        a, b = self.resize(left, width), self.resize(right, width)
        if op is Op.ADD:
            return a + b, defined
        if op is Op.SUB:
            return a - b, defined
        if op is Op.MUL:
            return a * b, defined
        if op is Op.AND:
            return a & b, defined
        if op is Op.OR:
            return a | b, defined
        if op is Op.XOR:
            return a ^ b, defined
        if op in (Op.DIVS, Op.MODS):
            smallest = self.const(1 << (width - 1), width)
            ok = z3.And(b != 0, z3.Not(z3.And(b == self.const(-1, width), a == smallest)))
            # bvsdiv truncates toward zero and bvsrem takes the sign of the dividend, as in C.
            result = a / b if op is Op.DIVS else z3.SRem(a, b)
            return result, self.both(defined, ok)
        if op in COMPARISON_OPS:
            comparisons: Dict[Op, Callable[[_Term, _Term], _Cond]] = {
                Op.CMPE: lambda x, y: x == y,
                Op.CMPNE: lambda x, y: x != y,
                Op.CMPULT: z3.ULT,
                Op.CMPULE: z3.ULE,
                Op.CMPUGT: z3.UGT,
                Op.CMPUGE: z3.UGE,
                Op.CMPSLT: lambda x, y: x < y,
                Op.CMPSLE: lambda x, y: x <= y,
                Op.CMPSGT: lambda x, y: x > y,
                Op.CMPSGE: lambda x, y: x >= y,
            }
            return self.boolean(comparisons[op](a, b)), defined
        raise _Unsupported(op.name)

    def shift(self, op: Op, a: _Term, amount: _Term, width: int) -> _Term:
        """Shifts and rotations of ``a`` by the raw ``amount`` (``binary_value`` with this translator's mode)."""
        z3 = self.z3
        size = amount.size()
        common = max(size, width.bit_length() + 1)
        wide = self.resize(amount, common)
        if self.mode == "modulo" or op in (Op.ROL, Op.ROR):
            wide = z3.URem(wide, z3.BitVecVal(width, common, self.ctx))
        # Below the width the amount fits in ``width`` bits; at or above it the result is fixed.
        large = z3.UGE(wide, z3.BitVecVal(width, common, self.ctx))
        bits = self.resize(wide, width)
        if op is Op.LSL:
            return z3.If(large, self.const(0, width), a << bits)
        if op is Op.LSR:
            return z3.If(large, self.const(0, width), z3.LShR(a, bits))
        if op is Op.ASR:
            return z3.If(large, a >> (width - 1), a >> bits)
        full = self.const(width, width)  # the width itself fits in ``width`` bits
        if op is Op.ROR:  # a rotation right by n is one left by (width - n) % width
            bits = z3.URem(full - bits, full)
        # n in [0, width): (a << n) | (a >> (width - n)); for n == 0 the right part shifts by the width, giving 0.
        return (a << bits) | z3.LShR(a, full - bits)

    def unary(self, node: UnaryOp, width: int) -> Tuple[_Term, Optional[_Cond]]:
        z3 = self.z3
        op = node.op
        if op in FREE_OPERAND_OPS:
            operand, defined = self.value(node.expr, self.base)
            own = effective_width(node.expr, self.base)
            if not isinstance(own, int):  # pragma: no cover - stores cannot be operands
                raise _Unsupported("a store operand")
            a = self.resize(operand, own)
            if op is Op.BOOL_TO_INT:
                return self.resize(self.boolean(a != 0), width), defined
            if op is Op.SX and own < width:
                return z3.SignExt(width - own, a), defined
            return self.resize(a, width), defined
        operand, defined = self.value(node.expr, width)
        a = self.resize(operand, width)
        if op is Op.NOT:
            return ~a, defined
        if op is Op.NEG:
            return -a, defined
        if op is Op.POPCOUNT:
            total = self.const(0, width)
            for bit in range(width):
                total = total + self.resize(z3.Extract(bit, bit, a), width)
            return total, defined
        if op is Op.LOG2:
            result = self.const(0, width)
            for bit in range(width):
                result = z3.If(z3.Extract(bit, bit, a) == 1, self.const(bit, width), result)
            return result, self.both(defined, a != 0)
        if op is Op.POW2:
            power = z3.And(a != 0, a & (a - 1) == 0)
            return self.resize(self.boolean(power), width), defined
        raise _Unsupported(op.name)

    # -- the question ----------------------------------------------------------------------

    def differ(self, left: Any, right: Any) -> _Cond:
        z3 = self.z3
        if isinstance(left, _Store) or isinstance(right, _Store):
            if not (isinstance(left, _Store) and isinstance(right, _Store)) or left.size != right.size:
                return self.true
            parts = []
            for first, second in ((left.addr, right.addr), (left.value, right.value)):
                size = max(first.size(), second.size())
                parts.append(self.resize(first, size) != self.resize(second, size))
            return z3.Or(*parts)
        size = max(left.size(), right.size())
        return self.resize(left, size) != self.resize(right, size)

    def precondition(self, problem: ProofProblem) -> _Cond:
        z3 = self.z3
        parts: List[_Cond] = [self.true]
        for key, width, constraints in problem.symbols:
            term = self.symbols[key]
            for constraint in constraints:
                if isinstance(constraint, EQ):
                    parts.append(term == self.const(constraint.value, width))
                elif isinstance(constraint, NE):
                    parts.append(term != self.const(constraint.value, width))
                elif isinstance(constraint, MASK):
                    if constraint.bits < width:
                        parts.append(z3.Extract(width - 1, constraint.bits, term) == 0)
                elif isinstance(constraint, COMPLEMENT_OF):
                    partner = self.symbols.get("?" + constraint.other)
                    if partner is None:
                        parts.append(z3.BoolVal(False, self.ctx))
                    else:
                        parts.append(term == ~self.resize(partner, width))
                else:
                    raise _Unsupported(type(constraint).__name__)
        for guard in problem.guards:
            for node in iter_nodes(guard):
                if isinstance(node, (Load, Store, Call, Opaque, Phi)):
                    raise _Unsupported("a guard reads memory or calls")
            value, defined = self.value(guard, self.base)
            parts.append(value != 0)
            if defined is not None:
                parts.append(defined)
        return z3.And(*parts)


def _defined(translator: _Translator, condition: Optional[_Cond]) -> _Cond:
    return translator.true if condition is None else condition


def _charge(rule: str, seconds: float) -> None:
    with _budget_lock:
        if rule not in _spent and len(_spent) >= _MAX_RULES_TRACKED:
            _spent.pop(next(iter(_spent)))
        _spent[rule] = _spent.get(rule, 0.0) + seconds


def _over_budget(rule: str, budget_ms: int) -> bool:
    with _budget_lock:
        return _spent.get(rule, 0.0) * 1000 >= budget_ms


def prove(problem: ProofProblem, timeout_ms: int = TIMEOUT_MS, budget_ms: int = RULE_BUDGET_MS) -> ProofVerdict:
    """Decide ``problem`` with z3 (see the module docstring)."""
    z3 = _module()
    if z3 is None:
        return ProofVerdict(UNKNOWN, detail="z3 is not installed")
    if not isinstance(problem, ProofProblem):
        raise TypeError(f"expected a ProofProblem, got {type(problem).__name__}")
    if _over_budget(problem.rule, budget_ms):
        return ProofVerdict(UNKNOWN, detail="the time budget of this rule is used up")
    started = time.monotonic()
    try:
        return _prove(z3, problem, timeout_ms)
    except _Unsupported as exc:
        return ProofVerdict(UNKNOWN, detail=f"not modelled: {exc}")
    except Exception as exc:  # noqa: BLE001 - z3 errors (memory, interrupted...) leave the sampled verdict
        return ProofVerdict(UNKNOWN, detail=f"z3 failed: {type(exc).__name__}")
    finally:
        _charge(problem.rule, time.monotonic() - started)


def _prove(z3: Any, problem: ProofProblem, timeout_ms: int) -> ProofVerdict:
    for mode in problem.modes:
        ctx = z3.Context()
        translator = _Translator(z3, ctx, problem, mode)
        left, left_defined = translator.run(problem.lhs, problem.width)
        right, right_defined = translator.run(problem.rhs, problem.width)
        dl, dr = _defined(translator, left_defined), _defined(translator, right_defined)
        bad = z3.And(
            translator.precondition(problem),
            z3.Or(z3.Xor(dl, dr), z3.And(dl, dr, translator.differ(left, right))),
        )
        solver = z3.Solver(ctx=ctx)
        solver.set("timeout", int(timeout_ms))
        solver.add(bad)
        answer = solver.check()
        if answer == z3.unsat:
            continue
        if answer != z3.sat:
            return ProofVerdict(UNKNOWN, detail=f"z3 gave up ({solver.reason_unknown()})")
        model = solver.model()
        values = tuple(
            (key, model.eval(term, model_completion=True).as_long()) for key, term in translator.symbols.items()
        )
        choice = model.eval(translator.phi, model_completion=True).as_long()
        return ProofVerdict(REFUTED, values, choice, detail=f"shift convention {mode}")
    return ProofVerdict(PROVED)


def make_prover(enabled: bool = True, timeout_ms: int = TIMEOUT_MS,
                budget_ms: int = RULE_BUDGET_MS) -> Optional[Callable[[ProofProblem], ProofVerdict]]:
    """A prover for :func:`~.core.equivalence.verify_rule`, or ``None`` when disabled or z3 is missing."""
    if not enabled or not available():
        return None

    def prover(problem: ProofProblem) -> ProofVerdict:
        return prove(problem, timeout_ms, budget_ms)

    return prover
