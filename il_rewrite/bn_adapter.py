"""Binary Ninja side of IL Rewrite Rules.

* :class:`MlilConverter` and :class:`HlilConverter` turn MLIL and HLIL
  expressions into core :class:`~.core.expr.Expr` trees.  Operations that
  are compositions of simpler ones (double-precision multiply and divide,
  carries, bit tests, variable fields and splits, overflow tests) become
  their exact expansions (:mod:`.core.sugar`); operations the core does not
  model become :class:`~.core.expr.Opaque` leaves whose operands are
  analysed separately, so nothing is silently lost.
* :func:`analyze_function` runs a :class:`~.core.rewriter.RewriteEngine`
  over every value expression of a function (MLIL or HLIL) and returns
  findings.  With ``forward=True`` it also looks through single-use MLIL
  temporaries (SSA definitions with one use), so code spread over several
  statements (``t = a & b; u = a ^ b; return u + t*2``) is matched as one
  expression.
* :func:`annotate_function` / :func:`clear_annotations` write and remove the
  comment annotations and keep the ledger in view metadata.
* :class:`MlilRewriter` is the workflow-activity side: it copies an MLIL
  function with ``translate`` and emits the simplified form of every
  expression (and, when store or call rules exist, every store or call
  statement) that a rule changed.

Every call into the Binary Ninja API that might fail on unusual input is
guarded; a failure degrades to "no simplification" for that expression.
"""

from __future__ import annotations

import hashlib
import time
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Sequence, Set, Tuple

import binaryninja

from .core import sugar
from .core.annotate import (
    LEGACY_METADATA_KEY,
    METADATA_KEY,
    Ledger,
    annotation_line,
    has_annotations,
    ledger_is_newer,
    merge_annotations,
    parse_ledger,
    strip_annotations,
)
from .core.canonical import is_comparison
from .core.errors import ExprError, IlRewriteError
from .core.expr import COMPARISON_OPS, BinOp, Call, Const, Expr, Load, Op, Opaque, Phi, Store, UnaryOp, Var, iter_nodes
from .core.limits import (
    MAX_DEPTH,
    MAX_FORWARD_CHAIN,
    MAX_FORWARD_NODES,
    MAX_LOAD_SIZE,
    MAX_NAME_LENGTH,
    MAX_OPAQUE_TAG,
    MAX_OPAQUE_TEXT,
    MAX_WIDTH,
)
from .core.printer import format_expr
from .core.report import Finding, group_by_address
from .core.rewriter import RewriteEngine

__all__ = [
    "Conversion",
    "MlilConverter",
    "HlilConverter",
    "FunctionAnalysis",
    "analyze_function",
    "iter_roots",
    "sub_expressions",
    "statement_kinds",
    "load_ledger",
    "save_ledger",
    "annotate_function",
    "clear_annotations",
    "MlilRewriter",
    "rewrite_mlil",
    "display_text",
    "MAX_FINDINGS_PER_FUNCTION",
    "LIMIT_FINDINGS",
    "LIMIT_NODES",
    "NEWER_LEDGER_MESSAGE",
]

MAX_FINDINGS_PER_FUNCTION = 5000
NEWER_LEDGER_MESSAGE = ("the annotation ledger was written by a newer version of IL Rewrite Rules; update the plugin "
                        "to change or remove its comments")
_MAX_HLIL_NODES = 500_000
#: :attr:`FunctionAnalysis.limit` values: the per-function finding limit, or the HLIL node limit, stopped it.
LIMIT_FINDINGS = "findings"
LIMIT_NODES = "nodes"
#: Seconds between two polls of the cancel flag while one expression is being simplified.
_CANCEL_POLL_SECONDS = 0.05
_IDENTITY_DEPTH = 6

_MLIL = binaryninja.MediumLevelILOperation
_INSTRUCTION = binaryninja.MediumLevelILInstruction
_HLIL = getattr(binaryninja, "HighLevelILOperation", None)
_HLIL_INSTRUCTION = getattr(binaryninja, "HighLevelILInstruction", None)
_IL_INSTRUCTIONS = tuple(item for item in (_INSTRUCTION, _HLIL_INSTRUCTION) if isinstance(item, type))


def _op(name: str) -> Any:
    return getattr(_MLIL, name, None)


def _ops(*names: str) -> frozenset:
    return frozenset(op for op in (_op(name) for name in names) if op is not None)


def _table(pairs: Sequence[Tuple[str, Any]], enum: Any = None) -> Dict[Any, Any]:
    source = _MLIL if enum is None else enum
    table: Dict[Any, Any] = {}
    for name, core in pairs:
        operation = getattr(source, name, None) if source is not None else None
        if operation is not None:
            table[operation] = core
    return table


def _hops(*names: str) -> frozenset:
    if _HLIL is None:  # pragma: no cover - every supported Binary Ninja has HLIL
        return frozenset()
    return frozenset(op for op in (getattr(_HLIL, name, None) for name in names) if op is not None)


# ---------------------------------------------------------------------------
# operation tables
# ---------------------------------------------------------------------------

_BINARY_NAMES = (
    ("ADD", Op.ADD), ("SUB", Op.SUB), ("MUL", Op.MUL),
    ("DIVU", Op.DIVU), ("DIVS", Op.DIVS), ("MODU", Op.MODU), ("MODS", Op.MODS),
    ("AND", Op.AND), ("OR", Op.OR), ("XOR", Op.XOR),
    ("LSL", Op.LSL), ("LSR", Op.LSR), ("ASR", Op.ASR), ("ROL", Op.ROL), ("ROR", Op.ROR),
    ("CMP_E", Op.CMPE), ("CMP_NE", Op.CMPNE),
    ("CMP_SLT", Op.CMPSLT), ("CMP_ULT", Op.CMPULT), ("CMP_SLE", Op.CMPSLE), ("CMP_ULE", Op.CMPULE),
    ("CMP_SGE", Op.CMPSGE), ("CMP_UGE", Op.CMPUGE), ("CMP_SGT", Op.CMPSGT), ("CMP_UGT", Op.CMPUGT),
)
_UNARY_NAMES = (("NEG", Op.NEG), ("NOT", Op.NOT), ("SX", Op.SX), ("ZX", Op.ZX), ("LOW_PART", Op.LOW_PART),
                ("BOOL_TO_INT", Op.BOOL_TO_INT))
_DOUBLE_NAMES = (("MULU_DP", sugar.mulu_dp), ("MULS_DP", sugar.muls_dp), ("DIVU_DP", sugar.divu_dp),
                 ("DIVS_DP", sugar.divs_dp), ("MODU_DP", sugar.modu_dp), ("MODS_DP", sugar.mods_dp))
_CARRY_NAMES = (("ADC", sugar.adc), ("SBB", sugar.sbb), ("RLC", sugar.rlc), ("RRC", sugar.rrc))

BINARY: Dict[Any, Op] = _table([
    ("MLIL_ADD", Op.ADD), ("MLIL_SUB", Op.SUB), ("MLIL_MUL", Op.MUL),
    ("MLIL_DIVU", Op.DIVU), ("MLIL_DIVS", Op.DIVS), ("MLIL_MODU", Op.MODU), ("MLIL_MODS", Op.MODS),
    ("MLIL_AND", Op.AND), ("MLIL_OR", Op.OR), ("MLIL_XOR", Op.XOR),
    ("MLIL_LSL", Op.LSL), ("MLIL_LSR", Op.LSR), ("MLIL_ASR", Op.ASR), ("MLIL_ROL", Op.ROL), ("MLIL_ROR", Op.ROR),
    ("MLIL_CMP_E", Op.CMPE), ("MLIL_CMP_NE", Op.CMPNE),
    ("MLIL_CMP_SLT", Op.CMPSLT), ("MLIL_CMP_ULT", Op.CMPULT), ("MLIL_CMP_SLE", Op.CMPSLE), ("MLIL_CMP_ULE", Op.CMPULE),
    ("MLIL_CMP_SGE", Op.CMPSGE), ("MLIL_CMP_UGE", Op.CMPUGE), ("MLIL_CMP_SGT", Op.CMPSGT), ("MLIL_CMP_UGT", Op.CMPUGT),
])
UNARY: Dict[Any, Op] = _table([
    ("MLIL_NEG", Op.NEG), ("MLIL_NOT", Op.NOT), ("MLIL_SX", Op.SX), ("MLIL_ZX", Op.ZX), ("MLIL_LOW_PART", Op.LOW_PART),
    ("MLIL_BOOL_TO_INT", Op.BOOL_TO_INT),
])
DOUBLE: Dict[Any, Callable[..., Expr]] = _table([
    ("MLIL_MULU_DP", sugar.mulu_dp), ("MLIL_MULS_DP", sugar.muls_dp), ("MLIL_DIVU_DP", sugar.divu_dp),
    ("MLIL_DIVS_DP", sugar.divs_dp), ("MLIL_MODU_DP", sugar.modu_dp), ("MLIL_MODS_DP", sugar.mods_dp),
])
CARRY: Dict[Any, Callable[..., Expr]] = _table([
    ("MLIL_ADC", sugar.adc), ("MLIL_SBB", sugar.sbb), ("MLIL_RLC", sugar.rlc), ("MLIL_RRC", sugar.rrc),
])
EMIT_BINARY: Dict[Op, Any] = {core: operation for operation, core in BINARY.items()}
EMIT_UNARY: Dict[Op, Any] = {core: operation for operation, core in UNARY.items()}
VAR_OPS = _ops("MLIL_VAR")
SSA_VAR_OPS = _ops("MLIL_VAR_SSA", "MLIL_VAR_ALIASED")
FORWARDABLE_OPS = _ops("MLIL_VAR_SSA")
CONST_OPS = _ops("MLIL_CONST", "MLIL_CONST_PTR")
POINTER_OPS = _ops("MLIL_CONST_PTR")
LOAD_OPS = _ops("MLIL_LOAD", "MLIL_LOAD_SSA")
LOAD_STRUCT_OPS = _ops("MLIL_LOAD_STRUCT", "MLIL_LOAD_STRUCT_SSA")
MEMORY_LOAD_OPS = _ops("MLIL_LOAD_SSA", "MLIL_LOAD_STRUCT_SSA")
STORE_OPS = _ops("MLIL_STORE", "MLIL_STORE_SSA")
CALL_OPS = _ops("MLIL_CALL", "MLIL_CALL_SSA", "MLIL_TAILCALL", "MLIL_TAILCALL_SSA")
PHI_OPS = _ops("MLIL_VAR_PHI")
VAR_FIELD_OPS = _ops("MLIL_VAR_FIELD", "MLIL_VAR_SSA_FIELD", "MLIL_VAR_ALIASED_FIELD")
VAR_SPLIT_OPS = _ops("MLIL_VAR_SPLIT", "MLIL_VAR_SPLIT_SSA")
TEST_BIT_OPS = _ops("MLIL_TEST_BIT")
OVERFLOW_OPS = _ops("MLIL_ADD_OVERFLOW")
SET_VAR_SSA_OPS = _ops("MLIL_SET_VAR_SSA")
SET_VAR_OPS = _ops("MLIL_SET_VAR", "MLIL_SET_VAR_SSA")
IF_OPS = _ops("MLIL_IF")
#: Statements the workflow can re-emit when a store or call rule rewrites them.
EMIT_STORE_OPS = _ops("MLIL_STORE")
EMIT_CALL_OPS = _ops("MLIL_CALL")
#: Operations whose results may differ between two evaluations: their opaque
#: nodes never compare equal to each other.
UNIQUE_OPS = _ops(
    "MLIL_UNDEF", "MLIL_UNIMPL", "MLIL_UNIMPL_MEM", "MLIL_BP", "MLIL_TRAP", "MLIL_INTRINSIC", "MLIL_INTRINSIC_SSA",
    "MLIL_MEMORY_INTRINSIC_SSA", "MLIL_SYSCALL", "MLIL_SYSCALL_SSA", "MLIL_SYSCALL_UNTYPED", "MLIL_SYSCALL_UNTYPED_SSA",
    "MLIL_CALL_UNTYPED", "MLIL_CALL_UNTYPED_SSA", "MLIL_TAILCALL_UNTYPED", "MLIL_TAILCALL_UNTYPED_SSA", "MLIL_FREE_VAR_SLOT",
)
#: Operations the workflow rewriter may replace.
VALUE_OPS = (
    frozenset(BINARY) | frozenset(UNARY) | VAR_OPS | SSA_VAR_OPS | CONST_OPS | LOAD_OPS | LOAD_STRUCT_OPS
    | frozenset(DOUBLE) | frozenset(CARRY) | VAR_FIELD_OPS | VAR_SPLIT_OPS | TEST_BIT_OPS | OVERFLOW_OPS
)

H_BINARY: Dict[Any, Op] = _table([(f"HLIL_{name}", core) for name, core in _BINARY_NAMES], _HLIL)
H_UNARY: Dict[Any, Op] = _table([(f"HLIL_{name}", core) for name, core in _UNARY_NAMES], _HLIL)
H_DOUBLE: Dict[Any, Callable[..., Expr]] = _table([(f"HLIL_{name}", fn) for name, fn in _DOUBLE_NAMES], _HLIL)
H_CARRY: Dict[Any, Callable[..., Expr]] = _table([(f"HLIL_{name}", fn) for name, fn in _CARRY_NAMES], _HLIL)
H_VAR_OPS = _hops("HLIL_VAR")
H_SSA_VAR_OPS = _hops("HLIL_VAR_SSA")
H_CONST_OPS = _hops("HLIL_CONST", "HLIL_CONST_PTR")
H_LOAD_OPS = _hops("HLIL_DEREF", "HLIL_DEREF_SSA")
H_CALL_OPS = _hops("HLIL_CALL", "HLIL_CALL_SSA", "HLIL_TAILCALL")
H_SPLIT_OPS = _hops("HLIL_SPLIT")
H_TEST_BIT_OPS = _hops("HLIL_TEST_BIT")
H_OVERFLOW_OPS = _hops("HLIL_ADD_OVERFLOW")
H_UNIQUE_OPS = _hops("HLIL_UNDEF", "HLIL_UNIMPL", "HLIL_UNIMPL_MEM", "HLIL_BP", "HLIL_TRAP", "HLIL_INTRINSIC",
                     "HLIL_INTRINSIC_SSA", "HLIL_SYSCALL", "HLIL_SYSCALL_SSA")
#: Calls and assignments.  HLIL folds them into expressions (``f() - f()``,
#: ``(x = a) + 1``); nested inside an expression, two of these never compare
#: equal, since each evaluation may give a different value.
H_SIDE_EFFECT_OPS = H_CALL_OPS | _hops("HLIL_ASSIGN", "HLIL_ASSIGN_UNPACK", "HLIL_ASSIGN_MEM_SSA",
                                       "HLIL_ASSIGN_UNPACK_MEM_SSA")
#: Memory reads other than plain dereferences (``s.f``, ``p->f``, ``a[i]``);
#: with ``volatileLoads`` on, two of these never compare equal either.
H_FIELD_READ_OPS = _hops("HLIL_STRUCT_FIELD", "HLIL_DEREF_FIELD", "HLIL_DEREF_FIELD_SSA", "HLIL_ARRAY_INDEX",
                         "HLIL_ARRAY_INDEX_SSA")
#: HLIL operations converted as values (everything else is a statement or an opaque leaf).
H_VALUE_OPS = (
    frozenset(H_BINARY) | frozenset(H_UNARY) | frozenset(H_DOUBLE) | frozenset(H_CARRY) | H_VAR_OPS | H_SSA_VAR_OPS
    | H_CONST_OPS | H_LOAD_OPS | H_CALL_OPS | H_SPLIT_OPS | H_TEST_BIT_OPS | H_OVERFLOW_OPS
)
_H_LEAF_ROOTS = H_VAR_OPS | H_SSA_VAR_OPS | H_CONST_OPS

_API_ERRORS = (AttributeError, TypeError, ValueError, IndexError, KeyError, OverflowError, AssertionError, NotImplementedError)


def _printable(text: str, limit: int) -> Tuple[str, bool]:
    cleaned = "".join(char if char.isprintable() else " " for char in text)
    if len(cleaned) > limit:
        return cleaned[: limit - 3] + "...", True
    return cleaned, False


def _is_il(value: Any) -> bool:
    return bool(_IL_INSTRUCTIONS) and isinstance(value, _IL_INSTRUCTIONS)


def sub_expressions(instr: Any) -> List[Any]:
    """The IL expressions among ``instr``'s operands (lists are flattened)."""
    found: List[Any] = []
    try:
        operands = instr.detailed_operands
        for _, operand, _ in operands:
            if _is_il(operand):
                found.append(operand)
            elif isinstance(operand, list):
                found.extend(item for item in operand if _is_il(item))
    except _API_ERRORS:
        return []
    return found


def statement_kinds(engine: Any) -> frozenset:
    """Statement node types (``Store``, ``Call``, ``Phi``) that some rule of ``engine`` matches at its root."""
    kinds = getattr(engine, "root_kinds", frozenset())
    return frozenset(kind for kind in (Store, Call, Phi) if kind in kinds)


def iter_roots(instruction: Any, kinds: frozenset = frozenset()) -> Iterator[Any]:
    """Value expressions of an MLIL statement (its expression operands).

    A store or call statement is yielded whole when ``kinds`` contains
    ``Store`` or ``Call`` (a rule matches such statements), so it is matched
    as one :class:`~.core.expr.Store` or :class:`~.core.expr.Call` tree.
    """
    try:
        operation = instruction.operation
    except _API_ERRORS:
        operation = None
    if (Store in kinds and operation in STORE_OPS) or (Call in kinds and operation in CALL_OPS):
        yield instruction
        return
    yield from sub_expressions(instruction)


class Conversion:
    """Result of converting one IL expression.

    ``origin`` maps core nodes to the IL expressions they came from (the
    workflow copies those unchanged); ``covered``/``deferred`` are the
    expression indexes converted here and the operands of opaque nodes that
    must be analysed separately; ``variables`` maps core variable names to
    Binary Ninja variables (``(variable, version)`` for SSA names);
    ``inlined`` maps the SSA names that were forwarded to their definitions.
    """

    __slots__ = ("expr", "origin", "covered", "deferred", "variables", "inlined", "pointer", "chain")

    def __init__(self) -> None:
        self.expr: Expr = Opaque("?")
        self.origin: Dict[Expr, Any] = {}
        self.covered: List[int] = []
        self.deferred: List[Any] = []
        self.variables: Dict[str, Any] = {}
        self.inlined: Dict[str, Expr] = {}
        self.pointer = False
        self.chain = 0


class _NotModeled(Exception):
    """The operation's sizes do not fit the expansion the core uses; keep it opaque."""


class _Forwarder:
    """Decides which SSA variables of one use site may be replaced by their definitions.

    A variable is forwarded when it has exactly one definition, a plain
    ``MLIL_SET_VAR_SSA``, and exactly one use; when its definition is small,
    calls nothing with side effects, and reads memory only in the state the
    use site sees (same SSA memory version).
    """

    def __init__(self, ssa_function: Any, memory_version: Optional[int]) -> None:
        self.ssa_function = ssa_function
        self.memory_version = memory_version

    def definition(self, ssa_var: Any) -> Optional[Any]:
        try:
            definition = self.ssa_function.get_ssa_var_definition(ssa_var)
            if definition is None or definition.operation not in SET_VAR_SSA_OPS:
                return None
            uses = self.ssa_function.get_ssa_var_uses(ssa_var)
            if len(uses) != 1:
                return None
            source = definition.src
        except Exception:  # noqa: BLE001 - SSA information is optional
            return None
        return source if self._acceptable(source) else None

    def _acceptable(self, source: Any) -> bool:
        stack = [source]
        count = 0
        while stack:
            node = stack.pop()
            count += 1
            if count > MAX_FORWARD_NODES:
                return False
            try:
                operation = node.operation
                if operation in UNIQUE_OPS or operation in CALL_OPS:
                    return False
                if operation in MEMORY_LOAD_OPS and (self.memory_version is None or node.src_memory != self.memory_version):
                    return False
            except _API_ERRORS:
                return False
            stack.extend(sub_expressions(node))
        return True


def _little_endian(func: Any) -> Optional[bool]:
    """Whether ``func``'s architecture is little-endian (``None`` when unknown)."""
    try:
        name = getattr(func.arch.endianness, "name", None)
    except Exception:  # noqa: BLE001
        return None
    if name == "LittleEndian":
        return True
    if name == "BigEndian":
        return False
    return None


def _var_width(var: Any) -> int:
    try:
        width = var.type.width
    except Exception:  # noqa: BLE001 - untyped variable
        return 0
    if isinstance(width, bool) or not isinstance(width, int) or not 0 < width * 8 <= MAX_WIDTH:
        return 0
    return width * 8


class _Converter:
    """Shared machinery of the MLIL and HLIL converters.

    One converter is used per function so variable names stay consistent:
    two distinct variables that share a display name get distinct core names
    (``x`` and ``x~2``), so a repeated wildcard never confuses them.
    """

    UNIQUE: frozenset = frozenset()

    def __init__(self, volatile_loads: bool = False, little_endian: Optional[bool] = None,
                 forwarder: Optional[_Forwarder] = None) -> None:
        self.volatile_loads = bool(volatile_loads)
        self.little_endian = little_endian
        self.forwarder = forwarder
        self._names: Dict[Any, str] = {}
        self._owners: Dict[str, Any] = {}

    # -- public -------------------------------------------------------------------

    def convert(self, instr: Any) -> Conversion:
        conversion = Conversion()
        try:
            conversion.expr = self._convert(instr, 1, conversion)
        except RecursionError:  # pragma: no cover - depth is capped well below the limit
            conversion = Conversion()
            conversion.expr = self._opaque(instr, conversion, unique=True, defer_children=True)
        return conversion

    # -- helpers ------------------------------------------------------------------

    @staticmethod
    def _width(instr: Any) -> int:
        try:
            size = instr.size
        except _API_ERRORS:
            return 0
        if isinstance(size, bool) or not isinstance(size, int) or not 0 < size * 8 <= MAX_WIDTH:
            return 0
        return size * 8

    @staticmethod
    def _bytes(instr: Any) -> int:
        try:
            size = instr.size
        except _API_ERRORS:
            return 0
        if isinstance(size, bool) or not isinstance(size, int) or not 0 <= size <= MAX_LOAD_SIZE:
            return 0
        return size

    @staticmethod
    def _index(instr: Any) -> Optional[int]:
        try:
            index = instr.expr_index
        except _API_ERRORS:
            return None
        return index if isinstance(index, int) and not isinstance(index, bool) else None

    def _display(self, key: Any, name: str) -> str:
        known = self._names.get(key)
        if known is not None:
            return known
        candidate = name
        counter = 2
        while candidate in self._owners and self._owners[candidate] != key:
            candidate = f"{name}~{counter}"
            counter += 1
        self._names[key] = candidate
        self._owners[candidate] = key
        return candidate

    @staticmethod
    def _raw_name(var: Any) -> str:
        raw = getattr(var, "name", None)
        if not isinstance(raw, str) or not raw:
            raw = str(var) or "var"
        return raw

    def var_name(self, var: Any) -> str:
        raw = self._raw_name(var)
        name, _ = _printable(raw, MAX_NAME_LENGTH - 24)
        identifier = getattr(var, "identifier", None)
        key = ("id", identifier) if isinstance(identifier, int) else ("name", raw)
        return self._display(key, name.strip() or "var")

    def ssa_name(self, ssa: Any) -> str:
        base = self.var_name(ssa.var)
        version = ssa.version
        if isinstance(version, bool) or not isinstance(version, int) or version < 0:
            raise ValueError("bad SSA version")
        return f"{base}#{version}"

    def _variable(self, var: Any, width: int, conversion: Conversion) -> Var:
        name = self.var_name(var)
        conversion.variables.setdefault(name, var)
        return Var(name, width)

    def _ssa_variable(self, ssa: Any, width: int, conversion: Conversion) -> Var:
        name = self.ssa_name(ssa)
        conversion.variables.setdefault(name, (ssa.var, ssa.version))
        return Var(name, width)

    def _identity(self, instr: Any, depth: int = 0) -> Tuple[str, str]:
        """Two serialisations of ``instr``: with display names and with the converter's distinct names."""
        try:
            operation = str(instr.operation.name)
            plain = [operation, str(self._bytes(instr))]
            distinct = list(plain)
            for _, value, _ in instr.detailed_operands:
                a, b = self._operand_identity(value, depth)
                plain.append(a)
                distinct.append(b)
        except Exception:  # noqa: BLE001 - identity is best effort
            return "?", "?"
        return "(" + " ".join(plain) + ")", "(" + " ".join(distinct) + ")"

    def _operand_identity(self, value: Any, depth: int) -> Tuple[str, str]:
        if _is_il(value):
            return self._identity(value, depth + 1) if depth < _IDENTITY_DEPTH else ("...", "...")
        if isinstance(value, binaryninja.SSAVariable):
            return f"{self._raw_name(value.var)}#{value.version}", self.ssa_name(value)
        if isinstance(value, binaryninja.Variable):
            return self._raw_name(value), self.var_name(value)
        if isinstance(value, list):
            items = [self._operand_identity(item, depth) for item in value[:64]]
            return "[" + ",".join(a for a, _ in items) + "]", "[" + ",".join(b for _, b in items) + "]"
        text = str(value)[:64]
        return text, text

    def _opaque(
        self,
        instr: Any,
        conversion: Conversion,
        unique: bool = False,
        defer_children: bool = False,
        defer_self: bool = False,
    ) -> Expr:
        try:
            text = str(instr)
        except Exception:  # noqa: BLE001 - rendering is best effort
            text = ""
        text, truncated = _printable(text, MAX_OPAQUE_TEXT)
        if not text.strip():
            text = "?"
            truncated = True
        try:
            tag = str(instr.operation.name)
        except _API_ERRORS:
            tag = "unknown"
        index = self._index(instr)
        if unique or truncated or defer_self:
            tag = f"{tag}@{index}"
        else:
            plain, distinct = self._identity(instr)
            if plain != distinct:
                # Display text alone would confuse distinct variables that share a name.
                tag = f"{tag}#{hashlib.sha256(distinct.encode('utf-8', 'replace')).hexdigest()[:16]}"
        tag, _ = _printable(tag, MAX_OPAQUE_TAG)
        node = Opaque(text, self._width(instr), tag)
        if defer_self:
            conversion.deferred.append(instr)
        elif defer_children:
            conversion.deferred.extend(sub_expressions(instr))
        elif index is not None:
            conversion.covered.append(index)
        return node

    def _convert(self, instr: Any, depth: int, conversion: Conversion) -> Expr:
        if depth >= MAX_DEPTH:
            node = self._opaque(instr, conversion, defer_self=True)
            conversion.origin.setdefault(node, instr)
            return node
        covered_mark = len(conversion.covered)
        deferred_mark = len(conversion.deferred)
        try:
            node = self._build(instr, depth, conversion)
        except _NotModeled:
            # Sizes that do not fit the expansion: an ordinary opaque leaf (equal to itself, operands analysed).
            del conversion.covered[covered_mark:]
            del conversion.deferred[deferred_mark:]
            try:
                unique = instr.operation in self.UNIQUE
            except _API_ERRORS:  # pragma: no cover - _build read the operation already
                unique = True
            node = self._opaque(instr, conversion, unique=unique, defer_children=bool(sub_expressions(instr)))
        except _API_ERRORS + (ExprError,):
            del conversion.covered[covered_mark:]
            del conversion.deferred[deferred_mark:]
            node = self._opaque(instr, conversion, unique=True, defer_children=True)
        conversion.origin.setdefault(node, instr)
        return node

    def _finish(self, instr: Any, node: Expr, conversion: Conversion) -> Expr:
        index = self._index(instr)
        if index is not None:
            conversion.covered.append(index)
        return node

    def _binary(self, core: Op, instr: Any, depth: int, conversion: Conversion) -> Expr:
        left = self._convert(instr.left, depth + 1, conversion)
        right = self._convert(instr.right, depth + 1, conversion)
        width = self._width(instr)
        if core in COMPARISON_OPS:
            width = left.width or right.width or width
        return BinOp(core, left, right, width)

    def _double(self, function: Callable[..., Expr], instr: Any, depth: int, conversion: Conversion) -> Expr:
        left = self._convert(instr.left, depth + 1, conversion)
        right = self._convert(instr.right, depth + 1, conversion)
        width = self._width(instr)
        if function in (sugar.mulu_dp, sugar.muls_dp):
            if not width or left.width * 2 != width or right.width * 2 != width:
                raise _NotModeled()
        elif not width or left.width != 2 * width or right.width != width:
            raise _NotModeled()
        return function(left, right, width)

    def _carry(self, function: Callable[..., Expr], instr: Any, depth: int, conversion: Conversion) -> Expr:
        left = self._convert(instr.left, depth + 1, conversion)
        right = self._convert(instr.right, depth + 1, conversion)
        carry = self._convert(instr.carry, depth + 1, conversion)
        width = self._width(instr)
        if not width or left.width != width:
            raise _NotModeled()
        return function(left, right, carry, width)

    def _test_bit(self, instr: Any, depth: int, conversion: Conversion) -> Expr:
        left = self._convert(instr.left, depth + 1, conversion)
        right = self._convert(instr.right, depth + 1, conversion)
        if not left.width:
            raise _NotModeled()
        return sugar.test_bit(left, right, left.width)

    def _overflow(self, instr: Any, depth: int, conversion: Conversion) -> Expr:
        left = self._convert(instr.left, depth + 1, conversion)
        right = self._convert(instr.right, depth + 1, conversion)
        width = left.width or right.width
        if not width or (right.width and right.width != width):
            raise _NotModeled()
        return sugar.add_overflow(left, right, width)

    def _constant(self, instr: Any, pointer: bool, conversion: Conversion) -> Expr:
        value = instr.constant
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError("non-integer constant")
        if pointer:
            conversion.pointer = True
        return Const(value, self._width(instr))

    def _build(self, instr: Any, depth: int, conversion: Conversion) -> Expr:  # pragma: no cover - abstract
        raise NotImplementedError


class MlilConverter(_Converter):
    """MLIL (and MLIL SSA) to core expressions."""

    UNIQUE = UNIQUE_OPS

    def _build(self, instr: Any, depth: int, conversion: Conversion) -> Expr:
        operation = instr.operation
        width = self._width(instr)
        if operation in VAR_OPS:
            node: Expr = self._variable(instr.src, width, conversion)
        elif operation in SSA_VAR_OPS:
            if operation in FORWARDABLE_OPS and self.forwarder is not None and conversion.chain < MAX_FORWARD_CHAIN:
                forwarded = self._forward(instr, depth, conversion)
                if forwarded is not None:
                    return forwarded
            node = self._ssa_variable(instr.src, width, conversion)
        elif operation in CONST_OPS:
            node = self._constant(instr, operation in POINTER_OPS, conversion)
        elif operation in BINARY:
            node = self._binary(BINARY[operation], instr, depth, conversion)
        elif operation in UNARY:
            node = UnaryOp(UNARY[operation], self._convert(instr.src, depth + 1, conversion), width)
        elif operation in LOAD_OPS:
            if self.volatile_loads:
                return self._opaque(instr, conversion, unique=True, defer_children=True)
            node = Load(self._convert(instr.src, depth + 1, conversion), self._bytes(instr))
        elif operation in LOAD_STRUCT_OPS:
            if self.volatile_loads:
                return self._opaque(instr, conversion, unique=True, defer_children=True)
            base = self._convert(instr.src, depth + 1, conversion)
            offset = instr.offset
            if isinstance(offset, bool) or not isinstance(offset, int):
                raise TypeError("non-integer offset")
            address = BinOp(Op.ADD, base, Const(offset, base.width), base.width) if offset else base
            node = Load(address, self._bytes(instr))
        elif operation in STORE_OPS:
            addr = self._convert(instr.dest, depth + 1, conversion)
            node = Store(addr, self._convert(instr.src, depth + 1, conversion), self._bytes(instr))
        elif operation in CALL_OPS:
            target = self._convert(instr.dest, depth + 1, conversion)
            node = Call(target, [self._convert(param, depth + 1, conversion) for param in instr.params])
        elif operation in PHI_OPS:
            node = Phi([self._ssa_variable(source, _var_width(source.var), conversion) for source in instr.src])
        elif operation in DOUBLE:
            node = self._double(DOUBLE[operation], instr, depth, conversion)
        elif operation in CARRY:
            node = self._carry(CARRY[operation], instr, depth, conversion)
        elif operation in TEST_BIT_OPS:
            node = self._test_bit(instr, depth, conversion)
        elif operation in OVERFLOW_OPS:
            node = self._overflow(instr, depth, conversion)
        elif operation in VAR_FIELD_OPS:
            node = self._field(instr, width, conversion)
        elif operation in VAR_SPLIT_OPS:
            node = self._split(instr, width, conversion)
        else:
            return self._opaque(instr, conversion, unique=operation in UNIQUE_OPS, defer_children=bool(sub_expressions(instr)))
        return self._finish(instr, node, conversion)

    def _forward(self, instr: Any, depth: int, conversion: Conversion) -> Optional[Expr]:
        ssa = instr.src
        definition = self.forwarder.definition(ssa) if self.forwarder is not None else None
        if definition is None:
            return None
        conversion.chain += 1
        try:
            inner = self._convert(definition, depth + 1, conversion)
        finally:
            conversion.chain -= 1
        width = self._width(instr)
        if isinstance(inner, Opaque) or (inner.width and width and inner.width != width and not is_comparison(inner)):
            return None
        conversion.inlined[self.ssa_name(ssa)] = inner
        return inner

    def _field(self, instr: Any, width: int, conversion: Conversion) -> Expr:
        if self.little_endian is not True or not width:
            raise _NotModeled()
        source = instr.src
        offset = instr.offset
        if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
            raise _NotModeled()
        var = source.var if isinstance(source, binaryninja.SSAVariable) else source
        full = _var_width(var)
        if not full or offset * 8 + width > full:
            raise _NotModeled()
        if isinstance(source, binaryninja.SSAVariable):
            value = self._ssa_variable(source, full, conversion)
        else:
            value = self._variable(source, full, conversion)
        return sugar.field(value, offset, width)

    def _split(self, instr: Any, width: int, conversion: Conversion) -> Expr:
        high, low = instr.high, instr.low
        parts = []
        for part in (high, low):
            var = part.var if isinstance(part, binaryninja.SSAVariable) else part
            part_width = _var_width(var)
            if not part_width:
                raise _NotModeled()
            convert = self._ssa_variable if isinstance(part, binaryninja.SSAVariable) else self._variable
            parts.append(convert(part, part_width, conversion))
        if parts[0].width != parts[1].width or parts[0].width * 2 != width:
            raise _NotModeled()
        return sugar.split(parts[0], parts[1], width)


class HlilConverter(_Converter):
    """HLIL to core expressions (for reports; HLIL is never rewritten)."""

    UNIQUE = H_UNIQUE_OPS

    def is_value(self, instr: Any) -> bool:
        try:
            return instr.operation in H_VALUE_OPS
        except _API_ERRORS:
            return False

    def _build(self, instr: Any, depth: int, conversion: Conversion) -> Expr:
        operation = instr.operation
        width = self._width(instr)
        if depth > 1 and operation in H_SIDE_EFFECT_OPS:
            # A root call stays a Call (call rules see it); a nested one is a unique leaf whose operands are
            # analysed as roots of their own.
            return self._opaque(instr, conversion, unique=True, defer_children=True)
        if operation in H_VAR_OPS:
            node: Expr = self._variable(instr.var, width, conversion)
        elif operation in H_SSA_VAR_OPS:
            node = self._ssa_variable(instr.var, width, conversion)
        elif operation in H_CONST_OPS:
            node = self._constant(instr, False, conversion)
        elif operation in H_BINARY:
            node = self._binary(H_BINARY[operation], instr, depth, conversion)
        elif operation in H_UNARY:
            node = UnaryOp(H_UNARY[operation], self._convert(instr.src, depth + 1, conversion), width)
        elif operation in H_LOAD_OPS:
            if self.volatile_loads:
                return self._opaque(instr, conversion, unique=True, defer_children=True)
            node = Load(self._convert(instr.src, depth + 1, conversion), self._bytes(instr))
        elif operation in H_CALL_OPS:
            target = self._convert(instr.dest, depth + 1, conversion)
            node = Call(target, [self._convert(param, depth + 1, conversion) for param in instr.params])
        elif operation in H_DOUBLE:
            node = self._double(H_DOUBLE[operation], instr, depth, conversion)
        elif operation in H_CARRY:
            node = self._carry(H_CARRY[operation], instr, depth, conversion)
        elif operation in H_TEST_BIT_OPS:
            node = self._test_bit(instr, depth, conversion)
        elif operation in H_OVERFLOW_OPS:
            node = self._overflow(instr, depth, conversion)
        elif operation in H_SPLIT_OPS:
            high = self._convert(instr.high, depth + 1, conversion)
            low = self._convert(instr.low, depth + 1, conversion)
            if not width or high.width != low.width or high.width * 2 != width:
                raise _NotModeled()
            node = sugar.split(high, low, width)
        elif operation in H_FIELD_READ_OPS and self.volatile_loads:
            return self._opaque(instr, conversion, unique=True, defer_children=True)
        else:
            return self._opaque(instr, conversion, unique=operation in H_UNIQUE_OPS,
                                defer_children=bool(sub_expressions(instr)))
        return self._finish(instr, node, conversion)


# ---------------------------------------------------------------------------
# display
# ---------------------------------------------------------------------------


def _rename(expr: Expr, names: Mapping[str, str]) -> Expr:
    if isinstance(expr, Var):
        new = names.get(expr.name)
        return expr if new is None else Var(new, expr.width)
    children = expr.children()
    if not children:
        return expr
    rebuilt = [_rename(child, names) for child in children]
    if all(a is b for a, b in zip(rebuilt, children)):
        return expr
    return expr.with_children(rebuilt)


def display_text(*exprs: Expr, keep: Set[str] = frozenset()) -> Tuple[str, ...]:  # type: ignore[assignment]
    """Display text of ``exprs``, with SSA versions dropped where every variable has a single version.

    Names in ``keep`` (SSA names whose variable holds another version where
    the expression is used) always keep their version.
    """
    versions: Dict[str, Set[str]] = {}
    names: Set[str] = set()
    for expr in exprs:
        for node in iter_nodes(expr):
            if isinstance(node, Var):
                names.add(node.name)
                base, mark, version = node.name.rpartition("#")
                if mark and base and version.isdigit():
                    versions.setdefault(base, set()).add(node.name)
    renames = {}
    for base, full in versions.items():
        if len(full) == 1 and base not in names and not full & keep:
            renames[next(iter(full))] = base
    results = []
    for expr in exprs:
        try:
            results.append(format_expr(_rename(expr, renames) if renames else expr))
        except ExprError:  # pragma: no cover - renaming never changes node counts
            results.append(format_expr(expr))
    return tuple(results)


def _substitute(expr: Expr, table: Mapping[str, Expr]) -> Expr:
    if isinstance(expr, Var) and expr.name in table:
        return table[expr.name]
    children = expr.children()
    if not children:
        return expr
    rebuilt = [_substitute(child, table) for child in children]
    if all(a is b for a, b in zip(rebuilt, children)):
        return expr
    return expr.with_children(rebuilt)


# ---------------------------------------------------------------------------
# analysis
# ---------------------------------------------------------------------------


class FunctionAnalysis:
    __slots__ = ("function", "findings", "expressions", "errors", "budget_exhausted", "truncated", "no_il",
                 "cancelled", "forwarded", "limit")

    def __init__(self, function: Any) -> None:
        self.function = function
        self.findings: List[Finding] = []
        self.expressions = 0
        self.errors = 0
        self.budget_exhausted = 0
        self.truncated = False
        self.no_il = False
        self.cancelled = False
        self.forwarded = 0
        #: Why ``truncated`` is set: :data:`LIMIT_FINDINGS` or :data:`LIMIT_NODES` (empty when it is not).
        self.limit = ""


def function_name(func: Any) -> str:
    try:
        name = func.name
    except _API_ERRORS:
        name = None
    return name if isinstance(name, str) and name else "<unnamed>"


def function_start(func: Any) -> int:
    try:
        start = func.start
    except _API_ERRORS:
        return 0
    return start if isinstance(start, int) and not isinstance(start, bool) else 0


def _address(instr: Any, fallback: int) -> int:
    try:
        address = instr.address
    except _API_ERRORS:
        return fallback
    return address if isinstance(address, int) and not isinstance(address, bool) and address >= 0 else fallback


def _function_mlil(func: Any) -> Any:
    try:
        return func.mlil
    except Exception:  # noqa: BLE001 - analysis may be unavailable for this function
        return None


def _function_hlil(func: Any) -> Any:
    try:
        return func.hlil
    except Exception:  # noqa: BLE001
        return None


class _Analyzer:
    """One function's analysis (shared by the MLIL and HLIL paths)."""

    def __init__(self, func: Any, engine: Any, max_iterations: int, volatile_loads: bool, max_findings: int,
                 cancelled: Optional[Callable[[], bool]], forward: bool) -> None:
        self.analysis = FunctionAnalysis(func)
        self.engine = engine
        self.max_iterations = max_iterations
        self.volatile_loads = volatile_loads
        self.max_findings = max_findings
        self.cancelled = cancelled
        self.forward = forward
        self.name = function_name(func)
        self.start = function_start(func)
        self.little_endian = _little_endian(func)
        self.kinds = statement_kinds(engine)
        self._next_poll = 0.0

    def stop(self) -> bool:
        if self.cancelled is not None and self.cancelled():
            self.analysis.cancelled = True
            return True
        return False

    def _stop_during_simplify(self) -> bool:
        """:meth:`stop`, asked at most every :data:`_CANCEL_POLL_SECONDS` (the engine polls before every match)."""
        now = time.monotonic()
        if now < self._next_poll:
            return False
        self._next_poll = now + _CANCEL_POLL_SECONDS
        return self.stop()

    def simplify(self, expr: Expr) -> Optional[Any]:
        try:
            if self.cancelled is None:
                result = self.engine.simplify(expr, self.max_iterations)
            else:  # Cancel also interrupts one long simplification (many rules, a large expression)
                self._next_poll = time.monotonic() + _CANCEL_POLL_SECONDS
                result = self.engine.simplify(expr, self.max_iterations, should_stop=self._stop_during_simplify)
        except IlRewriteError:
            self.analysis.errors += 1
            return None
        self.analysis.budget_exhausted += getattr(result, "match_budget_exhausted", 0)
        return result

    def add(self, finding: Finding) -> bool:
        """Record ``finding``; ``False`` when the per-function limit is reached."""
        self.analysis.findings.append(finding)
        if finding.forwarded:
            self.analysis.forwarded += 1
        if len(self.analysis.findings) >= self.max_findings:
            self.analysis.truncated = True
            self.analysis.limit = LIMIT_FINDINGS
            return False
        return True

    def finding(self, address: int, before: Expr, result: Any, forwarded: bool = False,
                keep: Set[str] = frozenset()) -> Finding:  # type: ignore[assignment]
        before_text, after_text = display_text(before, result.expr, keep=keep)
        return Finding(self.name, self.start, address, before_text, after_text, result.rules_applied,
                       before.node_count, result.expr.node_count, forwarded)

    def run_roots(self, converter: _Converter, roots: List[Any], fallback: int, statement: Any) -> bool:
        queue = list(roots)
        while queue:
            root = queue.pop(0)
            conversion = converter.convert(root)
            queue.extend(conversion.deferred)
            self.analysis.expressions += 1
            result = self.simplify(conversion.expr)
            if result is None:
                continue
            found = None
            if result.changed:
                found = self.finding(_address(root, fallback), conversion.expr, result)
            if self.forward and statement is not None and not isinstance(conversion.expr, (Store, Call)):
                better = self.forwarded(root, statement, result, fallback)
                if better is not None:
                    found = better
            if found is not None and not self.add(found):
                return False
        return True

    def forwarded(self, root: Any, statement: Any, plain: Any, fallback: int) -> Optional[Finding]:
        try:
            ssa_root = root.ssa_form
            ssa_function = ssa_root.function
            memory = statement.ssa_memory_version
        except Exception:  # noqa: BLE001 - no SSA form for this expression
            return None
        if not isinstance(memory, int) or isinstance(memory, bool):
            memory = None
        converter = MlilConverter(self.volatile_loads, self.little_endian, _Forwarder(ssa_function, memory))
        conversion = converter.convert(ssa_root)
        if not conversion.inlined:
            return None
        result = self.simplify(conversion.expr)
        if result is None or not result.changed:
            return None
        if result.expr.node_count >= _local_size(self.engine, self.max_iterations, self.volatile_loads,
                                                 self.little_endian, ssa_root, conversion, plain):
            return None
        return self.finding(_address(root, fallback), conversion.expr, result, True, _stale(conversion, statement))


def _stale(conversion: Conversion, use: Any) -> Set[str]:
    """SSA names in ``conversion`` whose variable holds a different version at ``use``."""
    stale: Set[str] = set()
    for name, target in conversion.variables.items():
        if isinstance(target, tuple) and len(target) == 2:
            try:
                if use.get_ssa_var_version(target[0]) != target[1]:
                    stale.add(name)
            except Exception:  # noqa: BLE001 - no SSA information: keep the version visible
                stale.add(name)
    return stale


def _local_size(engine: Any, max_iterations: int, volatile_loads: bool, little_endian: Optional[bool], ssa_root: Any,
                conversion: Conversion, plain: Any) -> int:
    """Size of the best result obtainable statement by statement (no cross-statement matching)."""
    try:
        base = MlilConverter(volatile_loads, little_endian).convert(ssa_root)
        simplified = engine.simplify(base.expr, max_iterations).expr
        table = {name: engine.simplify(tree, max_iterations).expr for name, tree in conversion.inlined.items()}
        local = _substitute(simplified, table)
    except (IlRewriteError, RecursionError):
        return 1 << 30
    return min(local.node_count, plain.expr.node_count + sum(tree.node_count for tree in table.values()))


def analyze_function(
    func: Any,
    engine: RewriteEngine,
    max_iterations: int = 100,
    volatile_loads: bool = False,
    max_findings: int = MAX_FINDINGS_PER_FUNCTION,
    cancelled: Optional[Callable[[], bool]] = None,
    forward: bool = False,
    level: str = "mlil",
) -> FunctionAnalysis:
    """Simplify every value expression of ``func``'s MLIL (or HLIL); nothing is modified."""
    analyzer = _Analyzer(func, engine, max_iterations, volatile_loads, max_findings, cancelled, forward)
    if level == "hlil":
        _analyze_hlil(analyzer, func)
        return analyzer.analysis
    analysis = analyzer.analysis
    mlil = _function_mlil(func)
    if mlil is None:
        analysis.no_il = True
        return analysis
    converter = MlilConverter(volatile_loads, analyzer.little_endian)
    try:
        instructions = list(mlil.instructions)
    except Exception:  # noqa: BLE001
        analysis.no_il = True
        return analysis
    for instruction in instructions:
        if analyzer.stop():
            return analysis
        fallback = _address(instruction, analyzer.start)
        roots = list(iter_roots(instruction, analyzer.kinds))
        if not analyzer.run_roots(converter, roots, fallback, instruction):
            return analysis
    if Phi in analyzer.kinds:
        _analyze_phis(analyzer, mlil)
    return analysis


def _analyze_phis(analyzer: _Analyzer, mlil: Any) -> None:
    try:
        ssa = mlil.ssa_form
        instructions = list(ssa.instructions) if ssa is not None else []
    except Exception:  # noqa: BLE001
        return
    converter = MlilConverter(analyzer.volatile_loads, analyzer.little_endian)
    for instruction in instructions:
        try:
            if instruction.operation not in PHI_OPS:
                continue
        except _API_ERRORS:
            continue
        if analyzer.stop():
            return
        if not analyzer.run_roots(converter, [instruction], _address(instruction, analyzer.start), None):
            return


def _analyze_hlil(analyzer: _Analyzer, func: Any) -> None:
    analysis = analyzer.analysis
    hlil = _function_hlil(func)
    try:
        root = hlil.root if hlil is not None else None
    except Exception:  # noqa: BLE001
        root = None
    if root is None:
        analysis.no_il = True
        return
    converter = HlilConverter(analyzer.volatile_loads, analyzer.little_endian)
    stack = [root]
    seen: Set[int] = set()
    visited = 0
    while stack:
        node = stack.pop()
        visited += 1
        if visited > _MAX_HLIL_NODES:
            analysis.truncated = True  # the rest of the function was not analysed
            analysis.limit = LIMIT_NODES
            return
        if analyzer.stop():
            return
        index = _Converter._index(node)
        if index is not None:
            if index in seen:
                continue
            seen.add(index)
        if converter.is_value(node):
            try:
                if node.operation in _H_LEAF_ROOTS:
                    continue
            except _API_ERRORS:
                continue
            if not analyzer.run_roots(converter, [node], _address(node, analyzer.start), None):
                return
            continue
        stack.extend(reversed(sub_expressions(node)))


# ---------------------------------------------------------------------------
# annotations
# ---------------------------------------------------------------------------


def _query_metadata(bv: Any, key: str) -> Tuple[bool, Any]:
    """``(found, value)`` for one view metadata key; unreadable metadata counts as absent."""
    try:
        return True, bv.query_metadata(key)
    except KeyError:
        return False, None
    except Exception:  # noqa: BLE001 - unreadable metadata is treated as absent
        return False, None


def load_ledger(bv: Any) -> Ledger:
    """The view's annotation ledger; a read-only empty one when a newer plugin version wrote it.

    The ledger that earlier releases stored under ``LEGACY_METADATA_KEY`` is
    merged in, so the comments they wrote can still be replaced and removed;
    :func:`save_ledger` then keeps everything under ``METADATA_KEY`` alone.
    Missing, corrupt or partly malformed values are tolerated.
    """
    values = [value for found, value in (_query_metadata(bv, METADATA_KEY), _query_metadata(bv, LEGACY_METADATA_KEY))
              if found]
    if any(ledger_is_newer(value) for value in values):
        binaryninja.log_warn(f"IL Rewrite Rules: {NEWER_LEDGER_MESSAGE}")
        return Ledger(read_only=True)
    ledger = Ledger()
    dropped = 0
    for value in values:
        part, lost = parse_ledger(value)
        dropped += lost
        for function, address in part.sites():
            if not ledger.add(function, address):
                dropped += 1
    if dropped:
        binaryninja.log_warn(f"IL Rewrite Rules: ignored {dropped} malformed annotation record(s)")
    return ledger


def _remove_metadata(bv: Any, key: str) -> None:
    if not _query_metadata(bv, key)[0]:
        return
    try:
        bv.remove_metadata(key)
    except KeyError:
        pass


def save_ledger(bv: Any, ledger: Ledger) -> None:
    """Store ``ledger`` (or remove the metadata when it is empty); a read-only ledger is never written.

    The ledger of earlier releases is removed only after the merged ledger was
    stored under the current key, so a failed write loses nothing.
    """
    if ledger.read_only:
        return
    if len(ledger):
        bv.store_metadata(METADATA_KEY, ledger.to_metadata())
    else:
        _remove_metadata(bv, METADATA_KEY)
    _remove_metadata(bv, LEGACY_METADATA_KEY)


def _strip_at(func: Any, address: int) -> bool:
    current = func.get_comment_at(address)
    if not has_annotations(current):
        return False
    func.set_comment_at(address, strip_annotations(current))
    return True


def _rules_label(finding: Finding) -> Tuple[str, ...]:
    if finding.forwarded:
        return tuple(finding.rules) + ("through temporaries",)
    return tuple(finding.rules)


def annotate_function(func: Any, findings: Sequence[Finding], ledger: Ledger) -> int:
    """Replace ``func``'s annotations with ones for ``findings``; returns the number of annotated addresses."""
    start = function_start(func)
    grouped: Dict[int, List[Finding]] = {}
    for (_, address), items in group_by_address(findings).items():
        grouped.setdefault(address, []).extend(items)
    for address in ledger.remove_function(start):
        if address not in grouped:
            _strip_at(func, address)
    for address, items in grouped.items():
        lines = [annotation_line(item.before, item.after, _rules_label(item)) for item in items]
        func.set_comment_at(address, merge_annotations(func.get_comment_at(address), lines))
        ledger.add(start, address)
    return len(grouped)


def clear_annotations(bv: Any, cancelled: Optional[Callable[[], bool]] = None,
                      progress: Optional[Callable[[int, int], None]] = None) -> int:
    """Remove every annotation recorded in the ledger; returns how many comments changed.

    ``cancelled`` is polled once per function: a cancelled run stops there and
    keeps the sites it did not reach in the ledger, so a later run removes
    them.  ``progress(done, total)`` is called for every function.  A ledger
    written by a newer version of the plugin is left alone (0 is returned).
    """
    ledger = load_ledger(bv)
    if ledger.read_only:
        return 0
    functions = ledger.functions()
    remaining = Ledger()
    removed = 0
    for index, start in enumerate(functions):
        if cancelled is not None and cancelled():
            for rest in functions[index:]:
                for address in ledger.addresses(rest):
                    remaining.add(rest, address)
            break
        if progress is not None:
            progress(index + 1, len(functions))
        func = bv.get_function_at(start)
        if func is None:
            continue
        for address in ledger.addresses(start):
            if _strip_at(func, address):
                removed += 1
    save_ledger(bv, remaining)
    return removed


# ---------------------------------------------------------------------------
# workflow rewriting
# ---------------------------------------------------------------------------


class _CannotEmit(Exception):
    pass


def _emit_size(width: int, root_size: int) -> int:
    if width == 0:
        if root_size <= 0:
            raise _CannotEmit("unknown size")
        return root_size
    if width % 8:
        raise _CannotEmit("width is not a whole number of bytes")
    return width // 8


class _Emission:
    """Everything needed to emit one rewritten expression."""

    __slots__ = ("expr", "origin", "variables", "root_size", "pointer", "ssa", "use", "log_before", "rules", "statement")

    def __init__(self, expr: Expr, origin: Mapping[Expr, Any], variables: Mapping[str, Any], root_size: int,
                 pointer: bool, ssa: bool, use: Any, log_before: str, rules: Tuple[str, ...], statement: Any) -> None:
        self.expr = expr
        self.origin = origin
        self.variables = variables
        self.root_size = root_size
        self.pointer = pointer
        self.ssa = ssa
        self.use = use
        self.log_before = log_before
        self.rules = rules
        self.statement = statement


class MlilRewriter:
    """Expression handler for ``MediumLevelILFunction.translate``.

    For every value expression, the engine is run on its core form; when the
    result differs and can be expressed in MLIL (constants, supported
    operations, loads, reads of the variables it already read and copies of
    original sub-expressions), the simplified expression is emitted instead
    of a copy.  With ``forward=True``, an expression may also be simplified
    together with the single-use temporaries it reads (see
    :func:`analyze_function`); that form is emitted only when it is smaller
    and every variable it reads still holds, at the use site, the SSA
    version the temporaries read.  A comparison replaced by a constant gets
    the size of the value its statement expects, and a constant computed
    from a pointer is emitted as a pointer.
    """

    def __init__(self, engine: RewriteEngine, max_iterations: int = 100, volatile_loads: bool = False,
                 forward: bool = False, view: Any = None, little_endian: Optional[bool] = None) -> None:
        self.engine = engine
        self.max_iterations = max_iterations
        self.volatile_loads = bool(volatile_loads)
        self.forward = bool(forward)
        self.view = view
        self.little_endian = little_endian
        self.converter = MlilConverter(volatile_loads, little_endian)
        self.kinds = statement_kinds(engine)
        self.rewrites = 0
        self.skipped = 0
        self.log: List[Tuple[int, str, str, Tuple[str, ...]]] = []
        self._covered: Set[int] = set()
        self._address_size = self._view_address_size(view)

    @staticmethod
    def _view_address_size(view: Any) -> int:
        try:
            size = view.address_size
        except Exception:  # noqa: BLE001
            return 0
        return size if isinstance(size, int) and not isinstance(size, bool) and 0 < size <= 16 else 0

    def handler(self, new_func: Any, old_block: Any, old_instr: Any) -> int:
        return self.translate(new_func, old_instr)

    def translate(self, new_func: Any, instr: Any, parent: Any = None) -> int:
        if self._is_candidate(instr):
            emitted = self._rewrite(new_func, instr, parent)
            if emitted is not None:
                return emitted
        return instr.copy_to(new_func, lambda sub: self.translate(new_func, sub, instr))

    def _is_candidate(self, instr: Any) -> bool:
        try:
            operation = instr.operation
            if instr.expr_index in self._covered:
                return False
        except _API_ERRORS:
            return False
        if operation in VALUE_OPS:
            return True
        return (Store in self.kinds and operation in EMIT_STORE_OPS) or (Call in self.kinds and operation in EMIT_CALL_OPS)

    # -- choosing what to emit -------------------------------------------------------

    def _rewrite(self, new_func: Any, instr: Any, parent: Any) -> Optional[int]:
        conversion = self.converter.convert(instr)
        try:
            result = self.engine.simplify(conversion.expr, self.max_iterations)
        except IlRewriteError:
            return None
        root_size = MlilConverter._bytes(instr)
        if isinstance(conversion.expr, Call) and not isinstance(result.expr, Call):
            root_size = result.expr.width // 8 if result.expr.width % 8 == 0 else 0
        candidates: List[_Emission] = []
        if result.changed:
            candidates.append(_Emission(result.expr, conversion.origin, conversion.variables, root_size,
                                        conversion.pointer, False, instr, format_expr(conversion.expr),
                                        result.rules_applied, instr))
        if self.forward and not isinstance(conversion.expr, (Store, Call)):
            forwarded = self._forwarded(instr, result, root_size)
            if forwarded is not None and (not candidates or forwarded.expr.node_count < candidates[0].expr.node_count):
                candidates.insert(0, forwarded)
        if not candidates:
            self._covered.update(conversion.covered)
            return None
        for candidate in candidates:
            size = self._root_size(conversion.expr, candidate.expr, parent, root_size)
            if size is None:
                continue
            candidate.root_size = size
            try:
                self._check(candidate.expr, candidate.origin, size, True, candidate.variables, candidate.ssa, instr)
            except _CannotEmit:
                continue
            index = self._emit_root(new_func, candidate, instr)
            if index is None:
                continue
            self._covered.update(conversion.covered)
            self.rewrites += 1
            self.log.append((_address(instr, 0), candidate.log_before, format_expr(candidate.expr), candidate.rules))
            return index
        self.skipped += 1
        return None

    @staticmethod
    def _root_size(before: Expr, after: Expr, parent: Any, root_size: int) -> Optional[int]:
        """Size of the emitted root (``None``: the candidate cannot be emitted).

        A comparison replaced by a value takes its consumer's size.  A value
        replaced by a comparison (``(a == b) | 0`` => ``a == b``) takes the
        comparison's operand size, as every MLIL comparison has; its boolean
        is then consumed at the size the original root had.  An unknown
        operand width skips the candidate.
        """
        if is_comparison(after) and not is_comparison(before) and not isinstance(after, (Store, Call)):
            return after.width // 8 if after.width and after.width % 8 == 0 else None
        if not is_comparison(before) or is_comparison(after) or isinstance(after, (Store, Call)):
            return root_size
        try:
            operation = parent.operation if parent is not None else None
            parent_size = MlilConverter._bytes(parent) if parent is not None else 0
        except _API_ERRORS:
            return root_size
        if operation in SET_VAR_OPS or operation in BINARY or operation in UNARY:
            return parent_size or root_size
        if operation in IF_OPS:
            return 1
        return root_size

    def _forwarded(self, instr: Any, plain: Any, root_size: int) -> Optional[_Emission]:
        try:
            ssa_root = instr.ssa_form
            ssa_function = ssa_root.function
            memory = instr.ssa_memory_version
        except Exception:  # noqa: BLE001
            return None
        if not isinstance(memory, int) or isinstance(memory, bool):
            return None
        converter = MlilConverter(self.volatile_loads, self.little_endian, _Forwarder(ssa_function, memory))
        conversion = converter.convert(ssa_root)
        if not conversion.inlined:
            return None
        try:
            result = self.engine.simplify(conversion.expr, self.max_iterations)
        except IlRewriteError:
            return None
        if not result.changed:
            return None
        limit = _local_size(self.engine, self.max_iterations, self.volatile_loads, self.little_endian, ssa_root,
                            conversion, plain)
        if result.expr.node_count >= limit:
            return None
        before = display_text(conversion.expr)[0]
        return _Emission(result.expr, {}, conversion.variables, root_size, conversion.pointer, True, instr, before,
                         result.rules_applied + ("through temporaries",), instr)

    # -- checking ------------------------------------------------------------------------

    def _check(self, node: Expr, origin: Mapping[Expr, Any], root_size: int, is_root: bool,
               variables: Optional[Mapping[str, Any]] = None, ssa: bool = False, use: Any = None) -> None:
        if node in origin:
            return
        size_width = 0 if is_root else node.width
        if isinstance(node, Const):
            _emit_size(size_width, root_size)
            return
        if isinstance(node, Var):
            target = (variables or {}).get(node.name)
            if target is None:
                raise _CannotEmit("variable that the original expression does not read")
            if ssa:
                self._check_live(target, use)
            _emit_size(size_width, root_size)
            return
        if isinstance(node, BinOp):
            if node.op not in EMIT_BINARY:
                raise _CannotEmit(node.op.name)
            _emit_size(size_width, root_size)
            self._check(node.left, origin, root_size, False, variables, ssa, use)
            self._check(node.right, origin, root_size, False, variables, ssa, use)
            return
        if isinstance(node, UnaryOp):
            if node.op not in EMIT_UNARY:
                raise _CannotEmit(node.op.name)
            _emit_size(size_width, root_size)
            self._check(node.expr, origin, root_size, False, variables, ssa, use)
            return
        if isinstance(node, Load):
            if not node.size and not (is_root and root_size > 0):
                raise _CannotEmit("load of unknown size")
            self._check(node.addr, origin, root_size, False, variables, ssa, use)
            return
        if isinstance(node, Store) and is_root:
            if not node.size:
                raise _CannotEmit("store of unknown size")
            self._check(node.addr, origin, root_size, False, variables, ssa, use)
            self._check(node.value, origin, node.size, False, variables, ssa, use)
            return
        if isinstance(node, Call) and is_root:
            for child in node.children():
                self._check(child, origin, root_size, False, variables, ssa, use)
            return
        raise _CannotEmit(type(node).__name__)

    @staticmethod
    def _check_live(target: Any, use: Any) -> None:
        if not isinstance(target, tuple) or len(target) != 2:
            raise _CannotEmit("not an SSA variable")
        variable, version = target
        try:
            current = use.get_ssa_var_version(variable)
        except Exception:  # noqa: BLE001
            raise _CannotEmit("no SSA information at the use site") from None
        if current != version:
            raise _CannotEmit("the variable was reassigned before the use")

    # -- emitting ------------------------------------------------------------------------

    def _emit_root(self, new_func: Any, emission: _Emission, instr: Any) -> Optional[int]:
        location = instr.source_location
        node = emission.expr
        if isinstance(node, Store):
            addr = self._emit(new_func, node.addr, emission, location, False)
            value = self._emit(new_func, node.value, emission, location, False, node.size)
            return new_func.store(node.size, addr, value, location)
        if isinstance(node, Call):
            try:
                outputs = list(instr.output)
            except Exception:  # noqa: BLE001
                return None
            items = [self._emit(new_func, child, emission, location, False) for child in node.children()]
            return new_func.call(outputs, items[0], items[1:], location)
        if self._statement_result(emission, instr):
            return self._emit_call_value(new_func, emission, instr, location)
        return self._emit(new_func, node, emission, location, True)

    @staticmethod
    def _statement_result(emission: _Emission, instr: Any) -> bool:
        try:
            return instr.operation in EMIT_CALL_OPS
        except _API_ERRORS:  # pragma: no cover - checked by _is_candidate already
            return False

    def _emit_call_value(self, new_func: Any, emission: _Emission, instr: Any, location: Any) -> Optional[int]:
        """A call rewritten into a value becomes an assignment to the call's single output."""
        try:
            outputs = list(instr.output)
        except Exception:  # noqa: BLE001
            return None
        size = emission.expr.width // 8 if emission.expr.width % 8 == 0 else 0
        if len(outputs) != 1 or not size:
            return None
        emission.root_size = size
        value = self._emit(new_func, emission.expr, emission, location, True)
        return new_func.set_var(size, outputs[0], value, location)

    def _is_pointer(self, value: int, size: int, emission: _Emission) -> bool:
        if not self._address_size or size != self._address_size:
            return False
        if emission.pointer:
            return True
        if value < 0x10000:
            return False
        try:
            return self.view.get_segment_at(value) is not None
        except Exception:  # noqa: BLE001
            return False

    def _emit(self, new_func: Any, node: Expr, emission: _Emission, location: Any, is_root: bool,
              forced_size: int = 0) -> int:
        source = emission.origin.get(node)
        if source is not None:
            return source.copy_to(new_func, lambda sub: self.translate(new_func, sub))
        if forced_size:
            size = forced_size
        else:
            size = emission.root_size if is_root else _emit_size(node.width, emission.root_size)
        if isinstance(node, Const):
            if self._is_pointer(node.value, size, emission):
                return new_func.const_pointer(size, node.value, location)
            return new_func.const(size, node.value, location)
        if isinstance(node, Var):
            target = emission.variables[node.name]
            variable = target[0] if isinstance(target, tuple) else target
            return new_func.var(size, variable, location)
        if isinstance(node, BinOp):
            left = self._emit(new_func, node.left, emission, location, False)
            right = self._emit(new_func, node.right, emission, location, False)
            return new_func.expr(EMIT_BINARY[node.op], left, right, size=size, source_location=location)
        if isinstance(node, UnaryOp):
            operand = self._emit(new_func, node.expr, emission, location, False)
            return new_func.expr(EMIT_UNARY[node.op], operand, size=size, source_location=location)
        if isinstance(node, Load):
            addr = self._emit(new_func, node.addr, emission, location, False)
            return new_func.load(node.size or size, addr, location)
        raise _CannotEmit(type(node).__name__)  # pragma: no cover - _check rejects it first


def rewrite_mlil(context: Any, engine: RewriteEngine, max_iterations: int = 100, volatile_loads: bool = False,
                 forward: bool = False) -> MlilRewriter:
    """Workflow activity body: replace ``context.mlil`` with a simplified copy when a rule fired."""
    try:
        view = context.view
    except Exception:  # noqa: BLE001
        view = None
    try:
        little_endian = _little_endian(context.function)
    except Exception:  # noqa: BLE001
        little_endian = None
    rewriter = MlilRewriter(engine, max_iterations, volatile_loads, forward, view, little_endian)
    mlil = context.mlil
    if mlil is None or not (engine.rules or engine.fold_constants):
        return rewriter
    new_mlil = mlil.translate(rewriter.handler)
    if rewriter.rewrites:
        new_mlil.finalize()
        new_mlil.generate_ssa_form()
        context.mlil = new_mlil
    return rewriter
