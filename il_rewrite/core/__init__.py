"""Pure-Python core of IL Rewrite Rules (standard library only, no Binary Ninja imports)."""

from __future__ import annotations

from .canonical import narrow, pattern_variants
from .equivalence import (
    EquivalenceResult,
    ProofProblem,
    ProofVerdict,
    VerifyBudget,
    check_equivalence,
    signatures,
    verify_rule,
    verify_rule_widths,
)
from .errors import (
    ConfigError,
    EvalError,
    ExprError,
    IlRewriteError,
    ParseError,
    PatternError,
    RuleError,
    VerificationStoppedError,
)
from .expr import BinOp, Call, Const, Expr, Load, Op, Opaque, Phi, Store, UnaryOp, Var
from .guard import RuleGuard
from .matcher import Bindings, match
from .pattern import (
    COMPLEMENT_OF,
    EQ,
    MASK,
    NE,
    PatternExpr,
    WidthRef,
    WildConst,
    WildExpr,
    WildVar,
    parse_expr,
    parse_pattern,
)
from .printer import format_expr, format_pattern
from .rewriter import RewriteEngine, RewriteResult, RewriteRule, parse_rule
from .rule_packs import MBA_IDENTITIES, OPAQUE_PREDICATES, PACK_NAMES, load_packs, pack_rules
from .ruleset import RuleSet, build_rule_set, format_rules, make_guard, parse_rules

__all__ = [
    "BinOp",
    "Bindings",
    "COMPLEMENT_OF",
    "Call",
    "ConfigError",
    "Const",
    "EQ",
    "EquivalenceResult",
    "ProofProblem",
    "ProofVerdict",
    "EvalError",
    "Expr",
    "ExprError",
    "IlRewriteError",
    "Load",
    "MASK",
    "MBA_IDENTITIES",
    "NE",
    "OPAQUE_PREDICATES",
    "Op",
    "Opaque",
    "PACK_NAMES",
    "ParseError",
    "PatternError",
    "PatternExpr",
    "Phi",
    "RewriteEngine",
    "RewriteResult",
    "RewriteRule",
    "RuleError",
    "RuleGuard",
    "RuleSet",
    "Store",
    "UnaryOp",
    "Var",
    "VerificationStoppedError",
    "VerifyBudget",
    "WidthRef",
    "WildConst",
    "WildExpr",
    "WildVar",
    "build_rule_set",
    "check_equivalence",
    "format_expr",
    "format_pattern",
    "format_rules",
    "load_packs",
    "make_guard",
    "match",
    "narrow",
    "pack_rules",
    "parse_expr",
    "parse_pattern",
    "parse_rule",
    "parse_rules",
    "pattern_variants",
    "signatures",
    "verify_rule",
    "verify_rule_widths",
]
