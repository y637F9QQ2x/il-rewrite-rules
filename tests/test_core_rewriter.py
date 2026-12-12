from __future__ import annotations

import random
from concurrent.futures import ThreadPoolExecutor

import pytest

from _gen import obfuscate, typed_expr
from il_rewrite.core.errors import ConfigError, EvalError, ExprError, ParseError, RuleError
from il_rewrite.core.evaluate import EvalEnv, compile_expr
from il_rewrite.core.expr import BinOp, Call, Const, Load, Op, Opaque, Phi, Store, UnaryOp, Var
from il_rewrite.core.limits import MAX_ITERATIONS
from il_rewrite.core.pattern import COMPLEMENT_OF, WildConst, WildExpr, WildVar, parse_expr, parse_pattern
from il_rewrite.core.printer import format_expr
from il_rewrite.core.rewriter import (
    FOLD_RULE_NAME,
    RewriteEngine,
    RewriteResult,
    RewriteRule,
    RewriteStep,
    fold_constant,
    instantiate,
    is_shrinking,
    parse_rule,
    rules_by_name,
)
from il_rewrite.core.rule_packs import PACK_NAMES, load_packs

X = WildExpr("x")


def E(text):
    return parse_expr(text)


def R(text, name="rule"):
    return parse_rule(text, name)


def w32(text):
    """Concrete expression with every node at 32 bits."""
    def fix(node):
        children = [fix(child) for child in node.children()]
        if isinstance(node, Var):
            return Var(node.name, 32)
        if isinstance(node, Const):
            return Const(node.value, 32)
        if isinstance(node, BinOp):
            return BinOp(node.op, children[0], children[1], 32)
        if isinstance(node, UnaryOp):
            return UnaryOp(node.op, children[0], 32)
        return node.with_children(children) if children else node
    return fix(E(text))


class TestRules:
    def test_parse(self):
        rule = R("mba: (?x | ?y) - (?x ^ ?y) => ?x & ?y")
        assert rule.name == "mba" and rule.widths is None and rule.shrinking
        assert R("?x ^ ?x => 0", "fallback").name == "fallback"
        assert RewriteRule.parse("?x ^ ?x => 0") == R("?x ^ ?x => 0")
        assert R("m: ?x & 0xffffffff => ?x @ 32, 16").widths == (16, 32)

    def test_text_and_identity(self):
        rule = R("r: ?c:const{ne 0} * ?x => ?x * ?c @ 8")
        assert rule.text == "r: ?c:const{ne 0} * ?x => ?x * ?c @ 8"
        assert parse_rule(rule.text) == rule and hash(parse_rule(rule.text)) == hash(rule)
        assert repr(rule) == f"RewriteRule.parse({rule.text!r})"
        assert rule != R("r: ?c:const{ne 0} * ?x => ?x * ?c")
        assert rule.__eq__("text") is NotImplemented and rule.__ne__("text") is NotImplemented
        with pytest.raises(AttributeError):
            rule.name = "other"  # type: ignore[misc]

    def test_replacement_is_canonicalised(self):
        rule = RewriteRule(BinOp(Op.XOR, WildVar("x"), WildVar("x")), WildExpr("x"), "r")
        assert rule.replacement == WildVar("x")

    @pytest.mark.parametrize("pattern, replacement, name, widths", [
        ("a", Const(0), "r", None),
        (X, Const(0), "r", None),
        (BinOp(Op.ADD, X, Const(0)), WildExpr("y"), "r", None),
        (Store(X, Const(0)), Const(0), "r", None),
        (BinOp(Op.ADD, X, Const(0)), Store(X, X), "r", None),
        (BinOp(Op.ADD, X, Const(0)), X, "", None),
        (BinOp(Op.ADD, X, Const(0)), X, "1a", None),
        (BinOp(Op.ADD, X, Const(0)), X, "a b", None),
        (BinOp(Op.ADD, X, Const(0)), X, 5, None),
        (BinOp(Op.ADD, X, Const(0)), X, "r", []),
        (BinOp(Op.ADD, X, Const(0)), X, "r", [0]),
        (BinOp(Op.ADD, X, Const(0)), X, "r", [True]),
        (BinOp(Op.ADD, X, Const(0)), X, "r", "8"),
        (BinOp(Op.ADD, X, Const(0)), X, "r", [2000]),
        (BinOp(Op.ADD, WildVar("x"), X), X, "r", None),
        (WildConst("c", [COMPLEMENT_OF("d")]), Const(0), "r", None),
    ])
    def test_invalid(self, pattern, replacement, name, widths):
        if isinstance(pattern, str):
            pattern = 5  # not an expression
        with pytest.raises(RuleError):
            RewriteRule(pattern, replacement, name, widths)

    def test_parse_rule_reports_rule_errors_as_parse_errors(self):
        with pytest.raises(ParseError):
            parse_rule("?x => 0")
        with pytest.raises(ParseError):
            parse_rule("?x + 1 => 0", "bad name")

    @pytest.mark.parametrize("text, shrinking", [
        ("?x ^ ?x => 0", True), ("(?x ^ ?y) + 2*(?x & ?y) => ?x + ?y", True), ("?x + ?y => ?y + ?x", False),
        ("?x * 2 => ?x + ?x", False), ("a + b => c", True), ("?x - ?y => ?x + -?y", False),
        ("?x + -?y => ?x - ?y", True), ("~~?x => ?x", True), ("?x + 0 => (?x + 0) + 0", False),
        # as many nodes: shrinking only with fewer unary operations
        ("-~?x => ?x + 1", True), ("~-?x => ?x - 1", True), ("?x + 1 => -~?x", False), ("-~?x => ~-?x", False),
        ("-?x => ~?x", False), ("~(?x + ?y) => ?x - ?y", True), ("-~?x => ?x + ?x", False),
        ("-~?x => ?x + (1 + 2)", True), ("sx.q(-?x) => -sx.q(?x)", False), ("~-?x => zx(low(?x))", False),
    ])
    def test_shrinking(self, text, shrinking):
        rule = R(text)
        assert rule.shrinking is shrinking
        assert is_shrinking(rule.pattern, rule.replacement) is shrinking


class TestApply:
    def test_root_only(self):
        rule = R("?x ^ ?x => 0")
        assert rule.apply(E("(a ^ a) + 1")) is None
        assert rule.apply(E("a ^ a")) == Const(0)
        assert rule.match(E("a ^ a")) == {"x": Var("a")}
        assert rule.match(E("0 ^ a"), commutative=False) is None

    def test_new_nodes_take_the_matched_width(self):
        assert R("?x ^ ?x => 0").apply(w32("a ^ a")) == Const(0, 32)
        assert R("?x | ~?x => -1").apply(w32("a | ~a")) == Const(0xFFFFFFFF, 32)
        assert R("(?x ^ ?y) + 2*(?x & ?y) => ?x + ?y").apply(w32("(a ^ b) + 2 * (a & b)")) == w32("a + b")

    def test_width_restrictions(self):
        rule = R("?x & 0xffffffff => ?x @ 32")
        assert rule.apply(w32("a & 0xffffffff")) == Var("a", 32)
        assert rule.apply(E("a & 0xffffffff")) is None
        assert rule.apply(BinOp(Op.AND, Var("a", 16), Const(0xFFFF, 16), 16)) is None
        assert rule.applies_to_width(32) and not rule.applies_to_width(64)

    def test_width_changing_rewrites_are_discarded(self):
        rule = R("zx.q(?x) => ?x")
        assert rule.apply(UnaryOp(Op.ZX, Var("a", 32), 64)) is None
        assert rule.apply(UnaryOp(Op.ZX, Var("a", 64), 64)) == Var("a", 64)

    def test_apply_detailed_reports_budget(self):
        rule = R("((?a + ?b) + (?c + ?d)) + ((?e + ?f) + (?g + ?h)) => 0")
        result, exhausted = rule.apply_detailed(E("((p + q) + (r + s)) + ((t + v) + (w + z))"), True, 3)
        assert result is None and exhausted
        with pytest.raises(ExprError):
            rule.apply("x")  # type: ignore[arg-type]

    def test_instantiate(self):
        bindings = {"x": Var("a", 32), "y": Var("b", 32)}
        assert instantiate(parse_pattern("?x + 1"), bindings, 32) == BinOp(Op.ADD, Var("a", 32), Const(1, 32), 32)
        assert instantiate(parse_pattern("~(?x + 1)"), bindings, 32) == UnaryOp(Op.NOT, BinOp(Op.ADD, Var("a", 32), Const(1, 32), 32), 32)
        assert instantiate(parse_pattern("zx(5)"), {}, 64) == UnaryOp(Op.ZX, Const(5), 64)
        assert instantiate(parse_pattern("[?x]"), bindings, 32) == Load(Var("a", 32), 4)
        assert instantiate(parse_pattern("[?x]"), bindings, 12) == Load(Var("a", 32), 0)
        assert instantiate(parse_pattern("[?x].w = 1"), bindings) == Store(Var("a", 32), Const(1, 16), 2)
        assert instantiate(parse_pattern("call(?x, 1)"), bindings, 32) == Call(Var("a", 32), [Const(1)])
        assert instantiate(parse_pattern("phi(?x, ?y)"), bindings, 32) == Phi([Var("a", 32), Var("b", 32)])
        assert instantiate(parse_pattern("eax"), {}, 32) == Var("eax", 32)
        assert instantiate(Opaque("t"), {}, 8) == Opaque("t", 8)
        assert instantiate(parse_pattern("5::8"), {}, 32) == Const(5, 8)
        with pytest.raises(RuleError):
            instantiate(X, {})
        with pytest.raises(ExprError):
            instantiate(parse_pattern("phi(?x)"), {"x": Const(1)})

    def test_fold_constant(self):
        assert fold_constant(BinOp(Op.ADD, Const(250, 8), Const(10, 8), 8)) == Const(4, 8)
        assert fold_constant(BinOp(Op.CMPSLT, Const(0xFF, 8), Const(0, 8), 8)) == Const(1, 8)
        assert fold_constant(BinOp(Op.ADD, Const(1), Const(2))) is None
        assert fold_constant(BinOp(Op.DIVU, Const(1, 8), Const(0, 8), 8)) is None
        assert fold_constant(BinOp(Op.ADD, Var("a", 8), Const(2, 8), 8)) is None
        assert fold_constant(UnaryOp(Op.NEG, Const(1, 8), 8)) == Const(0xFF, 8)
        assert fold_constant(UnaryOp(Op.NOT, Const(0), 8)) == Const(0xFF, 8)
        assert fold_constant(UnaryOp(Op.SX, Const(0x80, 8), 32)) == Const(0xFFFFFF80, 32)
        assert fold_constant(UnaryOp(Op.SX, Const(0x80), 32)) is None
        assert fold_constant(UnaryOp(Op.NOT, Var("a"), 8)) is None
        assert fold_constant(UnaryOp(Op.NOT, Const(1))) is None
        assert fold_constant(Var("a")) is None

    @pytest.mark.parametrize("op", [Op.LSL, Op.LSR, Op.ASR])
    def test_negative_shift_amounts_are_not_folded(self, op):
        """A width-0 constant keeps its sign: a negative shift amount is out of range and is left alone."""
        expr = BinOp(op, Const(1, 32), Const(-1, 0), 32)
        assert fold_constant(expr) is None
        assert RewriteEngine([], fold_constants=True).simplify(expr).expr == expr


class TestEngine:
    def test_spec_api(self):
        engine = RewriteEngine(load_packs(["opaque_predicates", "mba_identities"]))
        assert engine.apply_all(E("(a ^ b) + 2*(a & b)"), max_iterations=100) == E("a + b")

    def test_nested_rewrites_in_one_round(self):
        engine = RewriteEngine(load_packs(["opaque_predicates"]))
        result = engine.simplify(E("((a ^ a) ^ 0) ^ b"))
        assert result.expr == Var("b")
        assert result.changed and result.reason == "fixpoint"
        assert result.rules_applied == ("opaque_predicates.xor_self", "opaque_predicates.xor_zero")
        assert [step.rule for step in result.steps] == [
            "opaque_predicates.xor_self", "opaque_predicates.xor_self", "opaque_predicates.xor_zero"]
        assert isinstance(result.steps[0], RewriteStep) and result.steps[0].before == E("a ^ a")
        assert result.steps[0].after == Const(0)

    def test_new_subterms_are_revisited_next_round(self):
        engine = RewriteEngine([R("r1: a + b => c ^ c"), R("r2: ?x ^ ?x => 0")])
        result = engine.simplify(E("a + b"))
        assert result.expr == Const(0) and result.iterations == 3 and result.reason == "fixpoint"
        early = engine.simplify(E("a + b"), max_iterations=1)
        assert early.expr == E("c ^ c") and early.reason == "max_iterations"

    def test_unchanged(self):
        engine = RewriteEngine(load_packs(["opaque_predicates"]))
        result = engine.simplify(E("a + b"))
        assert not result.changed and result.steps == () and result.reason == "fixpoint" and result.iterations == 1

    def test_swap_rule_halts(self):
        engine = RewriteEngine([R("swap: ?x + ?y => ?y + ?x")], max_fires=10)
        result = engine.simplify(E("a + b"))
        assert result.reason == "max_fires"
        assert len(result.steps) == 10

    def test_mutually_inverse_rules_halt(self):
        engine = RewriteEngine([R("grow: ?x - ?y => ?x + -?y"), R("shrink: ?x + -?y => ?x - ?y")], max_fires=5)
        result = engine.simplify(E("a - b"))
        assert result.reason in ("max_fires", "fixpoint")
        assert len([s for s in result.steps if s.rule == "grow"]) <= 5

    def test_growing_rule_halts_at_the_size_limits(self):
        engine = RewriteEngine([R("grow: ?x + 0 => (?x + 0) + 0")], max_fires=5000, max_steps=5000)
        result = engine.simplify(E("a + 0"), max_iterations=MAX_ITERATIONS)
        assert result.reason in ("max_fires", "fixpoint", "max_steps", "max_iterations")
        assert result.expr.depth <= 128

    def test_step_budget(self):
        engine = RewriteEngine(load_packs(["opaque_predicates"]), max_steps=2)
        result = engine.simplify(E("((a ^ a) ^ (b ^ b)) ^ (c ^ c)"))
        assert result.reason == "max_steps" and len(result.steps) == 2

    def test_constant_folding(self):
        engine = RewriteEngine(load_packs(["opaque_predicates"]), fold_constants=True)
        result = engine.simplify(w32("(a ^ a) + 5"))
        assert result.expr == Const(5, 32)
        assert result.steps[-1].rule == FOLD_RULE_NAME
        assert RewriteEngine([], fold_constants=True).apply_all(w32("2 * 3 + 1")) == Const(7, 32)
        assert RewriteEngine([], fold_constants=False).apply_all(w32("2 * 3 + 1")) == w32("2 * 3 + 1")

    def test_without_commutativity(self):
        rules = load_packs(["opaque_predicates"])
        assert RewriteEngine(rules).apply_all(E("0 ^ a")) == Var("a")
        assert RewriteEngine(rules, commutative=False).apply_all(E("0 ^ a")) == E("0 ^ a")

    def test_non_value_roots(self):
        engine = RewriteEngine([R("load_xor: [?a ^ ?a] => [0]"), R("phi: phi(?p, ?p) => ?p"), R("v: eax - eax => 0")])
        assert engine.apply_all(Load(BinOp(Op.XOR, Var("p", 64), Var("p", 64), 64), 4)) == Load(Const(0), 4)
        assert engine.apply_all(Phi([Var("x#1"), Var("x#1")])) == Var("x#1")
        assert engine.apply_all(E("(eax - eax) + 1")) == E("0 + 1")

    def test_deterministic_and_stateless(self):
        engine = RewriteEngine(load_packs(PACK_NAMES), max_fires=3)
        expr = E("((a | ~a) & b) + ((c ^ d) + 2*(c & d))")
        first = engine.simplify(expr)
        second = engine.simplify(expr)
        assert first == second
        assert first.expr == E("b + (c + d)")

    def test_threads_share_an_engine(self):
        engine = RewriteEngine(load_packs(PACK_NAMES), fold_constants=True)
        exprs = [w32(f"((v{i} ^ w{i}) + 2 * (v{i} & w{i})) ^ 0") for i in range(100)]
        with ThreadPoolExecutor(8) as pool:
            results = list(pool.map(engine.apply_all, exprs * 3))
        assert results[:100] == results[100:200] == results[200:]
        assert results[7] == w32("v7 + w7")

    def test_validation(self):
        with pytest.raises(RuleError):
            RewriteEngine(["?x ^ ?x => 0"])  # type: ignore[list-item]
        with pytest.raises(RuleError):
            RewriteEngine([R("a: ?x ^ ?x => 0"), R("a: ?x - ?x => 0")])
        for kwargs in ({"max_fires": 0}, {"max_steps": 0}, {"match_steps": 0}, {"max_fires": True}):
            with pytest.raises(ConfigError):
                RewriteEngine([], **kwargs)
        engine = RewriteEngine([])
        for bad in (0, -1, MAX_ITERATIONS + 1, 1.5):
            with pytest.raises(ConfigError):
                engine.simplify(Var("a"), bad)
        with pytest.raises(ExprError):
            engine.simplify("a")  # type: ignore[arg-type]

    def test_result_helpers(self):
        result = RewriteResult(Var("a"), Var("a"))
        assert not result.changed and result.rules_applied == ()
        assert rules_by_name([R("a: ?x ^ ?x => 0"), R("a: ?x - ?x => 0")])["a"].text == "a: ?x ^ ?x => 0"


def _values(rng, width):
    return {name: rng.getrandbits(width) for name in ("a", "b", "c", "j", "k")}


def _run(fn, env):
    try:
        return fn(env)
    except EvalError:
        return None


class TestSoundness:
    """The full bundled engine never changes the value of a width-consistent expression."""

    @pytest.mark.parametrize("width", [8, 32, 64])
    def test_engine_preserves_semantics(self, width):
        rng = random.Random(42 + width)
        engine = RewriteEngine(load_packs(PACK_NAMES), fold_constants=True)
        changed = 0
        for _ in range(700):
            base = typed_expr(rng, rng.randrange(1, 4), width)
            expr = obfuscate(rng, base, width, rng.randrange(1, 4))
            result = engine.simplify(expr)
            if result.changed:
                changed += 1
            assert result.expr.node_count <= expr.node_count
            before = compile_expr(expr, width)
            after = compile_expr(result.expr, width)
            for _ in range(4):
                env = EvalEnv(_values(rng, width), width)
                original = _run(before, env)
                if original is not None:
                    assert _run(after, env) == original, (format_expr(expr), format_expr(result.expr))
        assert changed > 500
