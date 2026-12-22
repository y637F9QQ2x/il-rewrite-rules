from __future__ import annotations

import random
from concurrent.futures import ThreadPoolExecutor

import pytest

from _gen import obfuscate, typed_expr
from il_rewrite.core.errors import ConfigError, EvalError, ExprError, ParseError, RuleError
from il_rewrite.core.evaluate import EvalEnv, compile_expr
from il_rewrite.core.expr import BinOp, Call, Const, Load, Op, Opaque, Phi, Store, UnaryOp, Var
from il_rewrite.core.limits import MAX_ITERATIONS, MAX_NODES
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


def _deep(name, depth, width):
    node = Var(name, width)
    for index in range(depth - 1):
        node = UnaryOp(Op.NOT if index % 2 else Op.NEG, node, width)
    return node


class TestSizeLimitsDuringRewrites:
    def test_a_subchain_that_cannot_be_reassociated_is_skipped(self):
        # A balanced chain whose operands are almost MAX_DEPTH deep: re-associating it left-deep would be too deep.
        w = 32
        a, b = Var("a", w), Var("b", w)
        p, q, r, s, t, u = (_deep(name, 123, w) for name in "pqrstu")
        left = BinOp(Op.ADD, BinOp(Op.ADD, p, BinOp(Op.XOR, a, b, w), w), BinOp(Op.ADD, q, r, w), w)
        two_and = BinOp(Op.MUL, Const(2, w), BinOp(Op.AND, a, b, w), w)
        right = BinOp(Op.ADD, BinOp(Op.ADD, two_and, s, w), BinOp(Op.ADD, t, u, w), w)
        expr = BinOp(Op.ADD, left, right, w)
        rule = parse_rule("m: (?x ^ ?y) + 2 * (?x & ?y) => ?x + ?y")
        result = RewriteEngine([rule]).simplify(expr)
        assert result.expr == expr and result.steps == ()
        ok = BinOp(Op.ADD, BinOp(Op.ADD, _deep("p", 20, w), BinOp(Op.XOR, a, b, w), w), two_and, w)
        assert RewriteEngine([rule]).simplify(ok).changed  # the same rule still fires on a shallow chain

    def test_a_subchain_too_deep_to_group_is_skipped(self):
        # Eight operands in a balanced chain fit, but five of them grouped left-deep would not.
        w = 32
        leaves = [_deep(name, 125, w) for name in "abcdefgh"]
        pairs = [BinOp(Op.ADD, leaves[i], leaves[i + 1], w) for i in range(0, 8, 2)]
        expr = BinOp(Op.ADD, BinOp(Op.ADD, pairs[0], pairs[1], w), BinOp(Op.ADD, pairs[2], pairs[3], w), w)
        assert expr.depth == 128
        rule = parse_rule("r5: (((~?a + ~?b) + ~?c) + ~?d) + ~?e => ~?e")
        result = RewriteEngine([rule]).simplify(expr)
        assert result.expr == expr and result.steps == ()
        shallow = [_deep(name, 21, w) for name in "abcdefgh"]  # odd depth: every leaf is a ~
        pairs = [BinOp(Op.ADD, shallow[i], shallow[i + 1], w) for i in range(0, 8, 2)]
        small = BinOp(Op.ADD, BinOp(Op.ADD, pairs[0], pairs[1], w), BinOp(Op.ADD, pairs[2], pairs[3], w), w)
        assert RewriteEngine([rule]).simplify(small).changed  # the rule does fire on a sub-chain that fits

    def test_a_replacement_too_deep_for_its_consumers_width_is_not_applied(self):
        rule = parse_rule("t: ?a == ?b => (?a ^ ?b) | 0")
        expr = BinOp(Op.ADD, BinOp(Op.CMPE, _deep("a", 126, 64), Var("b", 64), 64), Var("c", 32), 32)
        assert expr.depth == 128
        result = RewriteEngine([rule], narrow=False).simplify(expr)
        assert result.expr == expr and result.steps == ()

    def test_a_replacement_dropped_for_its_consumers_width_uses_no_fire_or_step(self):
        # The deep comparison's rewrite is discarded; it must not spend the rule's only fire or the only step.
        rule = parse_rule("t: ?a == ?b => (?a ^ ?b) | 0")
        assert not rule.shrinking
        deep = BinOp(Op.CMPE, _deep("a", 126, 64), Var("b", 64), 64)
        shallow = BinOp(Op.CMPE, Var("c", 64), Var("d", 64), 64)
        expr = BinOp(Op.ADD, deep, shallow, 32)
        result = RewriteEngine([rule], narrow=False, max_fires=1).simplify(expr)
        assert [step.rule for step in result.steps] == ["t"] and result.steps[0].before == shallow
        assert result.expr.left == deep and result.expr != expr
        zero = parse_rule("z: ?x ^ ?x => 0")
        expr = BinOp(Op.ADD, deep, BinOp(Op.XOR, Var("c", 32), Var("c", 32), 32), 32)
        result = RewriteEngine([rule, zero], narrow=False, max_steps=1).simplify(expr)
        assert [step.rule for step in result.steps] == ["z"]  # the dropped rewrite did not use the only step
        assert result.expr == BinOp(Op.ADD, deep, Const(0, 32), 32)

    def test_child_rewrites_discarded_by_the_node_limit_leave_no_trace(self):
        # Growing the a - b leaf pushes the root past MAX_NODES, so the old tree is kept: no step may be reported.
        names = iter(range(10000))

        def tree(count):
            if count == 1:
                return Var(f"v{next(names)}", 32)
            left = (count - 1) // 2
            left -= 1 - left % 2
            return BinOp(Op.XOR, tree(left), tree(count - 1 - left), 32)

        leaf = BinOp(Op.SUB, Var("a", 32), Var("b", 32), 32)
        expr = BinOp(Op.ADD, BinOp(Op.XOR, leaf, tree(2043), 32), UnaryOp(Op.NOT, tree(2047), 32), 32)
        assert expr.node_count == MAX_NODES
        rule = parse_rule("grow: ?x - ?y => ?x + -?y")
        assert not rule.shrinking
        result = RewriteEngine([rule], narrow=False).simplify(expr)
        assert result.expr == expr and result.steps == () and result.rules_applied == ()
        assert result.reason == "max_fires" and result.iterations == 1
        # every reported step is reflected in the result when the same leaf has room to grow
        small = BinOp(Op.ADD, BinOp(Op.XOR, leaf, tree(3), 32), Var("w", 32), 32)
        grown = RewriteEngine([rule], narrow=False).simplify(small)
        assert [step.rule for step in grown.steps] == ["grow"] and grown.expr != small


class TestStopSignal:
    RULES = load_packs(PACK_NAMES)

    def test_a_stop_signal_ends_simplify_early(self):
        expr = parse_expr("((a ^ b) + 2*(a & b)) + ((c ^ d) + 2*(c & d))")
        engine = RewriteEngine(self.RULES)
        assert engine.simplify(expr).changed
        polls = []

        def should_stop():
            polls.append(1)
            return True

        stopped = engine.simplify(expr, should_stop=should_stop)
        assert stopped.reason == "stopped" and stopped.expr == expr and stopped.steps == () and len(polls) == 1
        with pytest.raises(ConfigError):
            engine.simplify(expr, should_stop=5)

    def test_a_stop_after_some_rewrites_keeps_them(self):
        expr = parse_expr("((a ^ b) + 2*(a & b)) + ((c ^ d) + 2*(c & d))")
        engine = RewriteEngine(self.RULES)
        full = engine.simplify(expr)
        assert len(full.steps) >= 2
        partial = []
        for limit in range(1, 200):
            count = [0]

            def should_stop(count=count, limit=limit):
                count[0] += 1
                return count[0] > limit

            result = engine.simplify(expr, should_stop=should_stop)
            if result.reason != "stopped":
                break
            if 0 < len(result.steps) < len(full.steps):
                partial.append(result)
        assert partial  # some stop lands between two rewrites
        assert all(result.changed and result.expr != full.expr for result in partial)

    def test_the_stop_signal_reaches_a_guard_that_accepts_it(self):
        seen = []

        class Guard:
            accepts_should_stop = True

            def allows(self, rule, variant, width, slots, should_stop=None):
                seen.append(should_stop)
                return True

        class OldGuard:
            def allows(self, rule, variant, width, slots):
                return True

        rule = parse_rule("z: ?x ^ ?x => 0")
        expr = parse_expr("a::32 ^ a::32")

        def never():
            return False

        assert RewriteEngine([rule], guard=Guard()).simplify(expr, should_stop=never).changed
        assert seen == [never]
        assert RewriteEngine([rule], guard=OldGuard()).simplify(expr, should_stop=never).changed
        assert RewriteEngine([rule], guard=Guard()).simplify(expr).changed and seen[-1] is None
