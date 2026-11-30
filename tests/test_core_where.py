"""Rule conditions (``where``), the width ``W``, constant helpers and constant-only replacement parts."""

from __future__ import annotations

import pytest

from il_rewrite.core.equivalence import verify_rule, verify_rule_widths
from il_rewrite.core.errors import EvalError, ParseError, RuleError
from il_rewrite.core.evaluate import EvalEnv, compile_expr, unary_value
from il_rewrite.core.expr import BinOp, Const, Op, UnaryOp, Var
from il_rewrite.core.pattern import WidthRef, WildConst, WildExpr, parse_expr, parse_pattern, parse_rule_parts
from il_rewrite.core.printer import format_expr
from il_rewrite.core.rewriter import RewriteEngine, RewriteRule, fold_constant, instantiate, is_shrinking, parse_rule
from il_rewrite.core.ruleset import format_rules, parse_rules

ROTATE = "rotate: (?x << ?a:const) | (?x u>> ?b:const) => rol(?x, ?a) where ?a + ?b == W, ?a != 0, ?b != 0, ?a u< W"
SHIFT = "shift: ?x * ?c:const => ?x << log2(?c) where pow2(?c)"
SIGN = "sign: ?x s>> ?k:const => -(?x u>> ?k) where ?k == W - 1"


def B(op, left, right, width=32):
    return BinOp(op, left, right, width)


x32 = Var("x", 32)


class TestSyntax:
    def test_parse(self):
        parts = parse_rule_parts(ROTATE)
        assert parts.name == "rotate" and len(parts.guards) == 4
        assert parts.guards[0] == BinOp(Op.CMPE, BinOp(Op.ADD, WildConst("a"), WildConst("b")), WidthRef())
        assert parse_rule_parts("?x + 1 => ?x where W == 32 @ 32").widths == (32,)
        assert parse_rule_parts("?x => where").replacement == Var("where")  # still a variable name elsewhere

    def test_round_trip(self):
        for text in (ROTATE, SHIFT, SIGN, "r: ?x ^ ?c:const => ?x where popcount(?c) == 0 @ 8, 16"):
            rule = parse_rule(text)
            assert parse_rule(rule.text) == rule, rule.text
        rules = parse_rules(format_rules([parse_rule(ROTATE)])).rules
        assert rules == (parse_rule(ROTATE),)

    def test_width_identifier(self):
        assert parse_expr("W + 1") == BinOp(Op.ADD, Var("W"), Const(1))  # outside rules W is a variable
        assert parse_pattern("W") == Var("W")
        assert parse_rule_parts("?x + `W` => ?x").pattern.right == Var("W")

    @pytest.mark.parametrize("text, message", [
        ("?x s>> (W - 1) => 0", "can only be used in the replacement"),
        ("popcount(?x) => 0", "can only be used in the replacement"),
        ("?x + 1 => ?x where", "expected a condition after 'where'"),
        ("?x + 1 => ?x where @ 8", "expected a condition after 'where'"),
        ("?x + 1 => ?x where ?y == 1", "not bound by the pattern"),
        ("?x + 1 => ?x where ?x == 1", "constant wildcards"),
        ("?x + ?c:const => ?x where ?c:const == 1", "belong in the pattern"),
        ("?x + ?c:const => ?x where [?c] == 1", "where clauses can only use"),
        ("?x + ?c:const => ?x where " + ", ".join(["?c == 1"] * 17), "at most 16 conditions"),
        ("?x + 1 => log2(?x)", "may only be applied to constants"),
        ("?x + 1 => ?x + W::8", "cannot carry a width"),
    ])
    def test_errors(self, text, message):
        with pytest.raises(ParseError, match=message):
            parse_rule(text)

    def test_constructor_validation(self):
        pattern = BinOp(Op.ADD, WildExpr("x"), WildConst("c"))
        with pytest.raises(RuleError):
            RewriteRule(pattern, WildExpr("x"), "r", None, "not a list")
        with pytest.raises(RuleError):
            RewriteRule(pattern, WildExpr("x"), "r", None, [5])
        with pytest.raises(RuleError):
            RewriteRule(BinOp(Op.ADD, WildExpr("x"), WidthRef()), WildExpr("x"), "r")
        with pytest.raises(RuleError):
            RewriteRule(pattern, UnaryOp(Op.POW2, WildExpr("x")), "r")
        rule = RewriteRule(pattern, WildExpr("x"), "r", None, [BinOp(Op.CMPE, WildConst("c"), Const(0))])
        assert rule.guards and rule != RewriteRule(pattern, WildExpr("x"), "r")


class TestMatching:
    def test_rotate(self):
        rule = parse_rule(ROTATE)
        expr = B(Op.OR, B(Op.LSL, x32, Const(5, 8)), B(Op.LSR, x32, Const(27, 8)))
        assert rule.apply(expr) == B(Op.ROL, x32, Const(5, 8))
        assert rule.apply(B(Op.OR, B(Op.LSL, x32, Const(5, 8)), B(Op.LSR, x32, Const(26, 8)))) is None
        assert rule.apply(B(Op.OR, B(Op.LSR, x32, Const(27, 8)), B(Op.LSL, x32, Const(5, 8)))) is not None  # commuted

    def test_guards_need_a_known_width(self):
        rule = parse_rule(ROTATE)
        unknown = BinOp(Op.OR, BinOp(Op.LSL, Var("x"), Const(5)), BinOp(Op.LSR, Var("x"), Const(27)))
        assert rule.apply(unknown) is None

    def test_guard_errors_mean_no_match(self):
        rule = parse_rule("r: ?x + ?c:const => ?x where log2(?c) == 0")
        assert rule.apply(B(Op.ADD, x32, Const(0, 32))) is None  # log2(0) is undefined
        assert rule.apply(B(Op.ADD, x32, Const(1, 32))) == x32

    def test_power_of_two_multiply(self):
        rule = parse_rule(SHIFT)
        assert rule.apply(B(Op.MUL, x32, Const(8, 32))) == B(Op.LSL, x32, Const(3, 32))
        assert rule.apply(B(Op.MUL, x32, Const(6, 32))) is None
        assert not rule.shrinking  # x * 8 and x << 3 have the same size

    def test_sign_bit_rule_uses_w_in_the_replacement_and_guard(self):
        rule = parse_rule(SIGN)
        expr = B(Op.ASR, x32, Const(31, 8))
        assert rule.apply(expr) == UnaryOp(Op.NEG, B(Op.LSR, x32, Const(31, 8)), 32)
        assert rule.apply(B(Op.ASR, x32, Const(30, 8))) is None


class TestVerification:
    @pytest.mark.parametrize("text", [ROTATE, SHIFT, SIGN, "r: (?x + ?a:const) + ?b:const => ?x + (?a + ?b)",
                                      "r: ?x u>> ?k:const => 0 where ?k == W", "r: ?x & ?m:const => ?x where ?m == -1"])
    def test_correct_rules_pass(self, text):
        for width, result in verify_rule_widths(text, None, 500).items():
            if text.endswith("?k == W"):
                assert not result.equivalent  # an over-wide shift is not 0 on every architecture
                continue
            assert result.equivalent, (width, result.describe())

    @pytest.mark.parametrize("text", [
        "rotate: (?x << ?a:const) | (?x u>> ?b:const) => rol(?x, ?a) where ?a + ?b == W",  # ?a = 0 breaks it
        "r: ?x * ?c:const => ?x << log2(?c)",
        "r: ?x s>> ?k:const => -(?x u>> ?k) where ?k == W - 2",
    ])
    def test_wrong_rules_fail(self, text):
        assert any(not result.equivalent for result in verify_rule_widths(text, None, 500).values())

    def test_unsatisfiable_condition(self):
        result = verify_rule("r: ?x + ?c:const => ?x where ?c == 1, ?c == 2", 16, samples=100)
        assert not result.equivalent and "could not be satisfied" in result.reason
        exhaustive = verify_rule("r: ?c:const + 1 => 0 where ?c == 1, ?c == 2", 8, samples=100)
        assert not exhaustive.equivalent and exhaustive.exhaustive

    def test_solved_conditions(self):
        result = verify_rule("r: (?a:const + ?b:const) - ?c:const => 0 where ?a + ?b == ?c", 64, samples=300)
        assert result.equivalent and result.samples == 300
        xor = verify_rule("r: (?x ^ ?a:const) ^ ?b:const => ?x where (?a ^ ?b) == 0", 64, samples=300)
        assert xor.equivalent
        # C precedence: "?a ^ ?b == 0" is "?a ^ (?b == 0)", which does not imply ?a == ?b; the checker notices
        assert not verify_rule("r: (?x ^ ?a:const) ^ ?b:const => ?x where ?a ^ ?b == 0", 64, samples=300).equivalent
        sub = verify_rule("r: ?x + (?a:const - ?b:const) => ?x where ?a - ?b == 0", 32, samples=300)
        assert sub.equivalent
        left = verify_rule("r: ?x + (?a:const - ?b:const) => ?x where 0 == ?a - ?b", 32, samples=300)
        assert left.equivalent


class TestConstantReplacements:
    def test_always_folded_whatever_the_setting(self):
        rule = parse_rule("r: (?x + ?a:const) + ?b:const => ?x + (?a + ?b)")
        expr = B(Op.ADD, B(Op.ADD, x32, Const(3, 32)), Const(5, 32))
        assert RewriteEngine([rule], fold_constants=False).apply_all(expr) == B(Op.ADD, x32, Const(8, 32))
        assert rule.shrinking and is_shrinking(rule.pattern, rule.replacement)

    def test_meta_helpers(self):
        assert instantiate(parse_pattern("log2(?c:const) + popcount(?c) + pow2(?c)"), {"c": Const(8, 32)}, 32) == Const(5, 32)
        # an expression wildcard bound to a constant is not a constant part of the template
        assert instantiate(parse_pattern("log2(?c)"), {"c": Const(8, 32)}, 32) == UnaryOp(Op.LOG2, Const(8, 32), 32)
        assert instantiate(BinOp(Op.SUB, WidthRef(), Const(1)), {}, 16) == Const(15, 16)
        with pytest.raises(RuleError):
            instantiate(UnaryOp(Op.LOG2, WildConst("c")), {"c": Const(0, 32)}, 32)
        with pytest.raises(RuleError):
            instantiate(WidthRef(), {}, 0)
        assert instantiate(BinOp(Op.LSL, Const(1), Const(40)), {}, 32) == BinOp(Op.LSL, Const(1, 32), Const(40, 32), 32)

    def test_undefined_replacement_does_not_fire(self):
        rule = parse_rule("r: ?x + ?c:const => ?x << log2(?c)")
        assert rule.apply(B(Op.ADD, x32, Const(0, 32))) is None

    def test_evaluator_semantics(self):
        assert unary_value(Op.POPCOUNT, 0xF0F0, 16, 16) == 8
        assert unary_value(Op.LOG2, 0x80, 8, 8) == 7
        assert unary_value(Op.POW2, 64, 8, 8) == 1 and unary_value(Op.POW2, 0, 8, 8) == 0
        assert unary_value(Op.POW2, 6, 8, 8) == 0
        with pytest.raises(EvalError):
            unary_value(Op.LOG2, 0, 8, 8)
        assert unary_value(Op.BOOL_TO_INT, 5, 32, 8) == 1 and unary_value(Op.BOOL_TO_INT, 0x100, 32, 8) == 0
        guard = compile_expr(BinOp(Op.CMPE, WidthRef(), Const(32)), 32)
        assert guard(EvalEnv(width=32)) == 1

    def test_fold_constant_leaves_meta_ops_and_overwide_shifts(self):
        assert fold_constant(UnaryOp(Op.LOG2, Const(8, 32), 32)) is None
        assert fold_constant(UnaryOp(Op.LOG2, Const(8, 32), 32), strict=True) == Const(3, 32)
        assert fold_constant(UnaryOp(Op.LOG2, Const(0, 32), 32), strict=True) is None
        assert fold_constant(BinOp(Op.LSL, Const(1, 32), Const(32, 32), 32)) is None
        assert fold_constant(BinOp(Op.LSL, Const(1, 32), Const(31, 32), 32)) == Const(1 << 31, 32)

    def test_printing(self):
        assert format_expr(BinOp(Op.SUB, WidthRef(), Const(1))) == "W - 1"
        assert format_expr(UnaryOp(Op.LOG2, Const(8, 32), 32), widths=True) == "log2.d(8::32)"
        assert parse_expr("log2.d(8::32)") == UnaryOp(Op.LOG2, Const(8, 32), 32)


class TestStatementRoots:
    def test_store_rules_use_the_store_size_as_their_width(self):
        from il_rewrite.core.expr import Store

        rule = parse_rule("st: [?a].d = ?x & ?m:const => [?a].d = ?x where ?m == W - W - 1 @ 32")
        store = Store(Var("p", 64), B(Op.AND, x32, Const(0xFFFFFFFF, 32)), 4)
        assert rule.apply(store) == Store(Var("p", 64), x32, 4)
        assert rule.apply(Store(Var("p", 64), B(Op.AND, x32, Const(0xFFFF, 32)), 4)) is None
        wrong_size = Store(Var("p", 64), BinOp(Op.AND, Var("x", 16), Const(0xFFFF, 16), 16), 2)
        assert parse_rule("st: [?a].w = ?x & -1 => [?a].w = ?x @ 32").apply(wrong_size) is None
        assert all(result.equivalent for result in verify_rule_widths(rule, None, 200).values())

    def test_call_rules_see_w_as_64(self):
        from il_rewrite.core.expr import Call

        rule = parse_rule("cl: call(?f, ?c:const) => call(?f, 0) where ?c == W - 64")
        assert rule.apply(Call(Var("f", 64), [Const(0, 32)])) == Call(Var("f", 64), [Const(0, 32)])
        assert rule.apply(Call(Var("f", 64), [Const(5, 32)])) is None
