"""Width-restricted rules with literal constants, and widths at which a pattern cannot match.

Random 32- and 64-bit draws almost never hit ``x == 0xdeadbeef``; the checker
seeds its inputs with values derived from the rule's literals and solves
the rule's comparisons for one input (``_Inverter``).  A pattern whose width
is fixed by a sized operand is skipped ("does not apply") at other widths.
"""

from __future__ import annotations

import random

import pytest

from il_rewrite.core.equivalence import (
    _LITERAL_POINTS,
    _MAX_LITERALS,
    _MAX_SEEDERS,
    EquivalenceResult,
    _derived,
    _Inverter,
    _literal_bases,
    _seeders,
    forced_width,
    verify_rule,
    verify_rule_widths,
)
from il_rewrite.core.errors import EvalError
from il_rewrite.core.evaluate import EvalEnv, compile_expr
from il_rewrite.core.expr import BinOp, Call, Const, Load, Op, Opaque, Phi, Store, UnaryOp, Var
from il_rewrite.core.pattern import WildExpr, parse_pattern
from il_rewrite.core.report import render_test, render_verification
from il_rewrite.core.rewriter import RewriteEngine
from il_rewrite.core.ruleset import build_rule_set, make_guard

# The rules of the finding: plainly false, restricted to one width with '@'.
FALSE_WIDE_RULES = [
    ("?x == 0xdeadbeef => 0 @ 32", {"?x": 0xDEADBEEF}),
    ("(?x & 0xffff) == 0x1234 => 0 @ 32", None),
    ("(?x ^ 0x5a5a5a5a) == 0x12345678 => 0 @ 32", {"?x": 0x5A5A5A5A ^ 0x12345678}),
    ("(?x + 0x1000) u< 0x10 => 0 @ 32", None),
    ("?x * 0x12345 == 0x9876543 => 0 @ 32", None),
    ("?x == 0xdeadbeefcafe => 0 @ 64", {"?x": 0xDEADBEEFCAFE}),
]


def failure(text, samples=2000, seed=0):
    found = [result for result in verify_rule_widths(text, samples=samples, seed=seed).values() if not result.equivalent]
    return found[0] if found else None


def holds_for(text, result):
    """Evaluate both sides at the counterexample: they must really differ."""
    from il_rewrite.core.rewriter import parse_rule

    rule = parse_rule(text)
    env = dict(result.counterexample)
    lhs = compile_expr(rule.pattern, result.width)(EvalEnv(env, result.width))
    rhs = compile_expr(rule.replacement, result.width)(EvalEnv(env, result.width))
    return lhs, rhs


class TestLiteralSeeding:
    @pytest.mark.parametrize("text, expected", FALSE_WIDE_RULES)
    def test_false_width_restricted_rules_are_rejected(self, text, expected):
        result = failure(text)
        assert result is not None and not result.equivalent and "the two sides differ" in result.reason
        lhs, rhs = holds_for(text, result)
        assert lhs != rhs  # a real counterexample
        if expected is not None:
            assert result.counterexample_dict == expected

    @pytest.mark.parametrize("text, _", FALSE_WIDE_RULES)
    def test_rejection_does_not_depend_on_the_seed_or_sample_count(self, text, _):
        for seed in (1, 2, 12345):
            assert failure(text, samples=1, seed=seed) is not None

    @pytest.mark.parametrize("text", [
        "(?x * 0x12345 + 0x77) == 0x9876543 => 0 @ 32",
        "((?x ^ ?y) & 0xff00) == 0x1200 => 0 @ 32",
        "(?x u>> 4) == 0xabcdef0 => 0 @ 32",
        "(?x s>> 4) == 0x1234567 => 0 @ 32",
        "(?x << 4) == 0x12345670 => 0 @ 32",
        "(?x * 0x1000) == 0x12345000 => 0 @ 32",
        "(?x u/ 0x1000) == 0x12345 => 0 @ 32",
        "(?x | 0xff) == 0x123456ff => 0 @ 32",
        "rol(?x, 8) == 0x12345678 => 0 @ 32",
        "ror(?x, 8) == 0x12345678 => 0 @ 32",
        "~?x == 0x12345678 => 0 @ 32",
        "-?x == 0x12345678 => 0 @ 32",
        "(?x + ?y) == 0x12345678 => 0 @ 32",
        "zx.q(?x::32) == 0x12345678 => 0 @ 64",
        "low.d(?x::64) == 0x12345678 => 0 @ 32",
        "sx.q(?x::32) == 0xffffffff87654321 => 0 @ 64",
        "?x + bool_to_int(?y == 0x1234567) => ?x @ 32",
        "(?x s< 0x7ffffff0) | (?x s> 0x7ffffff4) => 1 @ 32",
        "(?x u> 0xfffffff0) => 0 @ 32",
        "((?x - 0x1234) u<= 0x10) => 0 @ 32",
        "?x == 0x1234 => 0 @ 16",
    ])
    def test_solved_comparisons_find_counterexamples(self, text):
        result = failure(text, samples=50)
        assert result is not None
        lhs, rhs = holds_for(text, result)
        assert lhs != rhs

    @pytest.mark.parametrize("text", [
        "(?x & 0xff) u< 0x100 => 1 @ 32",
        "(?x * ?x) == 0x12345678 => 0 @ 32",  # 8 mod 16 is not a square
        "(?x == 0x5) & (?x == 0x6) => 0 @ 32",
        "?x - 0x1234 => ?x + 0xffffedcc @ 32",
        "(?x | 1) != 0 => 1 @ 64",
        "(?x ^ 0x5a5a5a5a) ^ 0x5a5a5a5a => ?x @ 32",
    ])
    def test_true_rules_still_pass_and_report_the_literal_pass(self, text):
        result = next(iter(verify_rule_widths(text, samples=300).values()))
        assert result.equivalent and not result.vacuous
        assert result.literal > 0
        assert "assignments built from the rule's constants" in result.describe()

    def test_rules_without_literals_or_comparisons_skip_the_pass(self):
        result = verify_rule("(?x ^ ?y) ^ ?z => ?x ^ (?y ^ ?z)", 32, samples=100)
        assert result.equivalent and result.literal == 0
        assert "constants" not in result.describe()

    def test_describe_lists_every_extra_pass(self):
        both = EquivalenceResult(True, 32, 10, small=16, literal=7)
        assert both.describe() == ("equivalent at 32 bits (on 10 samples, 16 small-value combinations and "
                                   "7 assignments built from the rule's constants)")
        only = EquivalenceResult(True, 32, 10, literal=3)
        assert only.describe() == "equivalent at 32 bits (on 10 samples and 3 assignments built from the rule's constants)"
        assert EquivalenceResult(True, 8, 256, exhaustive=True, literal=3).describe() == "equivalent at 8 bits (exhaustively)"

    def test_constant_wildcard_constraints_are_respected(self):
        # ?d is the complement of ?c and ?m fits 8 bits: the literal pass must keep both constraints.
        assert verify_rule("(?x & ?c:const) | (?x & ?d:const{complement ?c}) => ?x", 32, samples=200).equivalent
        assert verify_rule("(?x & ?m:const{mask 8}) u< 0x100 => 1 @ 32", 32, samples=200).equivalent
        assert not verify_rule("(?x & ?m:const{mask 8}) u< 0x80 => 1 @ 32", 32, samples=50).equivalent
        assert verify_rule("?x + ?c:const{eq 0x1234} => ?x + 0x1234 @ 32", 32, samples=200).equivalent
        wrong = verify_rule("?x == ?c:const{eq 0x12345678} => 0 @ 32", 32, samples=50)
        assert not wrong.equivalent and wrong.counterexample_dict == {"?x": 0x12345678, "?c": 0x12345678}

    def test_complement_partners_follow_seeded_values(self):
        text = "((?x & ?c:const) | (?x & ?d:const{complement ?c})) + 0x1234 => ?x + 0x1234 @ 32"
        result = verify_rule(text, 32, samples=100)
        assert result.equivalent and result.literal > 0
        wrong = verify_rule("(?x & ?c:const) + ?d:const{complement ?c} == 0x12345678 => 0 @ 32", 32, samples=50)
        assert not wrong.equivalent
        values = wrong.counterexample_dict
        assert values["?d"] == ~values["?c"] & 0xFFFFFFFF

    def test_comparisons_with_uninterpreted_or_undefined_operands(self):
        # The other operand cannot be evaluated outside a sample (a load) or is undefined (a division by zero).
        loaded = verify_rule("?x == [?a].d + 0x1234 => 0 @ 32", 32, samples=200)
        assert not loaded.equivalent and loaded.lhs == 1 and loaded.rhs == 0
        assert not verify_rule("?x == call(?f, ?y) => 0 @ 64", 64, samples=200).equivalent
        assert not verify_rule("?x == call(?f, ?y) ^ 0x5a => 0 @ 64", 64, samples=200).equivalent
        assert verify_rule("(?x == ?y u/ ?z) => (?y u/ ?z == ?x) @ 32", 32, samples=200).equivalent
        assert not verify_rule("(?x == ?y u/ ?z) | 1 => 1 @ 32", 32, samples=200).equivalent  # hides x / 0
        assert verify_rule("[?a].d == 0x1234 => [?a].d == 0x1234 @ 32", 32, samples=50).equivalent

    def test_many_inputs_fall_back_to_one_input_at_a_time(self):
        text = "(?a ^ 0x1111) + (?b ^ 0x2222) + (?c ^ 0x3333) == 0xdeadbeef => 0 @ 32"
        result = verify_rule(text, 32, samples=20)
        assert not result.equivalent
        lhs, rhs = holds_for(text, result)
        assert lhs != rhs
        true = verify_rule("(?a ^ 0x1111) + (?b ^ 0x2222) + (?c ^ 0x3333) => (?c ^ 0x3333) + (?b ^ 0x2222) + "
                           "(?a ^ 0x1111) @ 32", 32, samples=20)
        assert true.equivalent and 0 < true.literal <= _LITERAL_POINTS

    def test_guards_with_literals(self):
        assert not verify_rule("?x == ?c:const => 0 where ?c == 0x1234", 32, samples=50).equivalent
        assert verify_rule("?x u% ?c:const => ?x & (?c - 1) where pow2(?c) == 1", 32, samples=200).equivalent


class TestDerivedValues:
    def test_bases_are_distinct_and_capped(self):
        sides = [parse_pattern(" + ".join(f"(?x ^ {value})" for value in range(1, 40)))]
        bases = _literal_bases(sides, 32)
        assert len(bases) == _MAX_LITERALS and len(set(bases)) == _MAX_LITERALS
        assert _literal_bases([parse_pattern("?x + 5 + 5")], 32) == ((5, 32),)
        assert _literal_bases([parse_pattern("?x + ?y")], 32) == ()

    def test_derived_values(self):
        values = set(_derived(((0xDEADBEEF, 32), (0x10, 32)), 32))
        m = 0xFFFFFFFF
        for expected in (0xDEADBEEF, 0xDEADBEF0, 0xDEADBEEE, ~0xDEADBEEF & m, -0xDEADBEEF & m,
                         0xDEADBEEF ^ 0x10, (0xDEADBEEF + 0x10) & m, (0xDEADBEEF - 0x10) & m, (0x10 - 0xDEADBEEF) & m):
            assert expected in values
        assert all(0 <= value <= m for value in values)

    def test_narrow_literals_are_sign_extended_for_wide_inputs(self):
        values = set(_derived(((0x80, 8),), 64))
        assert 0x80 in values and 0xFFFFFFFFFFFFFF80 in values
        assert set(_derived(((0x7F, 8),), 64)) >= {0x7F, 0x80, 0x7E}


def inverter(width=32, seed=0):
    return _Inverter(width, random.Random(seed))


def solve(text, target, width=32, values=None, seed=0):
    node = parse_pattern(text)
    concrete = _sized(node, width)
    found = inverter(width, seed).solve(concrete, target, EvalEnv(values or {}, width))
    if found is not None:
        key, value = found
        env = dict(values or {})
        env[key] = value
        assert compile_expr(concrete, width)(EvalEnv(env, width)) == target & ((1 << width) - 1)
    return found


def _sized(node, width):
    """Give every node without a width ``width`` (the concretizer does this for real checks)."""
    if isinstance(node, WildExpr):
        return WildExpr(node.name, node.width or width)
    if isinstance(node, Var):
        return Var(node.name, node.width or width)
    if isinstance(node, Const):
        return Const(node.value, node.width or width)
    if isinstance(node, BinOp):
        right = _sized(node.right, width)
        return BinOp(node.op, _sized(node.left, width), right, node.width or width)
    if isinstance(node, UnaryOp):
        if node.op in (Op.SX, Op.ZX, Op.LOW_PART, Op.BOOL_TO_INT):
            return UnaryOp(node.op, _sized(node.expr, node.expr.width or width), node.width or width)
        return UnaryOp(node.op, _sized(node.expr, width), node.width or width)
    return node


class TestInverter:
    @pytest.mark.parametrize("text, target", [
        ("?x + 0x1000", 0x10),
        ("0x1000 - ?x", 0x10),
        ("?x - 0x1000", 0x10),
        ("?x ^ 0x5a5a5a5a", 0x12345678),
        ("~?x", 5),
        ("-?x", 5),
        ("?x * 0x12345", 0x9876543),
        ("?x * 0x1000", 0x12345000),
        ("(?x & 0xffff)", 0x1234),
        ("(?x | 0xff)", 0x123456FF),
        ("?x << 4", 0x12345670),
        ("?x u>> 4", 0x0ABCDEF0),
        ("?x s>> 4", 0x01234567),
        ("?x << 0", 7),
        ("?x u>> 0", 7),
        ("rol(?x, 8)", 0x12345678),
        ("ror(?x, 8)", 0x12345678),
        ("rol(?x, 32)", 0x12345678),
        ("?x u/ 0x1000", 0x12345),
        ("(?x + 0x10) * 3", 0x77),
        ("?x + ?y", 0x1234),
        # Signed division and remainders, on either side.
        ("?x s/ 3", 1),
        ("?x s/ 3", -7),
        ("?x s/ -3", 5),
        ("0x1000 s/ ?x", 0x10),
        ("-0x1000 s/ ?x", 7),
        ("0x10 s/ ?x", 0),
        ("?x u% 3", 1),
        ("?x u% 0x1000", 0x123),
        ("0x10 u% ?x", 0x10),
        ("0x12345678 u% ?x", 5),
        ("0x12345678 u/ ?x", 0x1234),
        ("0x10 u/ ?x", 0),
        ("?x s% 0x100", -5),
        ("?x s% -7", 3),
        ("?x s% 7", 0),
        ("-0x1000 s% ?x", -0x10),
        ("0x1000 s% ?x", 0x1000),
        # Products of a symbol with itself: square roots modulo 2**32.
        ("?x * ?x", 0x10000),
        ("?x * ?x", 0x10001),
        ("?x * ?x", 0),
        ("?x * ?x", 1),
        ("(?x + 3) * (?x + 3)", 0x900),
    ])
    def test_solutions_are_exact(self, text, target):
        found = solve(text, target, values={"?y": 0x99, "?x": 0})
        assert found is not None and found[0] in ("?x", "?y")

    def test_extensions(self):
        node = UnaryOp(Op.ZX, WildExpr("x", 32), 64)
        assert solve_node(node, 0x12345678, 64) == ("?x", 0x12345678)
        assert solve_node(node, 1 << 40, 64) is None  # a zero extension never sets the high half
        sx = UnaryOp(Op.SX, WildExpr("x", 32), 64)
        assert solve_node(sx, 0xFFFFFFFF87654321, 64) == ("?x", 0x87654321)
        low = UnaryOp(Op.LOW_PART, WildExpr("x", 64), 32)
        key, value = solve_node(low, 0x12345678, 32)
        assert key == "?x" and value & 0xFFFFFFFF == 0x12345678
        same = UnaryOp(Op.LOW_PART, WildExpr("x", 32), 32)
        assert solve_node(same, 9, 32) == ("?x", 9)
        boolean = UnaryOp(Op.BOOL_TO_INT, WildExpr("x", 32), 32)
        assert solve_node(boolean, 0, 32) == ("?x", 0)
        assert solve_node(boolean, 1, 32)[1] != 0
        assert solve_node(boolean, 2, 32) is None
        assert solve_node(UnaryOp(Op.POPCOUNT, WildExpr("x", 32), 32), 3, 32) is None

    @pytest.mark.parametrize("text, target", [
        ("(?x & 0xff)", 0x100),  # bits outside the mask
        ("(?x | 0xff)", 0x1200),  # the mask bits must be set
        ("?x * 0", 5),
        ("?x * 4", 6),  # an odd target is not a multiple of 4
        ("?x u/ 0", 1),
        ("?x u/ 0x10", 0x10000000),  # the quotient cannot be that large
        ("?x << 4", 0x12345678),  # low bits of the target set
        ("?x s/ 0", 1),
        ("?x u% 3", 5),  # a remainder is smaller than the divisor
        ("?x s% 3", 3),
        ("?x s% 0", 0),
        ("0x10 u% ?x", 0x11),  # x u% k never exceeds the dividend
        ("0x10 u% ?x", 9),  # no divisor of 7 exceeds 9
        ("0xffffffff u/ ?x", 0),  # nothing exceeds the dividend
        ("0x80000000 s/ ?x", 0),  # no magnitude exceeds |INT_MIN|
        ("?x s/ 0x10000", 0x10000),  # the product does not fit
        ("?x * ?x", 2),  # 2 is not a square modulo 2**32
        ("?x * ?x", 3),
        ("?x * ?x", 0x80),  # an odd power of two
        ("5 + 7", 12),  # nothing to solve for
        ("(?x == 3) + 1", 2),  # a nested comparison is not inverted
    ])
    def test_unsolvable_targets(self, text, target):
        assert solve(text, target) is None

    def test_shift_by_the_width_or_more(self):
        node = BinOp(Op.LSL, WildExpr("x", 32), Const(40, 8), 32)
        assert solve_node(node, 0, 32) is None
        amount = BinOp(Op.LSL, Const(1, 32), WildExpr("n", 8), 32)
        found = _Inverter(32, random.Random(0)).solve(amount, 4, EvalEnv({"?n": 2}, 32))
        assert found is None  # the amount is not solved for

    def test_both_operands_symbolic(self):
        node = _sized(parse_pattern("?x + ?y"), 32)
        keys = set()
        for seed in range(20):
            found = _Inverter(32, random.Random(seed)).solve(node, 7, EvalEnv({"?x": 1, "?y": 2}, 32))
            keys.add(found[0])
        assert keys == {"?x", "?y"}

    def test_variables_and_caches(self):
        inv = inverter()
        node = BinOp(Op.ADD, Var("eax", 32), Const(1, 32), 32)
        assert inv.solve(node, 0, EvalEnv({}, 32)) == ("eax", 0xFFFFFFFF)
        assert inv.symbolic(node) and not inv.symbolic(Const(1, 32))
        assert inv.value(node, EvalEnv({"eax": 1}, 32)) == 2
        assert inv.value(node, EvalEnv({"eax": 5}, 32)) == 6
        assert inv.solve(Opaque("t", 32), 1, EvalEnv({}, 32)) is None

    def test_seeders_are_capped(self):
        many = " | ".join(f"bool_to_int(?x == {value})" for value in range(1, 30))
        node = _sized(parse_pattern(many), 32)
        found = _seeders([node], inverter())
        assert len(found) == _MAX_SEEDERS
        assert _seeders([_sized(parse_pattern("?x + 1"), 32)], inverter()) == ()
        constant = _seeders([_sized(parse_pattern("(?x == 3)"), 32)], inverter())
        assert len(constant) == 1  # the constant side is never solved for


def solve_node(node, target, width):
    return _Inverter(width, random.Random(0)).solve(node, target, EvalEnv({}, width))


class TestNonlinearComparisons:
    """Comparisons whose operands repeat a symbol, divide or take a remainder are solved too."""

    @pytest.mark.parametrize("text", [
        "(?x * ?x) == 0x10000 => 0 @ 32",  # only x = 0x100 * u with u*u == 1 (mod 2**16) hits it
        "(?x * ?x) == 0x10000 => 0 @ 64",
        "(?x * ?x) == 0x9 => 0 @ 64",
        "(?x * (?x + 1)) == 0x12345672 => 0 @ 32",  # solved bit by bit
        "((?x * ?x) + ?x) == 0x2468ace0 => 0 @ 32",
        "(eax * (eax + 1)) == 0x12345672 => 0 @ 32",  # a literal variable is searched for like a wildcard
        "?x u% 0x1000 == 0x123 => 0 @ 32",
        "?x s/ 0x1000 == 0x123 => 0 @ 32",
        "?x s% 0x100 == -5 => 0 @ 32",
        "(0x12345678 u% (?x | 1)) == 5 => 0 @ 32",
        "(0x12345678 s/ (?x | 1)) == 0x1234 => 0 @ 32",
        "(0x12345678 s% (?x | 1)) == 0x10 => 0 @ 64",
    ])
    def test_false_rules_are_rejected_with_real_counterexamples(self, text):
        for seed in (0, 1, 7):
            result = failure(text, samples=1, seed=seed)
            assert result is not None and "the two sides differ" in result.reason
            lhs, rhs = holds_for(text, result)
            assert lhs != rhs

    @pytest.mark.parametrize("text", [
        "((?x * ?x) & 3) == 2 => 0 @ 32",  # squares are 0 or 1 modulo 4
        "((?x * ?x) & 7) == 5 => 0 @ 64",
        "(?x * (?x + 1)) == 0x12345671 => 0 @ 32",  # x * (x + 1) is even
        "(?x u% 0x10) == 0x10 => 0 @ 32",
    ])
    def test_true_nonlinear_rules_still_pass(self, text):
        result = next(iter(verify_rule_widths(text, samples=300).values()))
        assert result.equivalent and not result.vacuous and result.literal > 0

    def test_lift_solves_repeated_symbols(self):
        inv = inverter()
        node = _sized(parse_pattern("?x * (?x + 1)"), 32)
        target = Const(0x12345672, 32)
        value, left = inv.lift(node, target, 0, EvalEnv({"?x": 0}, 32), "?x", 32, 4096)
        assert value is not None and 0 < left < 4096
        assert value * (value + 1) & 0xFFFFFFFF == 0x12345672
        # x * (x + 1) is always even: the search fails, and quickly (pruned on the low bit).
        value, left = inv.lift(node, Const(1, 32), 0, EvalEnv({"?x": 0}, 32), "?x", 32, 4096)
        assert value is None and left > 4000

    def test_lift_respects_its_budget_and_narrow_symbols(self):
        inv = inverter()
        node = _sized(parse_pattern("?x * ?x"), 32)
        assert inv.lift(node, Const(0x10000, 32), 0, EvalEnv({"?x": 0}, 32), "?x", 32, 3) == (None, 0)
        # An 8-bit symbol compared at 32 bits: every bit is fixed before the full check.
        zx = UnaryOp(Op.ZX, WildExpr("x", 8), 32)
        value, _ = inv.lift(zx, Const(0x7F, 32), 1, EvalEnv({}, 32), "?x", 8, 4096)
        assert value == 0x80
        assert inv.lift(zx, Const(0x100, 32), 0, EvalEnv({}, 32), "?x", 8, 4096)[0] is None
        # A wide symbol compared through its low part: the bits above the comparison are drawn at random.
        low = UnaryOp(Op.LOW_PART, WildExpr("x", 64), 16)
        value, _ = inv.lift(low, Const(0x1234, 16), 0, EvalEnv({}, 32), "?x", 64, 4096)
        assert value is not None and value & 0xFFFF == 0x1234

    def test_lift_treats_undefined_values_as_dead_ends(self):
        inv = inverter()
        node = _sized(parse_pattern("?x u/ 0"), 32)
        assert inv.lift(node, Const(0x10, 32), 0, EvalEnv({}, 32), "?x", 32, 4096) == (None, 4094)  # both bits fail
        # Not a function of the low bits: the search is only a heuristic there, but what it finds is exact.
        node = _sized(parse_pattern("0x10 u/ ?x"), 32)
        value, _ = inv.lift(node, Const(0x10, 32), 0, EvalEnv({}, 32), "?x", 32, 4096)
        assert value == 1

    def test_sampler_budget_for_bit_searches(self):
        from il_rewrite.core import equivalence
        from il_rewrite.core.rewriter import parse_rule

        rule = parse_rule("((?x * ?x) & 3) == 2 => 0 @ 32")
        plan = equivalence._plan(rule, 0, 32, ())
        context = equivalence._Context(rule, plan, 32, 10, 0)
        sampler = context.sampler
        solved, other = sampler.seeders[0]
        assert not sampler.seed({"?x": 0}, solved, other, 0)
        assert 0 < sampler.lift_budget < equivalence._LIFT_BUDGET
        sampler.lift_budget = 0
        assert sampler._lift({"?x": 0}, solved, other, 0) is None
        # The walk's own candidate is used when it is exact; otherwise the search runs.
        square = parse_rule("(?x * ?x) == 0x10000 => 0 @ 32")
        context = equivalence._Context(square, equivalence._plan(square, 0, 32, ()), 32, 10, 0)
        point = {"?x": 0}
        assert context.sampler.seed(point, *context.sampler.seeders[0], 0)
        assert point["?x"] ** 2 & 0xFFFFFFFF == 0x10000
        assert context.sampler.lift_budget == equivalence._LIFT_BUDGET  # solved by the square root, no search

    def test_square_roots_are_complete_at_small_widths(self):
        inv = inverter()
        for width in range(1, 11):
            m = (1 << width) - 1
            squares = {x * x & m for x in range(1 << width)}
            for target in range(1 << width):
                root = inv._square_root(target, width)
                assert (root is not None) == (target in squares)
                assert root is None or root * root & m == target

    @pytest.mark.parametrize("op", [Op.DIVU, Op.DIVS, Op.MODU, Op.MODS])
    @pytest.mark.parametrize("left", [True, False])
    def test_divisions_are_complete_at_six_bits(self, op, left):
        from il_rewrite.core.evaluate import binary_value

        inv = inverter(6)

        def apply(x, k):
            try:
                return binary_value(op, x, k, 6) if left else binary_value(op, k, x, 6)
            except EvalError:
                return None

        for k in range(64):
            reachable = {apply(x, k) for x in range(64)}
            for target in range(64):
                found = inv._binary(op, target, k, 6, left)
                assert (found is not None) == (target in reachable), (k, target)
                assert found is None or apply(found & 63, k) == target


class TestEngineIntegration:
    def test_false_rule_is_rejected_at_load_and_never_fires(self):
        rule_set = build_rule_set([], ["bad: ?x == 0xdeadbeef => 0 @ 32"], samples=2000)
        assert not rule_set.rules
        assert "rejected: NOT equivalent at 32 bits" in rule_set.issues[0].message
        assert "0xdeadbeef" in rule_set.issues[0].message
        unchecked = build_rule_set([], ["bad: ?x == 0xdeadbeef => 0 @ 32"], verify=False)
        expr = BinOp(Op.OR, BinOp(Op.CMPE, Var("eax", 32), Const(0xDEADBEEF, 32), 32), Const(0, 32), 32)
        engine = RewriteEngine(build_rule_set(["opaque_predicates"]).rules, guard=make_guard(rule_set))
        assert engine.simplify(expr).expr == BinOp(Op.CMPE, Var("eax", 32), Const(0xDEADBEEF, 32), 32)
        assert unchecked.rules  # without verification the user takes responsibility

    def test_lazy_guard_blocks_false_rule_at_unverified_width(self):
        from il_rewrite.core.guard import RuleGuard
        from il_rewrite.core.rewriter import parse_rule

        rule = parse_rule("bad: ?x == 0xdeadbeef => 0")
        guard = RuleGuard(samples=300)
        assert guard.allows(rule, 0, 32, ()) is False
        assert guard.allows(rule, 0, 64, ()) is False
        engine = RewriteEngine([rule], guard=guard)
        expr = BinOp(Op.CMPE, Var("eax", 32), Const(0xDEADBEEF, 32), 32)
        assert engine.simplify(expr).expr == expr


class TestForcedWidth:
    @pytest.mark.parametrize("text, width", [
        ("?x::32 & 0xffffffff", 32),
        ("?x::32 + 0", 32),
        ("0 + ?x::32", 32),
        ("zx.q(?x) & 0xffffffff", 64),
        ("sx.q(?x) & 0xff", 64),
        ("~zx.q(?x)", 64),
        ("?x << ?n::8", 0),  # a shift amount is free
        ("zx.q(?x::32)", 64),
        ("zx(?x::32)", 0),  # an extension operand is free
        ("(?x::16 == ?y) + ?z", 0),  # a nested comparison is a boolean
        ("?x::16 == ?y", 16),  # at the root, the operand width
        ("?x + ?y", 0),
        ("[?a].d", 32),
        ("[?a]", 0),
        ("call(?f, ?x::32)", 0),
    ])
    def test_values(self, text, width):
        assert forced_width(parse_pattern(text)) == width

    def test_store_and_phi(self):
        assert forced_width(Store(WildExpr("a"), WildExpr("x"), 4)) == 0
        assert forced_width(Phi([Var("a", 0), Var("b", 16)])) == 16
        assert forced_width(Load(Var("p", 64), 0)) == 0
        assert forced_width(Call(Var("f", 64), [Var("a", 32)])) == 0

    @pytest.mark.parametrize("text, applies", [
        ("?x::32 & 0xffffffff => ?x", (32,)),
        ("?x::32 + 0 => ?x", (32,)),
        ("zx.q(?x::32) & 0xffffffff => zx.q(?x)", (64,)),
        ("sx.q(?x) & 0xff => zx.q(low.b(?x))", (64,)),
    ])
    def test_valid_sized_rules_are_accepted(self, text, applies):
        rule_set = build_rule_set([], [text], samples=500)
        assert not rule_set.issues and len(rule_set.rules) == 1
        results = dict(rule_set.entries[0].verification)
        for width, result in results.items():
            assert result.equivalent
            if width in applies:
                assert not result.vacuous and result.checked
            else:
                assert result.vacuous and "cannot match an expression of this width" in result.describe()
                assert result.describe().startswith(f"does not apply at {width} bits")

    def test_zero_extension_of_a_free_operand_is_still_rejected_where_it_matches(self):
        rule_set = build_rule_set([], ["zx.q(?x) & 0xffffffff => zx.q(?x)"], samples=500)
        assert not rule_set.rules
        message = rule_set.issues[0].message
        assert "NOT equivalent at 64 bits" in message and "the two sides differ" in message

    def test_mismatched_replacement_width_is_still_reported(self):
        result = verify_rule("?x::32 + 0 => zx.q(?x)", 32)
        assert not result.equivalent and "the pattern yields 32 bits but the replacement yields 64" in result.reason
        assert verify_rule("?x::32 + 0 => zx.q(?x)", 64).vacuous

    def test_comparison_root(self):
        assert verify_rule("?x::16 == ?x => 1", 32).vacuous
        assert verify_rule("?x::16 == ?x => 1", 16).equivalent and not verify_rule("?x::16 == ?x => 1", 16).vacuous

    def test_explicit_slots_still_report_impossible_signatures(self):
        result = verify_rule("?x::32 + 0 => ?x", 64, slots=())
        assert result.vacuous

    def test_guard_verifies_matches_at_their_real_width(self):
        rule_set = build_rule_set([], ["m: ?x::32 & 0xffffffff => ?x"], samples=300)
        engine = RewriteEngine(rule_set.rules, guard=make_guard(rule_set))
        expr = BinOp(Op.AND, Var("eax", 32), Const(0xFFFFFFFF, 32), 32)
        assert engine.simplify(expr).expr == Var("eax", 32)
        wide = BinOp(Op.AND, Var("rax", 64), Const(0xFFFFFFFF, 64), 64)
        assert engine.simplify(wide).expr == wide  # cannot match: ?x is 32-bit


class TestReports:
    def test_verification_report_lists_widths_that_do_not_apply(self):
        results = verify_rule_widths("?x::32 & 0xffffffff => ?x", samples=200)
        markdown, text = render_verification("V", [("m", "m: ?x::32 & 0xffffffff => ?x", results)])
        assert "0 failed" in markdown and "| pass |" in markdown
        assert "equivalent at 32 bits (200 samples); cannot match at 8, 16, 64 bits" in text

    def test_nothing_applies(self):
        results = verify_rule_widths("?x::32 & 0xffffffff => ?x", widths=(8, 16), samples=200)
        _, text = render_verification("V", [("m", "m", results)])
        assert "the rule cannot match at 8, 16 bits (nothing to check)" in text

    def test_test_a_rule_passes_sized_rules(self):
        results = verify_rule_widths("zx.q(?x::32) & 0xffffffff => zx.q(?x)", samples=200)
        _, text = render_test("Test", "t", results, [])
        assert "Verification pass: equivalent at 64 bits (200 samples); cannot match at 8, 16, 32 bits." in text
        assert "FAIL" not in text


class TestSaltedUninterpretedValues:
    def test_same_salt_same_values(self):
        one, two = EvalEnv({}, 32, salt=7), EvalEnv({}, 32, salt=7)
        assert one.load(0x10, 4) == two.load(0x10, 4)
        assert one.call(0x400, (1, 2)) == two.call(0x400, (1, 2))
        assert one.opaque_value("t", "x") == two.opaque_value("t", "x")
        assert one.fresh("?q") == two.fresh("?q")
        assert all(0 <= value < 1 << 32 for value in (one.load(0x10, 4), one.call(0x400, (1, 2))))

    def test_inputs_and_salts_are_distinguished(self):
        env = EvalEnv({}, 64, salt=1)
        assert env.call(0x400, (1,)) != env.call(0x400, (2,))
        assert env.load(0x10, 4) != env.load(0x11, 4)
        assert env.load(0x10, 4) != env.load(0x10, 8)
        assert env.opaque_value("t", "a") != env.opaque_value("t", "b")
        assert EvalEnv({}, 64, salt=2).load(0x10, 4) != env.load(0x10, 4)

    def test_reset_sets_and_clears_the_salt(self):
        env = EvalEnv({}, 32, salt=3)
        first = env.load(0, 4)
        env.reset(0, 3)
        assert env.salt == 3 and env.load(0, 4) == first
        env.reset()
        assert env.salt is None
        with pytest.raises(EvalError, match="no value for memory at 0x0"):
            env.load(0, 4)  # no salt and no rng: no value

    def test_uninterpreted_soundness_is_kept(self):
        assert not verify_rule("[?a].d ^ [?b].d => 0", 32, samples=300).equivalent
        assert verify_rule("[?a].d ^ [?a].d => 0", 32, samples=300).equivalent
        assert not verify_rule("call(?f, ?x) == call(?f, ?y) => 1 @ 64", 64, samples=300).equivalent
        assert verify_rule("call(?f, ?x) == call(?f, ?x) => 1 @ 64", 64, samples=300).equivalent
