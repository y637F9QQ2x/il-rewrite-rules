"""Canonical forms: width consistency, associative chains, low-part narrowing, pattern spellings, booleans."""

from __future__ import annotations

import random

import pytest

from il_rewrite.core.canonical import (
    MIRRORED,
    NARROW_RULE_NAME,
    chain_length,
    flatten,
    has_low_part,
    is_comparison,
    is_consistent,
    narrow,
    pattern_variants,
    rebuild,
)
from il_rewrite.core.equivalence import verify_rule_widths
from il_rewrite.core.errors import ExprError
from il_rewrite.core.evaluate import EvalEnv, compile_expr
from il_rewrite.core.expr import BinOp, Call, Const, Expr, Load, Op, Phi, Store, UnaryOp, Var
from il_rewrite.core.matcher import Matcher
from il_rewrite.core.pattern import parse_expr, parse_pattern
from il_rewrite.core.printer import format_expr
from il_rewrite.core.rewriter import RewriteEngine, instantiate, parse_rule
from il_rewrite.core.rule_packs import DEFAULT_PACKS, PACK_NAMES, load_packs


def w(text, width=32):
    """Concrete expression with every node at ``width`` bits."""
    def fix(node):
        children = [fix(child) for child in node.children()]
        if isinstance(node, Var):
            return Var(node.name, width)
        if isinstance(node, Const):
            return Const(node.value, width)
        if isinstance(node, BinOp):
            return BinOp(node.op, children[0], children[1], width)
        if isinstance(node, UnaryOp):
            return UnaryOp(node.op, children[0], width)
        return node.with_children(children) if children else node
    return fix(parse_expr(text))


a, b, c = Var("a", 32), Var("b", 32), Var("c", 32)
A, B = Var("a", 64), Var("b", 64)


class TestConsistency:
    def test_consistent_trees(self):
        assert is_consistent(w("a + b * c"))
        assert is_consistent(BinOp(Op.LSL, a, Const(3, 8), 32))  # shift amounts are free
        assert is_consistent(UnaryOp(Op.ZX, Var("x", 8), 32))
        assert is_consistent(BinOp(Op.OR, BinOp(Op.CMPE, a, b, 32), Const(0, 8), 8))  # booleans adapt
        assert is_consistent(Store(A, a, 4)) and is_consistent(Phi([a, a]))
        assert is_consistent(BinOp(Op.ADD, Var("u"), a, 32))  # unknown widths are allowed

    @pytest.mark.parametrize("expr", [
        BinOp(Op.ADD, Var("x", 8), a, 32),
        BinOp(Op.ADD, a, Var("x", 8), 32),
        UnaryOp(Op.NOT, Var("x", 8), 32),
        Store(A, Var("x", 8), 4),
        BinOp(Op.CMPE, a, Var("x", 8), 32),
        UnaryOp(Op.NEG, Var("x", 16), 32),
    ])
    def test_inconsistent_trees(self, expr):
        assert not is_consistent(expr)

    def test_is_comparison(self):
        assert is_comparison(BinOp(Op.CMPULT, a, b, 32)) and not is_comparison(a)


class TestChains:
    def test_flatten_and_rebuild(self):
        expr = w("(a + (b + c)) + (a + 1)")
        operands = flatten(expr)
        assert operands == [a, b, c, a, Const(1, 32)]
        assert rebuild(Op.ADD, operands, 32) == w("(((a + b) + c) + a) + 1")
        assert flatten(a) == [a] and flatten(w("a - b")) == [w("a - b")]
        mixed = BinOp(Op.ADD, BinOp(Op.ADD, Var("x", 16), Var("y", 16), 16), Var("z", 32), 32)
        assert len(flatten(mixed)) == 2  # a chain stops at a node of another width
        with pytest.raises(ExprError):
            rebuild(Op.ADD, [], 32)

    def test_chain_length_of_patterns(self):
        assert chain_length(parse_pattern("(?a + ?b) + ?c")) == 3
        assert chain_length(parse_pattern("?a * (?b + ?c)")) == 2
        assert chain_length(parse_pattern("?a - ?b")) == 1


class TestAssociativeMatching:
    def test_permutations_inside_a_pattern(self):
        pattern = parse_pattern("(?x + ?y) + 5")
        regrouped = w("b + (5 + a)")
        assert Matcher(pattern).match(regrouped) is None  # structural matching keeps the grouping
        found = Matcher(pattern, associative=True).match(regrouped)
        assert found in ({"x": b, "y": a}, {"x": a, "y": b})
        assert Matcher(pattern, commutative=False, associative=True).match(regrouped) is None

    def test_repeated_wildcards_across_a_chain(self):
        pattern = parse_pattern("(?x & ?y) + ((?x ^ ?y) + (?x & ?y))")
        assert Matcher(pattern, associative=True).match(w("(a ^ b) + ((a & b) + (a & b))")) is not None
        assert Matcher(pattern, associative=True).match(w("(a ^ b) + ((a & b) + (a & c))")) is None

    def test_engine_matches_part_of_a_longer_chain(self):
        engine = RewriteEngine(load_packs(DEFAULT_PACKS))
        result = engine.simplify(w("((a ^ b) + c) + 2 * (a & b)"))
        assert result.expr == w("(a + b) + c") and result.rules_applied == ("mba_identities.add_from_xor_and",)
        far_apart = engine.simplify(w("(((a ^ b) + c) + a) + 2 * (a & b)"))
        assert far_apart.expr == w("((a + b) + c) + a")
        assert RewriteEngine(load_packs(DEFAULT_PACKS), associative=False).simplify(w("((a ^ b) + c) + 2 * (a & b)")).changed is False

    def test_long_chains_are_left_alone(self):
        engine = RewriteEngine(load_packs(DEFAULT_PACKS))
        terms = " + ".join(f"v{i}" for i in range(10))
        assert not engine.simplify(w(terms)).changed

    def test_subchain_search_respects_the_step_budget(self):
        engine = RewriteEngine(load_packs(DEFAULT_PACKS), max_steps=1)
        result = engine.simplify(w("((a ^ b) + (c ^ c)) + 2 * (a & b)"))
        assert result.reason == "max_steps"


class TestSpellings:
    @pytest.mark.parametrize("pattern, spelling", [
        ("2*(?x & ?y)", "(?x & ?y) << 1"),
        ("2*(?x & ?y)", "(?x & ?y) + (?x & ?y)"),
        ("?x * 8", "?x << 3"),
        ("?x << 2", "?x * 4"),
        ("?x << 1", "?x + ?x"),
        ("?x + ?x", "?x * 2"),
        ("?x + ?x", "?x << 1"),
        ("?x - 5", "?x + -5"),
        ("?x + 5", "?x - -5"),
        ("?a u< ?b", "?b u> ?a"),
        ("?a s>= ?b", "?b s<= ?a"),
    ])
    def test_variants(self, pattern, spelling):
        variants = pattern_variants(parse_pattern(pattern))
        assert variants[0] == parse_pattern(pattern)
        assert parse_pattern(spelling) in variants

    def test_no_variants(self):
        for text in ("?x ^ ?y", "?x + 0", "?x - 0", "?x * 1", "?x << 0", "?x << 99"):
            assert pattern_variants(parse_pattern(text)) == (parse_pattern(text),), text
        assert pattern_variants(parse_pattern("?x * 0x80::8")) == (parse_pattern("?x * 0x80::8"), parse_pattern("?x << 7"))
        assert pattern_variants(parse_pattern("2*?x"), limit=0) == (parse_pattern("2*?x"),)

    def test_variants_are_bounded(self):
        many = parse_pattern(" + ".join(f"2*?v{i}" for i in range(8)))
        assert len(pattern_variants(many)) == 16

    def test_mirrored_table(self):
        assert all(MIRRORED[MIRRORED[op]] is op for op in MIRRORED)

    def test_rules_match_their_spellings(self):
        rule = parse_rule("(?x ^ ?y) + 2*(?x & ?y) => ?x + ?y")
        for text in ("(a ^ b) + ((a & b) << 1)", "(a ^ b) + ((a & b) + (a & b))", "((b & a) << 1) + (b ^ a)"):
            assert rule.apply(w(text)) in (w("a + b"), w("b + a")), text
        assert parse_rule("?x - 5 => ?x").apply(w("a + 0xfffffffb")) == a
        assert parse_rule("?a u< ?b => ?b u> ?a").apply(w("b u> a")) is not None

    def test_every_spelling_of_every_bundled_rule_is_shrinking(self):
        assert all(rule.shrinking for rule in load_packs(PACK_NAMES))


class TestNarrowing:
    def test_pushes_low_part_through_ring_operations(self):
        inner = BinOp(Op.ADD, UnaryOp(Op.ZX, w("a ^ b"), 64),
                      BinOp(Op.MUL, UnaryOp(Op.ZX, w("a & b"), 64), Const(2, 64), 64), 64)
        assert narrow(UnaryOp(Op.LOW_PART, inner, 32)) == w("(a ^ b) + ((a & b) * 2)")

    @pytest.mark.parametrize("expr, expected", [
        (UnaryOp(Op.LOW_PART, UnaryOp(Op.SX, a, 64), 32), a),
        (UnaryOp(Op.LOW_PART, UnaryOp(Op.ZX, Var("x", 8), 64), 32), UnaryOp(Op.ZX, Var("x", 8), 32)),
        (UnaryOp(Op.LOW_PART, UnaryOp(Op.ZX, A, 128), 32), UnaryOp(Op.LOW_PART, A, 32)),
        (UnaryOp(Op.LOW_PART, UnaryOp(Op.LOW_PART, A, 32), 16), UnaryOp(Op.LOW_PART, A, 16)),
        (UnaryOp(Op.LOW_PART, Const(0x1234567890, 64), 32), Const(0x34567890, 32)),
        (UnaryOp(Op.LOW_PART, UnaryOp(Op.NOT, A, 64), 32), UnaryOp(Op.NOT, UnaryOp(Op.LOW_PART, A, 32), 32)),
        (UnaryOp(Op.LOW_PART, BinOp(Op.LSL, A, Const(3, 8), 64), 32),
         BinOp(Op.LSL, UnaryOp(Op.LOW_PART, A, 32), Const(3, 8), 32)),
        (UnaryOp(Op.LOW_PART, a, 32), a),
    ])
    def test_rules(self, expr, expected):
        assert narrow(expr) == expected

    @pytest.mark.parametrize("expr", [
        UnaryOp(Op.LOW_PART, BinOp(Op.LSR, A, Const(3, 8), 64), 32),  # a right shift needs the high bits
        UnaryOp(Op.LOW_PART, BinOp(Op.LSL, A, Const(40, 8), 64), 32),  # a big shift amount
        UnaryOp(Op.LOW_PART, BinOp(Op.DIVU, A, B, 64), 32),
        UnaryOp(Op.LOW_PART, BinOp(Op.CMPE, A, B, 64), 8),
        UnaryOp(Op.LOW_PART, Load(A, 8), 32),
        UnaryOp(Op.LOW_PART, Var("u"), 32),
        UnaryOp(Op.LOW_PART, Var("x", 16), 32),
    ])
    def test_left_alone(self, expr):
        assert narrow(expr) == expr

    def test_each_step_is_an_identity(self):
        rules = (
            "low.d(?x::64 + ?y::64) => low.d(?x) + low.d(?y)",
            "low.d(?x::64 - ?y::64) => low.d(?x) - low.d(?y)",
            "low.d(?x::64 * ?y::64) => low.d(?x) * low.d(?y)",
            "low.d(?x::64 & ?y::64) => low.d(?x) & low.d(?y)",
            "low.d(?x::64 | ?y::64) => low.d(?x) | low.d(?y)",
            "low.d(?x::64 ^ ?y::64) => low.d(?x) ^ low.d(?y)",
            "low.d(~?x::64) => ~low.d(?x)",
            "low.d(-?x::64) => -low.d(?x)",
            "low.d(?x::64 << 5::8) => low.d(?x) << 5::8",
            "low.d(zx.q(?x::32)) => ?x",
            "low.d(sx.q(?x::32)) => ?x",
            "low.d(zx.q(?x::8)) => zx.d(?x)",
            "low.d(sx.q(?x::8)) => sx.d(?x)",
            "low.w(low.d(?x::64)) => low.w(?x)",
        )
        for text in rules:
            width = 16 if "low.w" in text else 32
            for result in verify_rule_widths(text, (width,), 300).values():
                assert result.equivalent, (text, result.describe())

    def test_narrowing_never_changes_values(self):
        rng = random.Random(7)
        for _ in range(300):
            x, y = Var("x", 64), Var("y", 64)
            op = rng.choice((Op.ADD, Op.SUB, Op.MUL, Op.AND, Op.OR, Op.XOR))
            inner = BinOp(op, UnaryOp(Op.ZX, Var("s", 32), 64) if rng.random() < 0.5 else x,
                          UnaryOp(Op.NOT, y, 64) if rng.random() < 0.5 else Const(rng.getrandbits(64), 64), 64)
            expr = UnaryOp(Op.LOW_PART, inner, 32)
            values = {"x": rng.getrandbits(64), "y": rng.getrandbits(64), "s": rng.getrandbits(32)}
            assert compile_expr(narrow(expr), 32)(EvalEnv(values, 32)) == compile_expr(expr, 32)(EvalEnv(values, 32))

    def test_engine_uses_narrowing_only_when_it_helps(self):
        engine = RewriteEngine(load_packs(DEFAULT_PACKS), fold_constants=True)
        inner = BinOp(Op.ADD, UnaryOp(Op.ZX, w("a ^ b"), 64),
                      BinOp(Op.MUL, UnaryOp(Op.ZX, w("a & b"), 64), Const(2, 64), 64), 64)
        result = engine.simplify(UnaryOp(Op.LOW_PART, inner, 32))
        assert result.expr == w("a + b")
        assert result.rules_applied == (NARROW_RULE_NAME, "mba_identities.add_from_xor_and")
        plain = UnaryOp(Op.LOW_PART, BinOp(Op.ADD, A, B, 64), 32)
        assert not engine.simplify(plain).changed  # low.d(a) + low.d(b) would only be longer
        assert not RewriteEngine(load_packs(DEFAULT_PACKS), narrow=False).simplify(UnaryOp(Op.LOW_PART, inner, 32)).changed

    def test_has_low_part_and_limits(self):
        assert has_low_part(UnaryOp(Op.LOW_PART, A, 32)) and not has_low_part(a)
        deep: Expr = A
        for _ in range(126):
            deep = UnaryOp(Op.NOT, deep, 64)
        assert narrow(UnaryOp(Op.LOW_PART, deep, 32)).depth <= 128


class TestBooleans:
    """Comparisons are booleans that adapt to their consumer (finding: comparison/boolean width model)."""

    def test_or_zero_on_a_comparison_inside_a_byte_operation(self):
        engine = RewriteEngine(load_packs(DEFAULT_PACKS))
        expr = BinOp(Op.OR, BinOp(Op.CMPE, a, b, 32), Const(0, 8), 8)
        assert engine.simplify(expr).expr == BinOp(Op.CMPE, a, b, 32)

    def test_negated_comparison(self):
        rule = parse_rule("(?x == ?y) ^ 1 => ?x != ?y")
        assert rule.apply(BinOp(Op.XOR, BinOp(Op.CMPE, a, b, 32), Const(1, 8), 8)) == BinOp(Op.CMPNE, a, b, 32)

    def test_instantiated_comparisons_take_their_operand_width(self):
        bindings = {"x": a, "y": b}
        assert instantiate(parse_pattern("?x != ?y"), bindings, 8) == BinOp(Op.CMPNE, a, b, 32)
        assert instantiate(parse_pattern("?x == 0"), {"x": Var("p", 64)}, 8).width == 64
        assert instantiate(parse_pattern("zx(?x + 1)"), {"x": Var("q", 16)}, 32) == UnaryOp(
            Op.ZX, BinOp(Op.ADD, Var("q", 16), Const(1, 16), 16), 32)
        assert instantiate(parse_pattern("?x << ?n"), {"x": a, "n": Const(3, 8)}, 32).right == Const(3, 8)

    def test_folded_comparisons_take_their_consumers_width(self):
        engine = RewriteEngine([], fold_constants=True)
        expr = BinOp(Op.XOR, BinOp(Op.CMPULT, Const(1, 32), Const(2, 32), 32), Var("f", 8), 8)
        assert engine.simplify(expr).expr == BinOp(Op.XOR, Const(1, 8), Var("f", 8), 8)

    def test_comparison_replaced_by_a_value_inside_a_wider_consumer(self):
        rule = parse_rule("cmp_bit: (?x u>> 31) != 0 => ?x u>> 31")
        engine = RewriteEngine([rule, parse_rule("cmp_bit8: (?x u>> 7) != 0 => ?x u>> 7")])
        expr = BinOp(Op.ADD, BinOp(Op.CMPNE, BinOp(Op.LSR, a, Const(31, 32), 32), Const(0, 32), 32), Var("q", 8), 8)
        result = engine.simplify(expr).expr
        assert result == BinOp(Op.ADD, UnaryOp(Op.LOW_PART, BinOp(Op.LSR, a, Const(31, 32), 32), 8), Var("q", 8), 8)
        wide = BinOp(Op.ADD, BinOp(Op.CMPNE, BinOp(Op.LSR, Var("s", 8), Const(7, 8), 8), Const(0, 8), 8), Var("r", 32), 32)
        assert engine.simplify(wide).expr.left.op is Op.ZX

    def test_bool_to_int(self):
        node = parse_expr("bool_to_int.d(a::8 == b::8)")
        assert node == UnaryOp(Op.BOOL_TO_INT, BinOp(Op.CMPE, Var("a", 8), Var("b", 8)), 32)
        assert format_expr(node, widths=True) == "bool_to_int.d(a::8 == b::8)"
        env = EvalEnv({"a": 3, "b": 3}, 32)
        assert compile_expr(node, 32)(env) == 1
        assert not verify_rule_widths("bool_to_int(?x) => ?x", None, 300)[32].equivalent
        assert verify_rule_widths("bool_to_int(?x == ?y) => zx(?x == ?y)", None, 300)[32].equivalent
