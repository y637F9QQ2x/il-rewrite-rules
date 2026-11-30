"""Operand widths: width-annotated wildcards, signatures, over-wide shifts and the lazy soundness guard."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import pytest

from il_rewrite.core.equivalence import (
    DEFAULT_WIDTHS,
    MAX_SIGNATURES,
    EquivalenceResult,
    checked_signatures,
    signatures,
    verify_rule,
    verify_rule_widths,
)
from il_rewrite.core.errors import ConfigError, ParseError
from il_rewrite.core.evaluate import EvalEnv, binary_value, compile_expr
from il_rewrite.core.expr import BinOp, Const, Op, UnaryOp, Var
from il_rewrite.core.guard import MAX_GUARD_ENTRIES, RuleGuard
from il_rewrite.core.matcher import Matcher, free_slots, match
from il_rewrite.core.pattern import WildConst, WildExpr, WildVar, parse_pattern, parse_rule_parts
from il_rewrite.core.printer import format_pattern
from il_rewrite.core.rewriter import RewriteEngine, parse_rule
from il_rewrite.core.rule_packs import PACK_NAMES, load_packs

a32, b32 = Var("a", 32), Var("b", 32)


def failures(text, widths=None, samples=1000):
    return [result for result in verify_rule_widths(text, widths, samples).values() if not result.equivalent]


class TestWildcardWidths:
    def test_parse_and_print(self):
        pattern = parse_pattern("?x::32 + ?c:const{ne 0}::8 + ?x")
        assert pattern.left.left == WildExpr("x", 32)
        assert pattern.left.right == WildConst("c", [], 8) or pattern.left.right.width == 8
        assert format_pattern(pattern) == "?x::32 + ?c:const{ne 0}::8 + ?x"
        assert parse_pattern(format_pattern(pattern)) == pattern
        assert parse_pattern("?v:var::16").width == 16 and isinstance(parse_pattern("?v:var::16"), WildVar)

    def test_repr_and_equality(self):
        assert repr(WildExpr("x", 8)) == "WildExpr('x', 8)" and repr(WildExpr("x")) == "WildExpr('x')"
        assert WildExpr("x", 8) != WildExpr("x") and hash(WildExpr("x", 8)) == hash(WildExpr("x", 8))
        assert repr(WildConst("c", (), 16)) == "WildConst('c', [], 16)"

    @pytest.mark.parametrize("text, message", [
        ("?x::8 + ?x::16", "declared with widths 8 and 16"),
        ("?x::0", "width must be between"),
    ])
    def test_invalid_pattern_widths(self, text, message):
        with pytest.raises(ParseError, match=message):
            parse_pattern(text)

    def test_widths_in_rules(self):
        parts = parse_rule_parts("r: sx.q(?x::32) => zx.q(?x)")
        assert parts.pattern.expr == WildExpr("x", 32) and parts.replacement.expr == WildExpr("x", 32)
        assert parse_rule_parts("r: ?x::8 + 1 => ?x::8 - -1").replacement.left.width == 8
        with pytest.raises(ParseError, match="belongs in the pattern"):
            parse_rule_parts("r: ?x + 1 => ?x::8")
        with pytest.raises(ParseError, match="belongs in the pattern"):
            parse_rule_parts("r: ?x::16 + 1 => ?x::8")

    def test_matcher_enforces_widths(self):
        pattern = parse_pattern("sx.q(?x::32)")
        assert match(pattern, UnaryOp(Op.SX, a32, 64)) == {"x": a32}
        assert match(pattern, UnaryOp(Op.SX, Var("a", 16), 64)) is None
        assert match(pattern, UnaryOp(Op.SX, Var("a"), 64)) is None  # unknown width cannot be confirmed
        assert match(parse_pattern("?x::8 | 0"), BinOp(Op.OR, BinOp(Op.CMPE, a32, b32, 32), Const(0, 8), 8)) is not None
        assert match(parse_pattern("?c:const::8 + ?y"), BinOp(Op.ADD, Const(1, 16), Var("y", 16), 16)) is None

    def test_rule_with_wildcard_widths_verifies(self):
        rule = parse_rule("r: low.d(zx.q(?x::32)) => ?x")
        assert all(result.equivalent for result in verify_rule_widths(rule, (32,), 500).values())
        assert all(result.equivalent for result in verify_rule_widths("r2: sx.q(?x::64) => ?x @ 64", None, 300).values())


class TestSlotsAndSignatures:
    def test_free_slots(self):
        kinds = [slot.kind for slot in free_slots(parse_pattern("sx(?x) + (?y << ?n) + zx(low(?z)) + [?p] + ((?a == ?b) | 0)"))]
        assert kinds == ["sx", "shift", "zx", "low", "address", "compare"]
        assert free_slots(parse_pattern("sx(?x::8) + (?y << 1::8)")) == ()
        assert [slot.kind for slot in free_slots(parse_pattern("call(?f, ?x, 1::8)"))] == ["call", "call"]
        assert free_slots(parse_pattern("?a == ?b")) == ()  # a root comparison's operands have the root width

    def test_matcher_reports_slot_widths(self):
        matcher = Matcher(parse_pattern("sx(?x) + (?y << ?n)"))
        expr = BinOp(Op.ADD, UnaryOp(Op.SX, Var("a", 8), 32), BinOp(Op.LSL, b32, Const(3, 8), 32), 32)
        found = matcher.search(expr)
        assert found.bindings == {"x": Var("a", 8), "y": b32, "n": Const(3, 8)}
        assert found.slots == (8, 8)
        comparison = Matcher(parse_pattern("(?a == ?b) ^ 1")).search(
            BinOp(Op.XOR, BinOp(Op.CMPE, a32, b32, 32), Const(1, 8), 8))
        assert comparison.slots == (32,)

    def test_shared_pattern_nodes_must_see_one_width(self):
        shared = UnaryOp(Op.SX, Const(5), 0)
        pattern = BinOp(Op.ADD, shared, shared)
        matcher = Matcher(pattern)
        same = BinOp(Op.ADD, UnaryOp(Op.SX, Const(5, 8), 32), UnaryOp(Op.SX, Const(5, 8), 32), 32)
        mixed = BinOp(Op.ADD, UnaryOp(Op.SX, Const(5, 8), 32), UnaryOp(Op.SX, Const(5, 16), 32), 32)
        assert matcher.search(same).slots == (8,)
        assert matcher.match(mixed) is None

    def test_signatures(self):
        pattern = parse_pattern("sx(?x)")
        assert signatures(pattern, 32)[0] == (32,)
        assert set(signatures(pattern, 32)) == {(32,), (8,), (16,), (64,), (128,)}
        assert signatures(parse_pattern("?x + 1"), 32) == [()]
        many = parse_pattern("sx(?a) + sx(?b) + sx(?c) + sx(?d) + sx(?e)")
        drawn = signatures(many, 16)
        assert drawn[0] == (16,) * 5 and 1 < len(drawn) <= 257
        assert signatures(many, 16) == drawn  # deterministic

    def test_checked_signatures_skip_impossible_ones(self):
        rule = parse_rule("sx(?x) => zx(?x)")
        assert checked_signatures(rule, 8) == [(8,)]  # an 8-bit sx has an operand of at most 8 bits
        assert checked_signatures(rule, 32) == [(32,), (8,), (16,)]
        # slots in pre-order: the shift amount, the operand of low, the operand of zx (which must be 8 bits,
        # because the replacement uses ?x at the root width)
        assert checked_signatures(parse_rule("low(zx(?x)) s>> 1 => ?x u>> 1"), 8) == [
            (8, 8, 8), (8, 16, 8), (8, 32, 8), (8, 64, 8), (8, 128, 8)]
        assert len(checked_signatures(parse_rule("sx(?a) + sx(?b) + sx(?c) => 0"), 64)) == MAX_SIGNATURES


class TestOperandWidthSoundness:
    """Regression tests for the critical findings: rules that are only right when operands have the root width."""

    def test_sign_versus_zero_extension_is_rejected(self):
        results = verify_rule_widths("sx(?x) => zx(?x)", samples=1000)
        assert results[8].equivalent  # an 8-bit result can only come from an 8-bit operand
        for width in (16, 32, 64):
            result = results[width]
            assert not result.equivalent and result.exhaustive
            assert result.counterexample_dict == {"?x": 0x80} and result.symbol_widths == (("?x", 8),)
            assert "?x = 0x80 (8-bit)" in result.describe()

    def test_low_of_zero_extension_rule_is_rejected(self):
        assert failures("low(zx(?x)) s>> 1 => ?x u>> 1")

    def test_extension_rules_that_are_right(self):
        for text in ("zx(zx(?x)) => zx(?x)", "sx(sx(?x)) => sx(?x)", "low(?x) ^ low(?x) => 0",
                     "low.b(zx.d(?x)) => ?x @ 8", "zx.q(?x::32) ^ zx.q(?x::32) => 0 @ 64"):
            assert not failures(text, samples=300), text

    def test_engine_does_not_apply_a_wrong_extension_rule(self):
        rule = parse_rule("bad: sx(?x) => zx(?x)")
        guard = RuleGuard(samples=500)
        engine = RewriteEngine([rule], guard=guard)
        expr = UnaryOp(Op.SX, Var("eax", 32), 64)
        assert engine.simplify(expr).expr == expr
        assert [(use.rule, use.width, use.operand_widths) for use in guard.blocked()] == [("bad", 64, (32,))]
        same = UnaryOp(Op.SX, Var("rax", 64), 64)
        assert engine.simplify(same).expr == UnaryOp(Op.ZX, Var("rax", 64), 64)  # identity widths are fine

    def test_comparison_operand_widths(self):
        assert failures("(?x s< ?y) ^ 1 => ?x u>= ?y") is not None
        assert not failures("(?x == ?y) ^ 1 => ?x != ?y", samples=300)
        assert failures("(?x s< ?y) ^ 1 => ?y s< ?x")

    def test_failure_description_names_the_spelling(self):
        rule = parse_rule("r: ?x * 0x100 => 0")
        assert rule.variants[1] == parse_pattern("?x << 8")
        result = verify_rule(rule, 8, 500, variant=1)
        assert not result.equivalent and "pattern spelling ?x << 8" in result.describe()


class TestOverWideShifts:
    def test_modes(self):
        assert binary_value(Op.LSL, 1, 8, 8) == 0 and binary_value(Op.LSL, 1, 8, 8, "modulo") == 1
        assert binary_value(Op.ASR, 0x80, 9, 8, "modulo") == 0xC0
        env = EvalEnv({"?x": 1}, 8, shift_mode="modulo")
        assert compile_expr(parse_pattern("?x << 8"), 8)(env) == 1
        with pytest.raises(ConfigError):
            EvalEnv(shift_mode="arm")

    @pytest.mark.parametrize("text", ["?x << 8 => 0 @ 8", "?x u>> 64 => 0", "(?x u>> 4) u>> 4 => ?x u>> 8 @ 8"])
    def test_rules_that_rely_on_one_convention_are_rejected(self, text):
        result = next(iter(failures(text, samples=500)))
        assert result.shift_mode == "modulo" and "modulo the width" in result.describe()

    def test_rules_that_hold_under_both_conventions(self):
        assert not failures("(?x << ?n) u>> ?n => ?x & (-1 u>> ?n)", samples=500)
        assert not failures("?x << 0 => ?x", samples=300)


class TestExhaustiveProofs:
    def test_two_variable_rules_are_proven_at_8_bits(self):
        result = verify_rule("(?x ^ ?y) + 2*(?x & ?y) => ?x + ?y", 8, samples=100)
        assert result.exhaustive and result.samples == 65536
        assert verify_rule("?x ^ ?x => 0", 16).exhaustive is False

    def test_three_variable_rules_are_sampled_and_checked_on_every_small_value(self):
        result = verify_rule("(?x ^ ?y) ^ ?z => ?x ^ (?y ^ ?z)", 8, samples=300)
        assert result.equivalent and not result.exhaustive and result.samples == 300 and result.small == 4096
        assert "on 300 samples and 4096 small-value combinations" in result.describe()

    def test_small_values_find_counterexamples_random_sampling_misses(self):
        result = verify_rule("((?x | ?y) | ?z) == 0 => 0", 64, samples=50)
        assert not result.equivalent and result.counterexample_dict == {"?x": 0, "?y": 0, "?z": 0}
        four = verify_rule("(?a | ?b | ?c | ?d) == 0 => 0", 32, samples=20)
        assert not four.equivalent

    def test_small_value_pass_is_skipped_for_many_symbols(self):
        result = verify_rule("?a + ?b + ?c + ?d + ?e => ?e + ?d + ?c + ?b + ?a", 32, samples=50)
        assert result.equivalent and result.small == 0

    def test_counts_and_checked_signatures(self):
        result = verify_rule("sx(?x) ^ sx(?x) => 0", 32, samples=200)
        # two extension nodes, two slots; signatures that give ?x two widths cannot match and are skipped
        assert result.equivalent and result.checked == ((0, (32, 32)), (0, (8, 8)), (0, (16, 16)))
        assert result.samples == 200 + 256 + 200


class TestVerifyRuleOptions:
    def test_single_signature(self):
        rule = parse_rule("sx(?x) => zx(?x)")
        assert verify_rule(rule, 32, 300, slots=(32,)).equivalent
        assert not verify_rule(rule, 32, 300, slots=(8,)).equivalent
        impossible = verify_rule(rule, 32, 300, slots=(64,))
        assert impossible.equivalent and impossible.samples == 0 and "cannot apply" in impossible.describe()
        unknown = verify_rule(rule, 32, 300, slots=(0,))
        assert not unknown.equivalent and "unknown width" in unknown.reason

    def test_rule_that_never_matches_a_width(self):
        result = verify_rule("?x::16 + 1 => ?x - -1", 32)
        assert result.equivalent and result.samples == 0 and "does not apply at 32 bits" in result.describe()

    @pytest.mark.parametrize("kwargs", [{"variant": 5}, {"variant": -1}, {"slots": (1 << 20,)}])
    def test_argument_validation(self, kwargs):
        with pytest.raises(ConfigError):
            verify_rule("?x ^ ?x => 0", 8, **kwargs)

    def test_result_description(self):
        text = EquivalenceResult(False, 8, 1, counterexample=(("?x", 1),), lhs=1, rhs=0, reason="r",
                                 symbol_widths=(("?x", 16),), shift_mode="modulo", spelling="?x << 1").describe()
        assert "?x = 1 (16-bit)" in text and "modulo the width" in text and "[pattern spelling ?x << 1]" in text


class TestGuard:
    def test_allows_verified_signatures_and_blocks_wrong_ones(self):
        guard = RuleGuard(samples=300)
        rule = parse_rule("wide: ?x & 0xffffffffffffffff => ?x")
        assert guard.allows(rule, 0, 64, ())
        assert guard.verified == 1 and guard.verdict(rule, 0, 64, ()) is True
        assert not guard.allows(rule, 0, 128, ())
        assert guard.allows(rule, 0, 128, ()) is False and guard.verified == 2  # cached
        blocked = guard.blocked()
        assert len(blocked) == 1 and blocked[0].rule == "wide" and blocked[0].width == 128
        assert "NOT equivalent at 128 bits" in blocked[0].reason
        assert len(guard) == 2

    def test_unknown_widths_are_never_allowed(self):
        guard = RuleGuard()
        rule = parse_rule("?x ^ ?x => 0")
        assert not guard.allows(rule, 0, 0, ())
        assert not guard.allows(parse_rule("sx(?x) ^ sx(?x) => 0"), 0, 32, (0,))
        assert guard.verified == 0 and "unknown width" in guard.blocked()[0].reason

    def test_trust_exempt_and_standard(self):
        guard = RuleGuard(samples=100)
        rule = parse_rule("bad: ?x + ?y => ?x | ?y")
        guard.exempt(rule)
        assert guard.allows(rule, 0, 32, ()) and guard.verified == 0
        trusted = parse_rule("t: ?x - ?x => 0")
        guard.trust(trusted, 0, 24, ())
        assert guard.allows(trusted, 0, 24, ()) and guard.verified == 0
        results = verify_rule_widths(parse_rule("sx(?x) ^ sx(?x) => 0"), (16,), 100)
        checked = parse_rule("sx(?x) ^ sx(?x) => 0")
        guard.trust_results(checked, results)
        assert guard.allows(checked, 0, 16, (8, 8)) and guard.verified == 0
        pack = load_packs(["opaque_predicates"])[0]
        guard.trust_standard(pack)
        assert guard.allows(pack, 0, 32, ()) and guard.verified == 0
        assert guard.allows(pack, 0, 128, ()) and guard.verified == 1  # outside the trusted widths: checked

    def test_rules_true_only_up_to_64_bits_are_blocked_at_128(self):
        # The finding's examples: rol(?x, 64) => ?x holds at 8..64 bits (the amount is taken modulo the width)
        rule = parse_rule("rol64: rol(?x, 64) => ?x")
        assert all(result.equivalent for result in verify_rule_widths(rule, None, 300).values())
        guard = RuleGuard(samples=300)
        engine = RewriteEngine([rule], guard=guard)
        wide = BinOp(Op.ROL, Var("x", 128), Const(64, 8), 128)
        assert engine.simplify(wide).expr == wide
        narrow = BinOp(Op.ROL, Var("x", 64), Const(64, 8), 64)
        assert engine.simplify(narrow).expr == Var("x", 64)
        assert [use.width for use in guard.blocked()] == [128]

    def test_validation_and_limits(self):
        for bad in (0, True, 10 ** 9):
            with pytest.raises(ConfigError):
                RuleGuard(samples=bad)
        assert MAX_GUARD_ENTRIES > 1000

    def test_engine_validates_the_guard(self):
        with pytest.raises(ConfigError):
            RewriteEngine([], guard=object())

    def test_thread_safety(self):
        guard = RuleGuard(samples=200)
        rule = parse_rule("?x ^ ?x => 0")
        with ThreadPoolExecutor(8) as pool:
            verdicts = list(pool.map(lambda w: guard.allows(rule, 0, w, ()), [8, 16, 24, 40] * 10))
        assert all(verdicts) and len(guard) == 4

    def test_bundled_engine_with_guard_stays_sound(self):
        from il_rewrite.core.ruleset import build_rule_set, make_guard

        rule_set = build_rule_set(PACK_NAMES)
        engine = RewriteEngine(rule_set.rules, fold_constants=True, guard=make_guard(rule_set, 200))
        expr = BinOp(Op.XOR, BinOp(Op.XOR, Var("x", 128), Var("x", 128), 128), Var("y", 128), 128)
        assert engine.simplify(expr).expr == Var("y", 128)
        for width in DEFAULT_WIDTHS:
            v = Var("v", width)
            assert engine.simplify(BinOp(Op.SUB, v, v, width)).expr == Const(0, width)
