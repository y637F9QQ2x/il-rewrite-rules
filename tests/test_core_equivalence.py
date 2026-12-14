from __future__ import annotations

import traceback

import pytest

from il_rewrite.core.equivalence import (
    DEFAULT_WIDTHS,
    EquivalenceResult,
    VerifyBudget,
    check_equivalence,
    verify_rule,
    verify_rule_widths,
)
from il_rewrite.core.errors import ConfigError, EvalError, IlRewriteError, ParseError, VerificationStoppedError
from il_rewrite.core.evaluate import EvalEnv, compile_expr
from il_rewrite.core.rewriter import parse_rule
from il_rewrite.core.rule_packs import ALGEBRAIC_IDENTITIES, MBA_EXTENDED, MBA_IDENTITIES, OPAQUE_EXTENDED, OPAQUE_PREDICATES

WIDTHS = (8, 16, 32, 64)


@pytest.mark.parametrize("width", WIDTHS)
@pytest.mark.parametrize("text", OPAQUE_PREDICATES + MBA_IDENTITIES)
def test_spec_rules_are_equivalent(text, width):
    assert check_equivalence(text, width) is True
    assert check_equivalence(parse_rule(text), width, samples=10000) is True


@pytest.mark.parametrize("width", WIDTHS)
@pytest.mark.parametrize("text", ALGEBRAIC_IDENTITIES + MBA_EXTENDED + OPAQUE_EXTENDED)
def test_extra_pack_rules_are_equivalent(text, width):
    result = verify_rule(text, width, samples=4000)
    assert result.equivalent, result.describe()


def _evaluate_side(rule, side, width, values):
    env = EvalEnv(dict(values), width)
    try:
        return compile_expr(getattr(rule, side), width)(env)
    except EvalError:
        return None


@pytest.mark.parametrize("text, width", [
    ("?x ^ ?y => 0", 32),
    ("?x + ?y => ?x | ?y", 8),
    ("?x - ?y => ?y - ?x", 16),
    ("(?x | ?y) - (?x & ?y) => ?x | ?y", 64),
    ("?x & 0xffffffff => ?x", 64),
    ("?x * 3 => ?x << 1", 32),
    ("(?x << ?n) u>> ?n => ?x", 32),
    ("?x s>> 1 => ?x u>> 1", 8),
    ("?x u/ ?x => 1", 32),
    ("?x u% ?y => 0", 16),
    ("~?x => -?x", 8),
    ("?x s< 0 => 0", 32),
])
def test_wrong_rules_have_real_counterexamples(text, width):
    rule = parse_rule(text)
    result = verify_rule(rule, width)
    assert not result.equivalent and result.counterexample is not None
    assert "counterexample" in result.describe()
    values = result.counterexample_dict
    left = _evaluate_side(rule, "pattern", width, values)
    right = _evaluate_side(rule, "replacement", width, values)
    assert left != right
    assert (left, right) == (result.lhs, result.rhs)


def test_undefined_behaviour_must_match():
    result = verify_rule("?x u/ ?x => 1", 8)
    assert not result.equivalent and result.lhs is None and result.rhs == 1
    assert "pattern is undefined" in result.reason
    flipped = verify_rule("(?y | ?x) * 0 => (?x u/ ?y) * 0", 8)
    assert not flipped.equivalent and "replacement is undefined" in flipped.reason
    same = verify_rule("?x u/ ?y => ?x u/ ?y", 32)
    assert same.equivalent and same.undefined > 0


def test_width_restricted_rules():
    rule = parse_rule("mask32: ?x & 0xffffffff => ?x @ 32")
    results = verify_rule_widths(rule)
    assert list(results) == [32] and results[32].equivalent
    assert not verify_rule(rule, 64).equivalent
    assert all(verify_rule(rule, width).equivalent for width in (8, 16))
    assert list(verify_rule_widths("?x ^ ?x => 0")) == list(DEFAULT_WIDTHS)
    assert list(verify_rule_widths("?x ^ ?x => 0", [24])) == [24]


def test_exhaustive_mode():
    small = verify_rule("?x ^ ?x => 0", 8)
    assert small.exhaustive and small.samples == 256
    assert "exhaustively" in small.describe()
    wide = verify_rule("?x ^ ?x => 0", 16)
    assert not wide.exhaustive and wide.samples == 10000
    assert verify_rule("?x ^ ?x => 0", 16, samples=65536).exhaustive
    two = verify_rule("?x & ?y => ?y & ?x", 8, samples=70000)
    assert two.exhaustive and two.samples == 65536
    constant = verify_rule("1 + 1 => 2", 32)
    assert constant.exhaustive and constant.samples == 1
    bad = verify_rule("?x | 1 => ?x", 8)
    assert bad.exhaustive and not bad.equivalent


@pytest.mark.parametrize("text", [
    "(?x & ?c:const{mask 8}) u>> 8 => 0 @ 16, 32, 64",  # at 8 bits the shift is over-wide (see below)
    "(?x & ?a:const) | (?x & ?b:const{complement ?a}) => ?x",
    "(?x & ?b:const{complement ?a}) | (?x & ?a:const) => ?x",
    "?x * ?c:const{eq 0} => 0",
    "(?x u/ ?c:const{ne 0}) * 0 => 0",
    "(?x << ?n) u>> ?n => ?x & (-1 u>> ?n)",
    "[?a] ^ [?a] => 0",
    "phi(?a, ?a) => ?a",
    "call(?f, ?x) - call(?f, ?x) => 0",
    "[?a].d = ?x ^ ?x => [?a].d = 0",
    "rol(?x, 8) => ?x @ 8",
    "low.b(zx.d(?x)) => ?x @ 8",
])
def test_constrained_and_uninterpreted_rules(text):
    rule = parse_rule(text)
    for width, result in verify_rule_widths(rule, samples=3000).items():
        assert result.equivalent, result.describe()


@pytest.mark.parametrize("text, width", [
    ("[?a] ^ [?b] => 0", 32),
    ("phi(?a, ?b) => ?a", 32),
    ("call(?f, ?x) - call(?f, ?y) => 0", 32),
    ("(?x & ?a:const) | (?x & ?b:const) => ?x", 32),
    ("(?x & ?c:const{mask 9}) u>> 8 => 0", 32),
    ("[?a].d = ?x => [?a].d = 0", 32),
])
def test_rejected_uninterpreted_rules(text, width):
    assert not verify_rule(text, width, samples=3000).equivalent


def test_width_mismatch():
    # A 64-bit pattern root cannot match a 32-bit expression: nothing to check there.
    vacuous = verify_rule("zx.q(?x) => ?x", 32)
    assert vacuous.equivalent and vacuous.vacuous and "cannot match an expression of this width" in vacuous.reason
    assert verify_rule("zx.q(?x) => ?x", 64).equivalent
    # A replacement whose width differs from the matched width is wrong wherever the pattern matches.
    result = verify_rule("?x::32 + 0 => zx.q(?x)", 32)
    assert not result.equivalent and "the pattern yields 32 bits but the replacement yields 64" in result.reason
    grown = verify_rule("?x::32 & ?y => zx.q(?x) & ?y", 32)
    assert not grown.equivalent and "yields 64" in grown.reason
    with pytest.raises(ParseError):
        verify_rule("[?a].d = ?x => ?x", 32)


def test_unsatisfiable_constraints():
    sampled = verify_rule("?x + ?c:const{eq 1, ne 1} => ?x", 16, samples=200)
    assert not sampled.equivalent and "could not be satisfied" in sampled.reason
    exhaustive = verify_rule("?x + ?c:const{eq 1, ne 1} => ?x", 8, samples=70000)
    assert not exhaustive.equivalent and exhaustive.exhaustive and "cannot be satisfied" in exhaustive.reason
    hard = verify_rule("?x + ?c:const{eq 5, mask 2} => ?x", 32, samples=100)
    assert not hard.equivalent


def test_determinism_and_seeds():
    first = verify_rule("?x + ?y => ?x | ?y", 32)
    assert first == verify_rule("?x + ?y => ?x | ?y", 32)
    assert verify_rule("(?x ^ ?y) + 2*(?x & ?y) => ?x + ?y", 64, seed=1).equivalent
    assert verify_rule("(?x ^ ?y) + 2*(?x & ?y) => ?x + ?y", 64, seed=-7).equivalent


@pytest.mark.parametrize("kwargs", [
    {"width": 0}, {"width": -1}, {"width": True}, {"width": 2000}, {"width": 8, "samples": 0},
    {"width": 8, "samples": 2_000_000}, {"width": 8, "seed": 1 << 70}, {"width": 8, "seed": 1.5},
])
def test_argument_validation(kwargs):
    with pytest.raises(ConfigError):
        verify_rule("?x ^ ?x => 0", **kwargs)


def test_rule_argument():
    with pytest.raises(ConfigError):
        verify_rule(5, 8)  # type: ignore[arg-type]
    with pytest.raises(ParseError):
        verify_rule("?x ^", 8)


def test_result_rendering():
    good = EquivalenceResult(True, 32, 100)
    assert good.describe() == "equivalent at 32 bits (on 100 samples)"
    store = EquivalenceResult(False, 8, 1, counterexample=(), lhs=("store", 1, 2, 4), rhs=None, reason="r")
    assert "counterexample (no inputs)" in store.describe() and "store(1, 2, 4)" in store.describe()
    assert "undefined" in store.describe()
    assert EquivalenceResult(False, 8, 0, reason="why").describe() == "NOT equivalent at 8 bits: why"


class TestStoppingAndBudget:
    """``should_stop`` and a shared ``VerifyBudget`` bound a check; neither changes a result that finishes."""

    PASSES = {"_check_exhaustive", "_check_small", "_check_literals", "_check_sampled"}

    def test_a_raised_stop_signal_stops_the_check(self):
        with pytest.raises(VerificationStoppedError) as info:
            verify_rule("(?x ^ ?y) + 2*(?x & ?y) => ?x + ?y", 32, should_stop=lambda: True)
        assert info.value.cancelled is True and str(info.value) == "verification was stopped before it finished"
        with pytest.raises(VerificationStoppedError):
            verify_rule_widths("?x ^ ?x => 0", should_stop=lambda: True)
        with pytest.raises(VerificationStoppedError):
            verify_rule("sx(?x) => zx(?x)", 32, slots=(8,), should_stop=lambda: True)

    def test_every_pass_polls_while_it_runs(self):
        """The signal is polled inside each pass, not only before each signature."""
        seen = set()

        def should_stop():
            seen.update({frame.name for frame in traceback.extract_stack()} & self.PASSES)
            return False

        verify_rule("(?x ^ ?y) + 2*(?x & ?y) => ?x + ?y", 8, samples=300, should_stop=should_stop)
        assert seen == {"_check_exhaustive"}
        verify_rule("(?x ^ 0x1234) == (?y + 0x55) => (?y + 0x55) == (?x ^ 0x1234)", 32, samples=300,
                    should_stop=should_stop)
        assert seen == self.PASSES

    def test_a_stop_inside_the_sampling_loop(self):
        """A where clause that is never met used to cost every draw with nothing to poll in between."""
        polls = []

        def should_stop():
            polls.append({frame.name for frame in traceback.extract_stack()})
            return len(polls) >= 8

        with pytest.raises(VerificationStoppedError):
            verify_rule("?a:const + ?y => ?y + ?a where (?a & 1) == 2", 16, samples=100_000, should_stop=should_stop)
        assert len(polls) == 8 and "_check_sampled" in polls[-1]

    @pytest.mark.parametrize("text", [
        "(?x ^ ?y) + 2*(?x & ?y) => ?x + ?y",
        "sx(?x) => zx(?x)",
        "(?x << ?n) u>> ?n => ?x & (-1 u>> ?n)",
        "?x == 0xdeadbeef => 0 @ 32",
        "?a:const + ?y => ?y + ?a where (?a & 1) == 2",
        "?a:const + ?y => ?y + ?a where ?a == 3",
        "(?x ^ ?y) ^ ?z => ?x ^ (?y ^ ?z)",
        "low(zx(?x)) s>> 1 => ?x u>> 1",
    ])
    def test_results_are_unchanged_when_nothing_stops_them(self, text):
        plain = verify_rule_widths(text, samples=300)
        budget = VerifyBudget(10 ** 9)
        watched = verify_rule_widths(text, samples=300, should_stop=lambda: False, budget=budget)
        assert watched == plain and budget.spent > 0 and not budget.exhausted

    def test_a_budget_is_shared_between_checks_and_runs_out(self):
        budget = VerifyBudget(100_000)
        assert verify_rule("(?x ^ ?y) + 2*(?x & ?y) => ?x + ?y", 8, samples=100, budget=budget).exhaustive
        first = budget.spent
        assert 60_000 < first <= 100_000 and not budget.exhausted  # one step per point of the 8-bit square
        with pytest.raises(VerificationStoppedError) as info:
            verify_rule("(?x | ?y) - (?x & ?y) => ?x ^ ?y", 8, samples=100, budget=budget)
        assert info.value.cancelled is False and "work budget of 100000 steps" in str(info.value)
        assert budget.exhausted and budget.spent <= 100_000 + 64  # charged every 64 points: at most one poll late

    def test_large_rules_charge_more_steps_per_evaluation(self):
        small, large = VerifyBudget(10 ** 9), VerifyBudget(10 ** 9)
        verify_rule("?x + ?y => ?y + ?x", 32, samples=500, budget=small)
        terms = " + ".join(f"(?x ^ (?y + {i}))" for i in range(20))
        verify_rule(f"{terms} => {terms} + 0", 32, samples=500, budget=large)
        assert large.spent > 5 * small.spent

    def test_long_where_clauses_charge_more_steps_per_draw(self):
        """Every draw evaluates the where conditions, so a long clause that is never met costs more per draw."""
        short, long = VerifyBudget(10 ** 9), VerifyBudget(10 ** 9)
        verify_rule("?a:const + ?y => ?y + ?a where (?a & 1) == 2", 16, samples=500, budget=short)
        conditions = ", ".join(["(?a ^ 0x55) != 1"] * 12)  # 60 nodes, then the condition that is never met
        verify_rule(f"?a:const + ?y => ?y + ?a where {conditions}, (?a & 1) == 2", 16, samples=500, budget=long)
        assert long.spent > 3 * short.spent

    def test_argument_validation(self):
        with pytest.raises(ConfigError):
            verify_rule("?x ^ ?x => 0", 8, should_stop=5)  # type: ignore[arg-type]
        with pytest.raises(ConfigError):
            verify_rule("?x ^ ?x => 0", 8, budget=100)  # type: ignore[arg-type]
        for bad in (0, -1, True, 1.5, 1 << 70):
            with pytest.raises(ConfigError):
                VerifyBudget(bad)  # type: ignore[arg-type]

    def test_the_stop_error_belongs_to_the_package(self):
        assert issubclass(VerificationStoppedError, IlRewriteError)
        assert VerificationStoppedError("x").cancelled is True
        assert VerificationStoppedError("x", cancelled=False).cancelled is False
