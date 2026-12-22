"""The soundness guard on its own: trust, lazy verification, caching, limits and thread safety."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import pytest

from il_rewrite.core import guard as guard_module
from il_rewrite.core.equivalence import DEFAULT_WIDTHS, checked_signatures, verify_rule_widths
from il_rewrite.core.errors import ConfigError
from il_rewrite.core.guard import BlockedUse, RuleGuard
from il_rewrite.core.rewriter import parse_rule
from il_rewrite.core.rule_packs import load_packs

WRONG = parse_rule("wrong: ?x + ?y => ?x | ?y")
SOUND = parse_rule("sound: ?x - ?x => 0")
EXTENSION = parse_rule("ext: sx(?x) ^ sx(?x) => 0")


class TestUnknownWidths:
    @pytest.mark.parametrize("width, slots", [(0, ()), (32, (0,)), (32, (8, 0)), (0, (8,))])
    def test_an_unknown_width_or_slot_is_blocked_without_verification(self, width, slots):
        guard = RuleGuard(samples=100)
        assert guard.allows(EXTENSION, 0, width, slots) is False
        assert guard.verified == 0 and guard.verdict(EXTENSION, 0, width, slots) is False
        (use,) = guard.blocked()
        assert use == BlockedUse("ext", width, tuple(slots), 0, "an operand of unknown width cannot be verified")

    def test_refusals_past_the_blocked_list_cap_are_counted(self, monkeypatch):
        monkeypatch.setattr(guard_module, "_MAX_BLOCKED", 2)
        guard = RuleGuard(samples=100)
        for slots in ((0,), (8, 0), (16, 0), (24, 0), (40, 0)):
            assert guard.allows(EXTENSION, 0, 32, slots) is False
        assert [use.operand_widths for use in guard.blocked()] == [(0,), (8, 0)]
        assert guard.blocked_dropped == 3
        assert guard.allows(EXTENSION, 0, 32, (16, 0)) is False  # a cached refusal is not counted again
        assert guard.allows(SOUND, 0, 32, ()) is True
        assert guard.blocked_dropped == 3 and RuleGuard(samples=100).blocked_dropped == 0

    def test_refusals_that_are_not_cached_are_not_counted(self, monkeypatch):
        # A use whose verdict cannot be cached may be refused again; the count stays a lower bound.
        monkeypatch.setattr(guard_module, "_MAX_BLOCKED", 1)
        monkeypatch.setattr(guard_module, "MAX_GUARD_ENTRIES", 1)
        guard = RuleGuard(samples=100)
        for _ in range(3):
            assert guard.allows(EXTENSION, 0, 32, (0,)) is False
            assert guard.allows(EXTENSION, 0, 32, (8, 0)) is False
        assert len(guard.blocked()) == 1 and guard.blocked_dropped == 0

    def test_exempt_rules_are_allowed_everywhere(self):
        guard = RuleGuard(samples=100)
        guard.exempt(WRONG)
        for width, slots in ((0, ()), (8, ()), (128, ()), (32, (0,))):
            assert guard.allows(WRONG, 0, width, slots) is True
        assert guard.verified == 0 and guard.blocked() == [] and len(guard) == 0


class TestTrust:
    def test_standard_trust_covers_only_the_checked_signatures_at_the_default_widths(self):
        guard = RuleGuard(samples=100)
        pack = load_packs(["opaque_predicates"])[0]
        guard.trust_standard(pack)
        for width in DEFAULT_WIDTHS:
            for signature in checked_signatures(pack, width):
                assert guard.allows(pack, 0, width, signature)
        assert guard.verified == 0
        assert guard.allows(pack, 0, 24, ()) and guard.verified == 1  # another width: verified on first use

    def test_standard_trust_does_not_cover_other_signatures(self):
        guard = RuleGuard(samples=100)
        rule = parse_rule("std: sx(?x) ^ sx(?x) => 0")
        guard.trust_standard(rule)
        assert (24, 24) not in checked_signatures(rule, 32)
        assert guard.allows(rule, 0, 32, (24, 24)) and guard.verified == 1
        first = checked_signatures(rule, 32)[0]
        assert guard.allows(rule, 0, 32, first) and guard.verified == 1  # the cached standard set is reused

    def test_standard_signature_sets_are_not_cached_past_the_limit(self, monkeypatch):
        monkeypatch.setattr(guard_module, "MAX_GUARD_ENTRIES", 0)
        guard = RuleGuard(samples=100)
        rule = parse_rule("std: sx(?x) ^ sx(?x) => 0")
        guard.trust_standard(rule)
        signatures = checked_signatures(rule, 32)
        assert all(guard.allows(rule, 0, 32, signature) for signature in signatures)
        assert guard.verified == 0 and guard._standard_signatures == {} and len(guard) == 0

    def test_trusted_signatures_and_load_time_results(self):
        guard = RuleGuard(samples=100)
        guard.trust(WRONG, 0, 16, ())
        assert guard.allows(WRONG, 0, 16, ()) and guard.verified == 0  # trust is the caller's decision
        guard.trust_results(EXTENSION, verify_rule_widths(EXTENSION, (16,), 100))
        assert guard.allows(EXTENSION, 0, 16, (8, 8)) and guard.verified == 0
        failing = parse_rule("bad: sx(?x) => zx(?x)")
        guard.trust_results(failing, verify_rule_widths(failing, (16,), 100))
        assert guard.verdict(failing, 0, 16, (8,)) is None  # a failed verification trusts nothing


class TestLazyVerification:
    def test_a_verdict_is_computed_once_and_cached(self):
        guard = RuleGuard(samples=100)
        assert guard.verdict(SOUND, 0, 24, ()) is None
        assert guard.allows(SOUND, 0, 24, ()) and guard.verified == 1
        assert guard.allows(SOUND, 0, 24, ()) and guard.verified == 1
        assert guard.verdict(SOUND, 0, 24, ()) is True and len(guard) == 1

    def test_a_failing_use_is_blocked_and_listed_once(self):
        guard = RuleGuard(samples=100)
        assert not guard.allows(WRONG, 0, 16, ())
        assert not guard.allows(WRONG, 0, 16, ())
        (use,) = guard.blocked()
        assert (use.rule, use.width, use.operand_widths, use.variant) == ("wrong", 16, (), 0)
        assert "NOT equivalent at 16 bits" in use.reason and guard.verified == 1

    def test_blocked_uses_are_capped(self, monkeypatch):
        monkeypatch.setattr(guard_module, "_MAX_BLOCKED", 2)
        guard = RuleGuard(samples=100)
        for width in (8, 16, 24):
            assert not guard.allows(WRONG, 0, width, ())
        assert [use.width for use in guard.blocked()] == [8, 16]
        assert guard.verdict(WRONG, 0, 24, ()) is False  # still refused, just not listed

    def test_verdicts_are_capped(self, monkeypatch):
        monkeypatch.setattr(guard_module, "MAX_GUARD_ENTRIES", 1)
        guard = RuleGuard(samples=100)
        guard.trust(SOUND, 0, 8, ())
        guard.trust(SOUND, 0, 16, ())
        assert len(guard) == 1 and guard.verdict(SOUND, 0, 16, ()) is None
        guard.trust(SOUND, 0, 8, ())  # an existing entry may still be updated
        assert guard.verdict(SOUND, 0, 8, ()) is True

    def test_a_prover_is_asked_about_signatures_verified_on_first_use(self):
        asked = []

        def prover(problem):
            asked.append(problem)
            return None

        guard = RuleGuard(samples=100, prover=prover)
        assert guard.allows(SOUND, 0, 40, ()) and guard.prover is prover
        assert asked


class TestValidation:
    @pytest.mark.parametrize("samples", [0, -1, True, 1.5, "100", 10 ** 9])
    def test_sample_count(self, samples):
        with pytest.raises(ConfigError):
            RuleGuard(samples=samples)

    @pytest.mark.parametrize("prover", [42, "z3", object()])
    def test_a_prover_must_be_callable(self, prover):
        with pytest.raises(ConfigError, match="callable"):
            RuleGuard(100, prover=prover)


def test_concurrent_queries_give_consistent_verdicts():
    guard = RuleGuard(samples=100)
    guard.exempt(EXTENSION)
    queries = [(SOUND, 8), (SOUND, 24), (WRONG, 16), (WRONG, 40), (EXTENSION, 0)] * 12
    with ThreadPoolExecutor(8) as pool:
        verdicts = list(pool.map(lambda item: guard.allows(item[0], 0, item[1], ()), queries))
    expected = {(SOUND, 8): True, (SOUND, 24): True, (WRONG, 16): False, (WRONG, 40): False, (EXTENSION, 0): True}
    assert verdicts == [expected[item] for item in queries]
    assert sorted(use.width for use in guard.blocked()) == [16, 40]
    assert len(guard) == 4


class TestMatchedUsesNeedAVerdict:
    def test_a_rule_that_cannot_apply_at_a_width_is_blocked_where_it_matched(self):
        from il_rewrite.core.expr import BinOp, Const, Op, Var
        from il_rewrite.core.rewriter import RewriteEngine
        from il_rewrite.core.ruleset import build_rule_set, make_guard

        # Sound at 32 bits only; a sized wildcard still accepts a 64-bit comparison, so it matches at 64 bits.
        rule_set = build_rule_set((), ["m: ?x::32 + 0xffffffff => ?x - 1"])
        assert [rule.name for rule in rule_set.rules] == ["m"]
        guard = make_guard(rule_set)
        engine = RewriteEngine(rule_set.rules, guard=guard)
        compare = BinOp(Op.CMPE, Var("a", 64), Var("b", 64), 64)
        expr = BinOp(Op.ADD, compare, Const(0xFFFFFFFF, 64), 64)
        assert engine.simplify(expr).expr == expr
        assert [(use.rule, use.width) for use in guard.blocked()] == [("m", 64)]
        assert "not verified for this match" in guard.blocked()[0].reason


class TestLazyCheckBudget:
    SLOW = parse_rule("q: (?x & ?c:const) | (?x & ?d:const) => ?x & (?c | ?d) where popcount(?c ^ ?d) == 3, (?c & ?d) == 0")

    def test_a_check_that_runs_out_of_its_budget_is_blocked(self):
        guard = RuleGuard(samples=2000, work_limit=500)
        assert guard.allows(self.SLOW, 0, 24, ()) is False
        assert guard.verdict(self.SLOW, 0, 24, ()) is False
        assert "could not be verified" in guard.blocked()[0].reason and "work budget" in guard.blocked()[0].reason
        assert RuleGuard(samples=2000).allows(self.SLOW, 0, 24, ()) is True  # the default budget is enough

    def test_a_stopped_check_refuses_the_use_but_keeps_no_verdict(self):
        guard = RuleGuard(samples=2000)
        assert guard.allows(self.SLOW, 0, 24, (), should_stop=lambda: True) is False
        assert guard.verdict(self.SLOW, 0, 24, ()) is None and guard.blocked() == []
        assert guard.allows(self.SLOW, 0, 24, ()) is True

    @pytest.mark.parametrize("limit", [0, -1, True, 1.5, guard_module.MAX_VERIFY_WORK + 1])
    def test_the_work_limit_is_validated(self, limit):
        with pytest.raises(ConfigError):
            RuleGuard(work_limit=limit)
