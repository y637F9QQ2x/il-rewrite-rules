from __future__ import annotations

import random
import traceback

import pytest

from il_rewrite.core import ruleset
from il_rewrite.core.equivalence import VerifyBudget
from il_rewrite.core.errors import ConfigError, ParseError
from il_rewrite.core.limits import MAX_RULES, MAX_RULES_TEXT, MAX_TEXT_LENGTH
from il_rewrite.core.rewriter import parse_rule
from il_rewrite.core.rule_packs import PACK_NAMES, load_packs, pack_rules
from il_rewrite.core.ruleset import RuleIssue, build_rule_set, format_rules, parse_rule_list, parse_rules

SAMPLE = """﻿# IL rewrite rules
xor_self: ?x ^ ?x => 0

?x - ?x => 0      # unnamed: named after its line
mask32: ?x & 0xffffffff => ?x @ 32\r
"""


class TestParseRules:
    def test_sample(self):
        rule_set = parse_rules(SAMPLE, "file")
        assert [rule.name for rule in rule_set.rules] == ["xor_self", "rule_4", "mask32"]
        assert [entry.line for entry in rule_set.entries] == [2, 4, 5]
        assert {entry.source for entry in rule_set.entries} == {"file"}
        assert rule_set.issues == ()
        assert rule_set.rules[2].widths == (32,)

    def test_prefix(self):
        assert parse_rules("?x ^ ?x => 0", prefix="mine").rules[0].name == "mine_1"
        with pytest.raises(ConfigError):
            parse_rules("?x ^ ?x => 0", prefix="bad prefix")

    def test_lenient_issues(self):
        text = "good: ?x ^ ?x => 0\nbad: ?x ^\n?x => ?y\ngood: ?x - ?x => 0\n"
        rule_set = parse_rules(text, "file")
        assert [rule.name for rule in rule_set.rules] == ["good"]
        assert [(issue.line, issue.source) for issue in rule_set.issues] == [(2, "file"), (3, "file"), (4, "file")]
        assert "column" in rule_set.issues[0].message
        assert "duplicate rule name 'good' (first defined on line 1)" == rule_set.issues[2].message
        assert rule_set.issues[1].text == "?x => ?y"
        assert rule_set.issues[0].describe().startswith("file:2: ")

    def test_strict(self):
        with pytest.raises(ParseError) as info:
            parse_rules("a: ?x ^ ?x => 0\n\nb: ?x ^", strict=True)
        assert info.value.line == 3
        with pytest.raises(ParseError, match="duplicate"):
            parse_rules("a: ?x ^ ?x => 0\na: ?x - ?x => 0", strict=True)

    def test_limits(self):
        many = "\n".join(f"r{i}: ?x ^ ?x => {i}" for i in range(MAX_RULES + 5))
        rule_set = parse_rules(many)
        assert len(rule_set.rules) == MAX_RULES
        assert "more than" in rule_set.issues[-1].message
        assert rule_set.issues[-1].message == (
            f"more than {MAX_RULES} rules; at least 5 rule line(s) from line {MAX_RULES + 1} on were ignored")
        padded = many + "\n\n# comment\n   \nbad +"
        assert "at least 6 rule line(s)" in parse_rules(padded).issues[-1].message
        with pytest.raises(ParseError):
            parse_rules(many, strict=True)
        long_line = "r: " + "?x + " * (MAX_TEXT_LENGTH // 5) + "?x => ?x"
        assert "longer than" in parse_rules(long_line).issues[0].message
        with pytest.raises(ParseError):
            parse_rules(long_line, strict=True)
        with pytest.raises(ParseError):
            parse_rules("#" * (MAX_RULES_TEXT + 1))

    @pytest.mark.parametrize("value", [None, 5, b"?x ^ ?x => 0", ["?x ^ ?x => 0"]])
    def test_non_text(self, value):
        with pytest.raises(ParseError):
            parse_rules(value)

    def test_rule_lists(self):
        rule_set = parse_rule_list(["?x ^ ?x => 0", "", "# comment", 5, "named: ?x - ?x => 0", "?x +"])
        assert [rule.name for rule in rule_set.rules] == ["user_1", "named"]
        assert [issue.line for issue in rule_set.issues] == [4, 6]
        assert "expected text" in rule_set.issues[0].message
        assert parse_rule_list(("?x ^ ?x => 0",)).rules[0].name == "user_1"
        with pytest.raises(ParseError):
            parse_rule_list("?x ^ ?x => 0")
        with pytest.raises(ParseError):
            parse_rule_list(5)
        with pytest.raises(ParseError):
            parse_rule_list([5], strict=True)
        rules = [f"r{i}: ?x ^ ?x => {i}" for i in range(MAX_RULES + 10)]
        assert len(parse_rule_list(rules).rules) == MAX_RULES
        issue = parse_rule_list(rules + ["", "# c", 5]).issues[-1]
        assert issue.line == MAX_RULES + 1
        assert issue.message == f"more than {MAX_RULES} rules; at least 11 rule line(s) from line {MAX_RULES + 1} on were ignored"
        # items past MAX_RULES + 1 are still parsed while the rule count is under the cap
        late = parse_rule_list([""] * (MAX_RULES + 5) + ["late: ?x - ?x => 0", "?x +"])
        assert [rule.name for rule in late.rules] == ["late"] and late.issues[0].line == MAX_RULES + 7
        assert len(parse_rule_list(iter(rules)).rules) == MAX_RULES  # any iterable, read lazily

    def test_rule_lists_longer_than_the_text_limit(self, monkeypatch):
        from il_rewrite.core import ruleset as ruleset_module

        monkeypatch.setattr(ruleset_module, "MAX_RULES_TEXT", 3)
        with pytest.raises(ParseError, match="more than 3 rule items"):
            parse_rule_list(["", "", "", "a: ?x - ?x => 0"])


class TestFormatRules:
    def test_canonical_text(self):
        rules = load_packs(["opaque_predicates"])[:2]
        text = format_rules(rules, header="Exported\nrules")
        assert text == (
            "# Exported\n# rules\n"
            "opaque_predicates.xor_self: ?x ^ ?x => 0\n"
            "opaque_predicates.or_not_self: ?x | ~?x => -1\n"
        )
        assert format_rules([]) == ""
        with pytest.raises(ConfigError):
            format_rules(["?x ^ ?x => 0"])  # type: ignore[list-item]

    def test_round_trip_of_every_bundled_rule(self):
        rules = load_packs(PACK_NAMES)
        assert parse_rules(format_rules(rules)).rules == rules

    def test_round_trip_fuzz(self):
        rng = random.Random(42)
        pool = list(load_packs(PACK_NAMES)) + [
            parse_rule("w: ?x & 0xff => ?x @ 8"),
            parse_rule("c: (?x & ?a:const) | (?x & ?b:const{complement ?a}) => ?x"),
            parse_rule("q: `odd name` ^ `odd name` => 0"),
        ]
        for _ in range(300):
            chosen = rng.sample(pool, rng.randrange(0, 12))
            assert parse_rules(format_rules(chosen, header="h" if rng.random() < 0.5 else None)).rules == tuple(chosen)


class TestBuildRuleSet:
    def test_order_and_sources(self):
        rule_set = build_rule_set(["mba_identities", "opaque_predicates"], ["mine: ?x * 1 => ?x"], "f: ?x + 0 => ?x\n")
        names = [rule.name for rule in rule_set.rules]
        assert names[:2] == ["mba_identities.add_from_xor_and", "mba_identities.and_from_or_xor"]
        assert names[-2:] == ["mine", "f"]
        assert rule_set.entries[-1].source == "file" and rule_set.entries[-2].source == "settings"
        assert rule_set.entries[0].source == "pack:mba_identities"

    def test_unknown_packs_are_reported(self):
        rule_set = build_rule_set(["nope", "opaque_predicates", "opaque_predicates"])
        assert len(rule_set.rules) == len(pack_rules("opaque_predicates"))
        assert rule_set.issues[0].source == "packs" and "unknown rule pack" in rule_set.issues[0].message

    def test_verification(self):
        rule_set = build_rule_set([], ["bad: ?x + ?y => ?x | ?y", "good: (?x | ?y) - (?x & ?y) => ?x ^ ?y",
                                       "m: ?x & 0xffffffff => ?x @ 32"], samples=500)
        assert [rule.name for rule in rule_set.rules] == ["good", "m"]
        assert rule_set.issues[0].message.startswith("rejected: NOT equivalent at 8 bits")
        unchecked = build_rule_set([], ["bad: ?x + ?y => ?x | ?y"], verify=False)
        assert [rule.name for rule in unchecked.rules] == ["bad"]
        widths = build_rule_set([], ["m: ?x & 0xffffffff => ?x"], samples=300, widths=(16, 32))
        assert [rule.name for rule in widths.rules] == ["m"]

    def test_name_clashes(self):
        rule_set = build_rule_set(["opaque_predicates"], ["opaque_predicates.xor_self: ?x - ?x => 0", "a: ?x ^ ?x => 0"],
                                  "a: ?x - ?x => 0\n", verify=False)
        messages = [issue.message for issue in rule_set.issues]
        assert any("already used by pack opaque_predicates" in message for message in messages)
        assert any("already used by settings line 2" in message for message in messages)

    def test_parse_problems_are_collected(self):
        rule_set = build_rule_set([], ["?x +"], "?x =>\n")
        assert [(issue.source, issue.line) for issue in rule_set.issues] == [("settings", 1), ("file", 1)]


def test_issue_describe():
    assert RuleIssue("packs", 0, "msg").describe() == "packs: msg"
    assert RuleIssue("file", 3, "msg").describe() == "file:3: msg"


#: The audit's hostile rules: their where clause can never be met, so every draw of every check fails.
HOSTILE = [f"r{i}: ?a:const + ?y => ?y + ?a where (?a & 1) == 2" for i in range(MAX_RULES)]
STOPPED = "not verified: verification was stopped before it finished"


class TestBoundedVerification:
    """User rules from a database or a project could make one compile verify for hours; now it is bounded."""

    def test_a_stop_signal_ends_verification_inside_a_check(self):
        rules = [text + " @ 16" for text in HOSTILE]  # 16 bits: too many inputs to enumerate, so they are sampled
        polls = []

        def should_stop():
            polls.append({frame.name for frame in traceback.extract_stack()})
            return len(polls) >= 10

        rule_set = build_rule_set([], rules, samples=2000, should_stop=should_stop)
        assert rule_set.rules == () and len(rule_set.issues) == len(rules)
        assert all(issue.message == STOPPED for issue in rule_set.issues)  # fails closed: none is used
        assert rule_set.incomplete and rule_set.interrupted
        assert len(polls) == 10  # nothing was checked after the signal
        assert "_check_sampled" in polls[-1]  # it fired inside the sampling loop of the first rule, not between rules

    @pytest.mark.parametrize("through", ["argument", "default"])
    def test_the_work_budget_bounds_a_build_without_a_stop_signal(self, monkeypatch, through):
        budgets = []

        class Recording(VerifyBudget):
            def __init__(self, limit):
                super().__init__(limit)
                budgets.append(self)

        monkeypatch.setattr(ruleset, "VerifyBudget", Recording)
        if through == "argument":
            rule_set = build_rule_set([], HOSTILE, samples=2000, work_limit=300_000)
        else:
            monkeypatch.setattr(ruleset, "MAX_VERIFY_WORK", 300_000)
            rule_set = build_rule_set([], HOSTILE, samples=2000)
        assert rule_set.rules == () and len(rule_set.issues) == len(HOSTILE)
        rejected = [issue for issue in rule_set.issues if issue.message.startswith("rejected: ")]
        skipped = [issue for issue in rule_set.issues if issue.message.startswith("not verified: ")]
        assert rejected and skipped and len(rejected) + len(skipped) == len(HOSTILE)
        assert "work budget of 300000 steps" in skipped[0].message
        assert rule_set.incomplete and not rule_set.interrupted
        (budget,) = budgets
        assert 300_000 < budget.spent <= 300_000 + 64  # charged every 64 points, then nothing more was checked

    def test_failing_rules_stop_at_their_first_failing_width(self, monkeypatch):
        calls = []
        original = ruleset.verify_rule

        def counting(rule, width, *args, **kwargs):
            calls.append((rule.name, width))
            return original(rule, width, *args, **kwargs)

        monkeypatch.setattr(ruleset, "verify_rule", counting)
        rule_set = build_rule_set([], ["bad: ?x + ?y => ?x | ?y", "good: (?x | ?y) - (?x & ?y) => ?x ^ ?y"],
                                  samples=500)
        assert calls == [("bad", 8), ("good", 8), ("good", 16), ("good", 32), ("good", 64)]
        assert rule_set.issues[0].message.startswith("rejected: NOT equivalent at 8 bits")
        assert [width for width, _ in rule_set.entries[0].verification] == [8, 16, 32, 64]

    def test_valid_rule_sets_are_unchanged_by_the_bounds(self):
        rules = ["good: (?x | ?y) - (?x & ?y) => ?x ^ ?y", "bad: ?x + ?y => ?x | ?y", "m: ?x & 0xffffffff => ?x @ 32",
                 "w: ?a:const + ?y => ?y + ?a where ?a == 3", "s: sx(?x) => zx(?x)"]
        plain = build_rule_set(["opaque_predicates"], rules, "f: ?x - ?x => 0\n", samples=300)
        watched = build_rule_set(["opaque_predicates"], rules, "f: ?x - ?x => 0\n", samples=300,
                                 should_stop=lambda: False, progress=lambda number, total: None)
        assert watched == plain and not plain.incomplete and not plain.interrupted

    def test_progress(self):
        seen = []
        build_rule_set([], ["a: ?x ^ ?x => 0", "?x +", "b: ?x - ?x => 0"], "c: ?x | 0 => ?x\n", samples=100,
                       progress=lambda number, total: seen.append((number, total)))
        assert seen == [(1, 3), (2, 3), (3, 3)]

    def test_after_a_stop_later_rules_are_still_checked_for_name_clashes(self):
        rule_set = build_rule_set(["opaque_predicates"], ["a: ?x ^ ?x => 0", "opaque_predicates.xor_self: ?x - ?x => 0"],
                                  should_stop=lambda: True)
        messages = [issue.message for issue in rule_set.issues]
        assert messages[0] == STOPPED and "already used by pack opaque_predicates" in messages[1]
        assert len(rule_set.rules) == len(pack_rules("opaque_predicates"))  # bundled rules need no verification

    def test_unverified_builds_ignore_the_bounds(self):
        rule_set = build_rule_set([], ["bad: ?x + ?y => ?x | ?y"], verify=False, should_stop=lambda: True, work_limit=1)
        assert [rule.name for rule in rule_set.rules] == ["bad"] and not rule_set.incomplete

    @pytest.mark.parametrize("kwargs", [{"should_stop": 5}, {"progress": "x"}, {"work_limit": 0}, {"work_limit": True},
                                        {"widths": (0,)}, {"widths": (8, 2048)}])
    def test_argument_validation(self, kwargs):
        with pytest.raises(ConfigError):
            build_rule_set([], ["bad: ?x + ?y => ?x | ?y"], samples=100, **kwargs)
