from __future__ import annotations

import random

import pytest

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
