"""Report context (rules, problems, annotations, links), Test a Rule reports, exports, rule-set bookkeeping."""

from __future__ import annotations

import csv
import io
import json

from il_rewrite.core.config import EngineConfig, normalize_config
from il_rewrite.core.equivalence import EquivalenceResult, verify_rule_widths
from il_rewrite.core.report import (
    AnalysisSummary,
    Finding,
    ReportContext,
    findings_csv,
    findings_json,
    md_address,
    render_findings,
    render_rules,
    render_test,
)
from il_rewrite.core.rewriter import parse_rule
from il_rewrite.core.ruleset import build_rule_set, format_rules, is_pack_source, make_guard


def finding(address=0x1004, before="a ^ a", after="0", rules=("xor_self",), forwarded=False):
    return Finding("sub_1000", 0x1000, address, before, after, tuple(rules), 3, 1, forwarded)


class TestFindingsReport:
    def test_links(self):
        assert md_address(0x401000) == "[0x401000](binaryninja://?expr=0x401000)"
        assert md_address(0x10, links=False) == "0x10"
        markdown, text = render_findings("T", [finding()], context=ReportContext())
        assert "| [0x1004](binaryninja://?expr=0x1004) | [sub\\_1000](binaryninja://?expr=0x1000) |" in markdown
        assert "binaryninja://" not in text

    def test_report_only_note_and_rule_counts(self):
        context = ReportContext(rules_active=9, rejected=("settings:1: rejected: NOT equivalent",), report_only=True,
                                annotated=1, annotate_requested=True)
        markdown, text = render_findings("T", [finding()], AnalysisSummary(1, 4, 1), context=context)
        assert "Report only: the MLIL was not changed." in text
        assert "9 active rule(s); 1 rule(s) rejected (see Show Active Rules)" in text
        assert "    - settings:1: rejected: NOT equivalent" in text
        assert "wrote comments at 1 address(es) (undo with Ctrl+Z" in text
        assert "*Report only" in markdown

    def test_empty_report_names_the_rule_count(self):
        _, text = render_findings("T", [], context=ReportContext(rules_active=9, report_only=True))
        assert "No expression was simplified by the 9 active rule(s)." in text
        assert "comments not written (il_rewrite.annotate is off)" in text

    def test_cancelled_run_explains_missing_comments(self):
        summary = AnalysisSummary(1, 2, 0, cancelled=True)
        _, text = render_findings("T", [], summary, context=ReportContext(annotate_requested=True, report_only=True))
        assert "no comments were written because the run was cancelled" in text

    def test_other_context_lines(self):
        summary = AnalysisSummary(3, 10, 1, functions_without_il=2, forwarded=1)
        many = tuple(f"problem {i}" for i in range(14))
        context = ReportContext(rules_active=2, rejected=many, notes=("rules file: cannot read x",),
                                blocked=("wide at 128 bits: NOT equivalent",), level="HLIL", workflow_rewrites=4)
        _, text = render_findings("T", [finding(forwarded=True)], summary, context=context)
        assert "2 function(s) had no HLIL" in text
        assert "1 finding(s) look through single-use temporaries" in text
        assert "had already changed 4 expression(s)" in text
        assert "1 rule use(s) blocked" in text and "rules file: cannot read x" in text
        assert "... and 4 more problem(s)" in text
        assert "[xor_self (through temporaries)]" in text

    def test_preamble(self):
        markdown, text = render_findings("T", [], context=ReportContext(preamble=("Rule: x", "Verification pass")))
        assert "**Rule: x**" in markdown and text.splitlines()[2] == "Rule: x"


class TestTestReport:
    def test_pass(self):
        results = verify_rule_widths("?x ^ ?x => 0", None, 200)
        markdown, _ = render_test("Test", "t: ?x ^ ?x => 0", results, [finding()])
        assert "Verification pass: equivalent at 8, 16, 32, 64 bits" in markdown
        assert "`a ^ a`" in markdown

    def test_fail_is_shown_first(self):
        bad = {8: EquivalenceResult(False, 8, 3, counterexample=(("?x", 1),), lhs=1, rhs=0, reason="the two sides differ")}
        _, text = render_test("Test", "t: ?x => 0", bad, [finding()], context=ReportContext(rules_active=1))
        assert text.index("FAIL: this rule is NOT sound") < text.index("0x1004")
        assert "its result would be wrong there" in text


    def test_cancelled_before_verification(self):
        _, text = render_test("Test", "t: ?x => 0", {}, [], context=ReportContext(comments=False, report_only=True))
        assert "Verification not checked (the test was cancelled" in text
        assert "comments not written" not in text and "wrote comments" not in text


class TestExports:
    def test_csv(self):
        text = findings_csv([finding(), finding(0x2000, "x,y", 'q"r', ("a", "b"))])
        rows = list(csv.reader(io.StringIO(text)))
        assert rows[0][:3] == ["function", "function_start", "address"]
        assert rows[2][2:6] == ["0x2000", "x,y", 'q"r', "a b"]

    def test_csv_marks_findings_through_temporaries(self):
        text = findings_csv([finding(), finding(0x2000, "(a + 1) ^ (a + 1)", forwarded=True)])
        rows = list(csv.reader(io.StringIO(text)))
        assert rows[0][-1] == "forwarded" and len(rows[0]) == 9
        assert [row[-1] for row in rows[1:]] == ["false", "true"]
        assert all(len(row) == len(rows[0]) for row in rows)
        assert list(csv.reader(io.StringIO(findings_csv([])))) == [rows[0]]

    def test_json(self):
        data = json.loads(findings_json([finding()]))
        assert data == [{"function": "sub_1000", "function_start": 0x1000, "address": 0x1004, "before": "a ^ a",
                         "after": "0", "rules": ["xor_self"], "nodes_before": 3, "nodes_after": 1,
                         "forwarded": False}]
        assert json.loads(findings_json([])) == []

    def test_json_marks_findings_through_temporaries(self):
        data = json.loads(findings_json([finding(forwarded=True), finding(0x2000)]))
        assert [row["forwarded"] for row in data] == [True, False]
        assert data[0]["forwarded"] is True


class TestRuleSets:
    def test_exported_pack_rules_load_back_silently(self):
        packs = build_rule_set(["opaque_predicates"])
        text = format_rules(packs.rules)
        loaded = build_rule_set(["opaque_predicates"], file_text=text)
        assert loaded.issues == () and loaded.duplicates == 7 and len(loaded.entries) == 7
        markdown, _ = render_rules("R", loaded)
        assert "7 rule(s) from settings or the rules file were identical to active rules" in markdown

    def test_conflicting_names_are_still_reported(self):
        loaded = build_rule_set(["opaque_predicates"], ["opaque_predicates.xor_self: ?x - ?x => 0"])
        assert loaded.duplicates == 0 and "already used by pack opaque_predicates" in loaded.issues[0].message

    def test_entries_and_guard(self):
        rule_set = build_rule_set(["opaque_predicates"], ["mine: ?x * 1 => ?x"], "wild: ?x + ?y => ?x | ?y\n",
                                  verify=False)
        assert [entry.from_pack for entry in rule_set.entries][-2:] == [False, False]
        assert [entry.rule.name for entry in rule_set.user_entries] == ["mine", "wild"]
        assert is_pack_source("pack:x") and not is_pack_source("settings") and not is_pack_source(None)
        guard = make_guard(rule_set, 100)
        assert guard.allows(rule_set.user_entries[1].rule, 0, 32, ())  # unverified rules are exempt
        verified = build_rule_set([], ["mine: ?x * 1 => ?x"], samples=100)
        entry = verified.entries[0]
        assert entry.verified and dict(entry.verification)[32].equivalent
        guard = make_guard(verified, 100)
        assert guard.allows(entry.rule, 0, 32, ()) and guard.verified == 0
        assert guard.allows(entry.rule, 0, 24, ()) and guard.verified == 1

    def test_blocked_section(self):
        markdown, text = render_rules("R", build_rule_set([]), ("wide at 128 bits: NOT equivalent",))
        assert "## Blocked uses" in markdown and "- wide at 128 bits: NOT equivalent" in text


class TestConfig:
    def test_new_settings(self):
        config, warnings = normalize_config({"forwardTemporaries": False, "analysisLevel": "HLIL "})
        assert config.forward is False and config.level == "hlil" and warnings == ()
        config, warnings = normalize_config({"analysisLevel": "llil"})
        assert config.level == "mlil" and "analysisLevel" in warnings[0]
        config, warnings = normalize_config({"analysisLevel": 5, "forwardTemporaries": "no"})
        assert config.level == "mlil" and config.forward is True and len(warnings) == 2
        assert EngineConfig().forward is True and EngineConfig().level == "mlil"

    def test_rules_key_ignores_the_new_settings(self):
        assert EngineConfig().rules_key() == EngineConfig(forward=False, level="hlil").rules_key()


def test_rule_text_round_trip_with_new_features():
    rule = parse_rule("r: sx.q(?x::32) + ?c:const => zx.q(?x) where pow2(?c) @ 64")
    assert parse_rule(rule.text) == rule
