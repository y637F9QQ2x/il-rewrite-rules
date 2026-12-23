from __future__ import annotations

import csv
import io

from il_rewrite.core.equivalence import EquivalenceResult, verify_rule_widths
from il_rewrite.core.report import (
    MAX_REPORT_ROWS,
    AnalysisSummary,
    Finding,
    findings_csv,
    group_by_address,
    md_code,
    md_text,
    render_findings,
    render_rules,
    render_verification,
)
from il_rewrite.core.ruleset import RuleSet, build_rule_set, parse_rules


def finding(address=0x1004, before="a ^ a", after="0", rules=("xor_self",), function="sub_1000"):
    return Finding(function, 0x1000, address, before, after, tuple(rules))


def test_md_text():
    assert md_text("a|b*c_d`e[f]<g>~h\\") == "a\\|b\\*c\\_d\\`e\\[f\\]\\<g\\>\\~h\\\\"
    assert md_text("line\nbreak") == "line break"
    assert md_text("x" * 400).endswith("...") and len(md_text("x" * 400)) == 300


def test_md_code():
    assert md_code("a | b") == "`a \\| b`"
    assert md_code("a | b", table=False) == "`a | b`"
    assert md_code("x`y") == "``x`y``"
    assert md_code("`x") == "`` `x ``"
    assert md_code("a``b") == "```a``b```"


def test_findings_report():
    findings = [finding(), finding(0x1008, "x | ~x", "-1", ("or_not_self",)), finding(0x100C, "p|q", "r`s", ())]
    summary = AnalysisSummary(functions=1, expressions=12, findings=3, errors=2, budget_exhausted=1, truncated=True, cancelled=True)
    markdown, text = render_findings("Report | title", findings, summary)
    assert markdown.startswith("# Report \\| title\n")
    assert "3 simplification(s) in 1 function(s); 12 expression(s) examined." in markdown
    assert "| 0x1004 | sub\\_1000 | `a ^ a` | `0` | xor\\_self |" in markdown
    assert "``r`s``" in markdown and "`p\\|q`" in markdown
    for line in ("2 expression(s) could not be read", "1 match search(es) hit the step budget",
                 "cancelled before completion", "finding limit reached"):
        assert line in text
    assert "0x1008  sub_1000: x | ~x  =>  -1  [or_not_self]" in text


def test_findings_report_limits():
    many = [finding(0x1000 + i) for i in range(5)]
    markdown, text = render_findings("T", many, limit=2)
    assert "... and 3 more." in markdown and "... and 3 more." in text
    empty_md, empty_text = render_findings("T", [])
    assert "No expression was simplified" in empty_md and "No expression was simplified" in empty_text


def test_verification_report():
    good = verify_rule_widths("?x ^ ?x => 0", samples=300)
    bad = {8: EquivalenceResult(False, 8, 3, counterexample=(("?x", 1),), lhs=1, rhs=0, reason="the two sides differ")}
    markdown, text = render_verification("Verify", [("r1", "r1: ?x ^ ?x => 0", good), ("r2", "r2: ?x => 0", bad)])
    assert "2 rule(s) checked, 1 failed." in markdown
    assert "| `r1: ?x ^ ?x => 0` | pass | equivalent at 8, 16, 32, 64 bits" in markdown
    assert "exhaustive" in markdown and "300 samples" in markdown
    assert "[FAIL] r2: NOT equivalent at 8 bits: the two sides differ; counterexample ?x = 1 gives 1 vs 0" in text
    assert "| Rule |" not in render_verification("V", [])[0]


def test_rules_report():
    rule_set = build_rule_set(["opaque_predicates"], ["swap: ?x + ?y => ?y + ?x", "?x |"], verify=False)
    markdown, text = render_rules("Rules", rule_set)
    assert "8 active rule(s), 1 problem(s)." in markdown
    assert "| `swap: ?x + ?y => ?y + ?x` | settings:1 | fire limit |" in markdown
    assert "pack:opaque\\_predicates:1 | shrinking |" in markdown
    assert "## Problems" in markdown and "settings:2: unexpected end of input" in text
    assert "`?x |`" in markdown
    plain = render_rules("Rules", build_rule_set([], []))[0]
    assert "0 active rule(s)" in plain and "Problems" not in plain
    assert "not shown" not in markdown + text and "not listed" not in markdown + text


def test_verification_report_notes_rows_past_the_cap():
    good = verify_rule_widths("?x ^ ?x => 0", samples=50)
    bad = {8: EquivalenceResult(False, 8, 3, counterexample=(("?x", 1),), lhs=1, rhs=0, reason="the two sides differ")}
    results = [(f"r{i}", f"r{i}: ?x ^ ?x => 0", good) for i in range(MAX_REPORT_ROWS)] + [("last", "last: ?x => 0", bad)]
    markdown, text = render_verification("Verify", results)
    assert f"{MAX_REPORT_ROWS + 1} rule(s) checked, 1 failed." in markdown
    assert "[FAIL] last" not in text
    assert "... and 1 more checked rule(s) (not shown)." in markdown and "... and 1 more checked rule(s) (not shown)." in text
    full = render_verification("Verify", results[:MAX_REPORT_ROWS])
    assert "not shown" not in full[0] + full[1]


def test_rules_report_notes_rules_problems_and_blocked_uses_past_the_cap():
    rules = "\n".join(f"r{i}: ?x ^ ?x => {i}" for i in range(1000))
    many = RuleSet(parse_rules(rules).entries * 3, parse_rules("?x |\n" * (MAX_REPORT_ROWS + 3)).issues)
    assert len(many.entries) > MAX_REPORT_ROWS and len(many.issues) == MAX_REPORT_ROWS + 3
    blocked = tuple(f"use{i} at 128 bits: NOT equivalent" for i in range(MAX_REPORT_ROWS + 4))
    markdown, text = render_rules("Rules", many, blocked)
    hidden = len(many.entries) - MAX_REPORT_ROWS
    for output in (markdown, text):
        assert f"... and {hidden} more active rule(s) (not shown)." in output
        assert "... and 3 more problem(s) (not shown)." in output
        assert "... and 4 more blocked use(s) (not shown)." in output
    assert f"use{MAX_REPORT_ROWS}" not in text and "not listed" not in text


def test_rules_report_counts_blocked_uses_the_guard_did_not_record():
    markdown, text = render_rules("Rules", build_rule_set([], []), ("w at 128 bits: NOT equivalent",), 7)
    for output in (markdown, text):
        assert "At least 7 more use(s) were blocked (not listed)." in output
    assert markdown.index("## Blocked uses") < markdown.index("At least 7")
    markdown, text = render_rules("Rules", build_rule_set([], []), (), 2)
    assert "## Blocked uses" in markdown and "Blocked uses:" in text and "At least 2 more" in text
    assert "not listed" not in render_rules("Rules", build_rule_set([], []), ("w",), 0)[0]


def test_group_by_address():
    items = [finding(0x10), finding(0x20), finding(0x10, after="1")]
    grouped = group_by_address(items)
    assert list(grouped) == [(0x1000, 0x10), (0x1000, 0x20)]
    assert [f.after for f in grouped[(0x1000, 0x10)]] == ["0", "1"]


def _csv_rows(text):
    return list(csv.reader(io.StringIO(text, newline="")))


def test_csv_quotes_a_bare_carriage_return_on_every_python_version():
    """Python 3.10 leaves a field with a bare CR unquoted under minimal quoting; the row must still read back."""
    text = findings_csv([Finding("a\rb", 0x1000, 0x1004, "-x", "x", ("r",))])
    rows = _csv_rows(text)
    assert len(rows) == 2
    assert rows[1][0] == "a\rb" and rows[1][3] == "-x" and rows[1][4] == "x"
    assert rows[0][0] == "function"


def test_csv_neutralises_formulas_in_function_names_only():
    text = findings_csv([Finding('=HYPERLINK("http://x")', 0x1000, 0x1004, "-x", "+y", ("r",)),
                         Finding("sub_1000", 0x1000, 0x1008, "@p", "x", ())])
    rows = _csv_rows(text)
    assert len(rows) == 3
    assert rows[1][0].startswith("'=") and rows[1][0] == "'" + '=HYPERLINK("http://x")'
    assert rows[1][3] == "-x" and rows[1][4] == "+y"  # expression text is kept as it is
    assert rows[2][0] == "sub_1000" and rows[2][3] == "@p"
    for name in ("+a", "-a", "@a", "\ta"):
        assert _csv_rows(findings_csv([Finding(name, 0, 0, "a", "b", ())]))[1][0] == "'" + name
    assert "\r" not in findings_csv([finding()]) and findings_csv([finding()]).count("\n") == 2


def test_csv_neutralises_formulas_that_only_opaque_text_can_start():
    text = findings_csv([Finding("f", 0, 0, '=HYPERLINK("http://x")(y) ^ 0', '=HYPERLINK("http://x")(y)', ("r",)),
                         Finding("g", 0, 4, "\tx", "\rx", ())])
    rows = _csv_rows(text)
    assert rows[1][3] == "'" + '=HYPERLINK("http://x")(y) ^ 0' and rows[1][4] == "'" + '=HYPERLINK("http://x")(y)'
    assert rows[2][3] == "'\tx" and rows[2][4] == "'\rx"


def test_limit_reasons_are_reported_apart():
    from il_rewrite.core.report import limit_notes

    names = tuple(f"f{i} at {i:#x}" for i in range(12))
    summary = AnalysisSummary(functions=12, findings=7, truncated=True, total_limit=7, not_reached=3,
                              function_limited=names[:1], node_limited=names)
    markdown, text = render_findings("t", [finding()], summary)
    assert "at least 7 simplification(s) in 12 function(s)" in text
    assert ("- finding limit reached: the run stopped after reaching the limit of 7 finding(s); 3 function(s) were "
            "not analysed") in text
    assert "- finding limit reached in 1 function(s): the rest of each was not analysed" in text
    assert "- IL node limit reached in 12 function(s): the rest of each was not analysed" in text
    assert "    - f9 at 0x9" in text and "    - ... and 2 more function(s)" in text
    assert "IL node limit reached" in markdown
    notes = limit_notes(summary)
    assert len(notes) == 3 and notes[1].endswith("(f0 at 0x0)")
    assert limit_notes(AnalysisSummary(findings=1)) == []
    assert limit_notes(AnalysisSummary(truncated=True)) == ["finding limit reached"]


def test_listed_names_are_clipped_in_notes_and_plain_text():
    from il_rewrite.core.report import limit_notes

    hostile = "f\nfake line\r\n" + "A" * 100000 + " at 0x0"
    summary = AnalysisSummary(functions=1, findings=1, truncated=True, function_limited=(hostile,))
    notes = limit_notes(summary)
    assert len(notes) == 1 and "\n" not in notes[0] and "\r" not in notes[0] and len(notes[0]) < 500
    markdown, text = render_findings("t", [finding()], summary)
    nested = [line for line in text.split("\n") if line.startswith("    - ")]
    assert len(nested) == 1 and len(nested[0]) < 320 and nested[0].endswith("...")
    assert "\nfake line" not in text and "\nfake line" not in markdown


def test_total_limit_without_unreached_functions():
    summary = AnalysisSummary(functions=1, findings=2, truncated=True, total_limit=2)
    _, text = render_findings("t", [finding()], summary)
    assert "- finding limit reached: the run stopped after reaching the limit of 2 finding(s)\n" in text
    assert "were not analysed" not in text
