"""Findings and the Markdown/plain-text reports built from them.

Every piece of text that comes from a binary or from user rules is escaped
before it goes into Markdown, and reports are capped in size.  With links
enabled (:class:`ReportContext`), addresses become ``binaryninja://?expr=``
links, which Binary Ninja's report viewer navigates to.  :func:`findings_csv`
and :func:`findings_json` export findings for triage outside Binary Ninja.
"""

from __future__ import annotations

import csv
import dataclasses
import io
import json
from dataclasses import dataclass
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from .equivalence import EquivalenceResult
from .ruleset import RuleSet

__all__ = [
    "Finding",
    "AnalysisSummary",
    "ReportContext",
    "MAX_REPORT_ROWS",
    "limit_notes",
    "md_text",
    "md_code",
    "md_address",
    "render_findings",
    "render_verification",
    "render_rules",
    "render_test",
    "group_by_address",
    "findings_csv",
    "findings_json",
]

MAX_REPORT_ROWS = 2000
_MAX_CELL = 300
_MD_SPECIAL = frozenset("\\`*_[]<>|~")


@dataclass(frozen=True)
class Finding:
    """One simplified expression."""

    function: str
    function_start: int
    address: int
    before: str
    after: str
    rules: Tuple[str, ...]
    nodes_before: int = 0
    nodes_after: int = 0
    #: Whether single-use temporaries were substituted into ``before``.
    forwarded: bool = False


@dataclass(frozen=True)
class AnalysisSummary:
    functions: int = 0
    expressions: int = 0
    findings: int = 0
    errors: int = 0
    budget_exhausted: int = 0
    truncated: bool = False
    cancelled: bool = False
    #: Functions whose IL could not be obtained (analysis not finished, skipped or failed).
    functions_without_il: int = 0
    #: Findings that look through single-use temporaries (SSA forwarding).
    forwarded: int = 0
    #: The total finding limit of one run that stopped it (0: not reached).  ``truncated`` is then true too.
    total_limit: int = 0
    #: Functions not analysed because the run stopped at ``total_limit``.
    not_reached: int = 0
    #: Functions whose analysis stopped at the per-function finding limit.
    function_limited: Tuple[str, ...] = ()
    #: Functions whose analysis stopped at the IL node limit (the rest of each was not analysed).
    node_limited: Tuple[str, ...] = ()


def _limit_lines(summary: AnalysisSummary) -> List[Tuple[str, List[str]]]:
    """``(bullet, sub-bullets)`` saying which limit made ``summary`` incomplete."""
    if not summary.truncated:
        return []
    lines: List[Tuple[str, List[str]]] = []
    if summary.total_limit:
        text = f"finding limit reached: the run stopped after reaching the limit of {summary.total_limit} finding(s)"
        if summary.not_reached:
            text += f"; {summary.not_reached} function(s) were not analysed"
        lines.append((text, []))
    if summary.function_limited:
        lines.append((f"finding limit reached in {len(summary.function_limited)} function(s): the rest of each was "
                      "not analysed", _listed(summary.function_limited, "function(s)")))
    if summary.node_limited:
        lines.append((f"IL node limit reached in {len(summary.node_limited)} function(s): the rest of each was not "
                      "analysed", _listed(summary.node_limited, "function(s)")))
    return lines or [("finding limit reached", [])]


def limit_notes(summary: AnalysisSummary) -> List[str]:
    """One line per limit that made ``summary`` incomplete, function names included (empty when complete)."""
    notes = []
    for line, nested in _limit_lines(summary):
        notes.append(f"{line} ({', '.join(nested)})" if nested else line)
    return notes


@dataclass(frozen=True)
class ReportContext:
    """What a findings report says about the rules and the run, besides the findings.

    ``annotated`` is the number of addresses that received comments, or
    ``None`` when no comments were written; ``annotate_requested`` tells
    whether comments were wanted (so a cancelled run can say why there are
    none).  ``workflow_rewrites`` counts expressions the MLIL rewrite
    activity had already changed in the analysed functions.  ``preamble``
    lines are shown in bold before everything else.
    """

    rules_active: Optional[int] = None
    rejected: Tuple[str, ...] = ()
    notes: Tuple[str, ...] = ()
    blocked: Tuple[str, ...] = ()
    level: str = "MLIL"
    report_only: bool = False
    annotated: Optional[int] = None
    annotate_requested: bool = False
    workflow_rewrites: int = 0
    links: bool = True
    preamble: Tuple[str, ...] = ()
    #: Whether the run could write comments at all (Test a Rule never does).
    comments: bool = True


_MAX_LISTED = 10


def _clip(text: str, limit: int = _MAX_CELL) -> str:
    text = "".join(char if char.isprintable() else " " for char in str(text))
    return text if len(text) <= limit else text[: limit - 3] + "..."


def md_text(text: str) -> str:
    """Escape ``text`` for use as plain Markdown (including table cells)."""
    return "".join("\\" + char if char in _MD_SPECIAL else char for char in _clip(text))


def md_code(text: str, table: bool = True) -> str:
    """Inline code span holding ``text`` (pipes escaped when used in a table cell)."""
    clipped = _clip(text)
    longest = run = 0
    for char in clipped:
        run = run + 1 if char == "`" else 0
        longest = max(longest, run)
    fence = "`" * (longest + 1)
    body = clipped.replace("|", "\\|") if table else clipped
    if body.startswith("`") or body.endswith("`") or body.startswith(" ") or body.endswith(" "):
        body = f" {body} "
    return f"{fence}{body}{fence}"


def md_address(address: int, links: bool = True) -> str:
    """``address`` in hex, as a link Binary Ninja navigates to when ``links`` is true."""
    text = f"{address:#x}"
    return f"[{text}](binaryninja://?expr={text})" if links else text


def _listed(items: Sequence[str], what: str) -> List[str]:
    # Names come from the binary: clip them (no line breaks, bounded length) for logs and plain text too.
    shown = [_clip(item) for item in items[:_MAX_LISTED]]
    if len(items) > _MAX_LISTED:
        shown.append(f"... and {len(items) - _MAX_LISTED} more {what}")
    return shown


def _context_lines(summary: AnalysisSummary, context: ReportContext) -> List[Tuple[str, List[str]]]:
    """``(bullet, sub-bullets)`` pairs describing the rules and the run."""
    lines: List[Tuple[str, List[str]]] = []
    if context.rules_active is not None:
        text = f"{context.rules_active} active rule(s)"
        if context.rejected:
            text += f"; {len(context.rejected)} rule(s) rejected (see Show Active Rules)"
        lines.append((text, _listed(context.rejected, "problem(s)")))
    if context.blocked:
        lines.append((f"{len(context.blocked)} rule use(s) blocked: the rule is wrong, or cannot be checked, at those "
                      "widths",
                      _listed(context.blocked, "blocked use(s)")))
    for note in context.notes:
        lines.append((note, []))
    if summary.functions_without_il:
        lines.append((f"{summary.functions_without_il} function(s) had no {context.level} (analysis not finished, "
                      "skipped or failed); try again after analysis completes", []))
    if summary.forwarded:
        lines.append((f"{summary.forwarded} finding(s) look through single-use temporaries; their Before column "
                      "shows the expression with those temporaries substituted", []))
    if context.workflow_rewrites:
        lines.append((f"the MLIL rewrite activity had already changed {context.workflow_rewrites} expression(s) in "
                      "these functions; findings are computed on the current, rewritten IL "
                      "(see Show IL Rewrites Applied to Current Function)", []))
    if not context.comments:
        return lines
    if context.annotated:
        lines.append((f"wrote comments at {context.annotated} address(es) (undo with Ctrl+Z, or use "
                      "Remove IL Rewrite Comments)", []))
    elif context.annotate_requested and summary.cancelled:
        lines.append(("no comments were written because the run was cancelled", []))
    elif context.report_only and not context.annotate_requested:
        lines.append(("comments not written (il_rewrite.annotate is off)", []))
    return lines


def render_findings(
    title: str,
    findings: Sequence[Finding],
    summary: Optional[AnalysisSummary] = None,
    limit: int = MAX_REPORT_ROWS,
    context: Optional[ReportContext] = None,
) -> Tuple[str, str]:
    """Markdown and plain-text reports of ``findings``."""
    summary = summary or AnalysisSummary(findings=len(findings))
    links = context.links if context is not None else False
    shown = list(findings[: max(0, limit)])
    status = []
    if summary.cancelled:
        status.append("cancelled before completion")
    # An incomplete run found at least this many: the analysis stopped at a limit.
    header = (
        ("at least " if summary.truncated else "")
        + f"{summary.findings} simplification(s) in {summary.functions} function(s); "
        f"{summary.expressions} expression(s) examined"
    )
    extras = []
    if summary.errors:
        extras.append(f"{summary.errors} expression(s) could not be read")
    if summary.budget_exhausted:
        extras.append(f"{summary.budget_exhausted} match search(es) hit the step budget")
    md: List[str] = [f"# {md_text(title)}", ""]
    text: List[str] = [title, ""]
    if context is not None:
        for line in context.preamble:
            md.extend([f"**{md_text(line)}**", ""])
            text.extend([line, ""])
        if context.report_only:
            note = (f"Report only: the {context.level} was not changed. To rewrite the MLIL during analysis, use "
                    "Rewrite IL of Current Function or enable analysis.plugins.ilRewriteRules.")
            md.extend([f"*{md_text(note)}*", ""])
            text.extend([note, ""])
    md.extend([md_text(header) + ".", ""])
    text.append(header + ".")
    bullets: List[Tuple[str, List[str]]] = [(line, []) for line in extras + status]
    bullets.extend(_limit_lines(summary))
    if context is not None:
        bullets.extend(_context_lines(summary, context))
    for line, nested in bullets:
        md.append(f"- {md_text(line)}")
        text.append(f"- {line}")
        for item in nested:
            md.append(f"    - {md_text(item)}")
            text.append(f"    - {item}")
    if bullets:
        md.append("")
    if not shown:
        if context is not None and context.rules_active is not None:
            empty = f"No expression was simplified by the {context.rules_active} active rule(s)."
        else:
            empty = "No expression was simplified by the active rules."
        md.append(md_text(empty))
        text.append(empty)
        return "\n".join(md) + "\n", "\n".join(text) + "\n"
    md.append("| Address | Function | Before | After | Rules |")
    md.append("| --- | --- | --- | --- | --- |")
    text.append("")
    for finding in shown:
        rules = ", ".join(finding.rules) + (" (through temporaries)" if finding.forwarded else "")
        function = md_text(finding.function)
        if links:
            function = f"[{function}](binaryninja://?expr={finding.function_start:#x})"
        md.append(
            f"| {md_address(finding.address, links)} | {function} | {md_code(finding.before)} | "
            f"{md_code(finding.after)} | {md_text(rules)} |"
        )
        text.append(f"{finding.address:#x}  {_clip(finding.function)}: {_clip(finding.before)}  =>  {_clip(finding.after)}  [{_clip(rules)}]")
    hidden = len(findings) - len(shown)
    if hidden > 0:
        md.append("")
        md.append(f"... and {hidden} more.")
        text.append(f"... and {hidden} more.")
    return "\n".join(md) + "\n", "\n".join(text) + "\n"


def _not_shown(md: List[str], text: List[str], total: int, what: str) -> None:
    """Note the rows a :data:`MAX_REPORT_ROWS` cap left out of a list of ``total`` items."""
    hidden = total - MAX_REPORT_ROWS
    if hidden > 0:
        note = f"... and {hidden} more {what} (not shown)."
        md.extend(["", md_text(note)])
        text.append(note)


def _passed(by_width: Mapping[int, EquivalenceResult]) -> str:
    """Summary of results that all passed; widths at which the rule cannot match are listed apart."""
    applies = {width: result for width, result in by_width.items() if not result.vacuous}
    skipped = ", ".join(str(width) for width, result in by_width.items() if result.vacuous)
    if not applies:
        return f"the rule cannot match at {skipped} bits (nothing to check)"
    widths = ", ".join(str(width) for width in applies)
    kinds = sorted({"exhaustive" if r.exhaustive else ("proved by SMT, " if r.proved else "") + f"{r.samples} samples"
                    for r in applies.values()})
    text = f"equivalent at {widths} bits ({', '.join(kinds)})"
    return text + (f"; cannot match at {skipped} bits" if skipped else "")


def render_verification(
    title: str,
    results: Sequence[Tuple[str, str, Mapping[int, EquivalenceResult]]],
    cancelled: bool = False,
) -> Tuple[str, str]:
    """Report of ``(rule name, rule text, {width: result})`` triples (``cancelled``: the run stopped early)."""
    failed = sum(1 for _, _, by_width in results if any(not r.equivalent for r in by_width.values()))
    header = f"{len(results)} rule(s) checked, {failed} failed."
    if cancelled:
        header += " Cancelled before every rule was checked."
    md: List[str] = [f"# {md_text(title)}", "", md_text(header), ""]
    text: List[str] = [title, "", header, ""]
    if results:
        md.append("| Rule | Result | Details |")
        md.append("| --- | --- | --- |")
    for name, rule_text, by_width in results[:MAX_REPORT_ROWS]:
        bad = [result for result in by_width.values() if not result.equivalent]
        widths = ", ".join(str(width) for width in by_width)
        if bad:
            verdict = "FAIL"
            details = "; ".join(result.describe() for result in bad)
        else:
            verdict = "pass"
            details = _passed(by_width)
        md.append(f"| {md_code(rule_text)} | {verdict} | {md_text(details)} |")
        text.append(f"[{verdict}] {_clip(name)}: {_clip(details, 1000)}")
    _not_shown(md, text, len(results), "checked rule(s)")
    return "\n".join(md) + "\n", "\n".join(text) + "\n"


def render_rules(title: str, rule_set: RuleSet, blocked: Sequence[str] = (),
                 blocked_dropped: int = 0) -> Tuple[str, str]:
    """Report of the active rules, of the rejected ones and of uses the guard blocked.

    ``blocked_dropped`` counts blocked uses the guard refused but did not record (its list is capped).
    """
    rules = rule_set.entries
    header = f"{len(rules)} active rule(s), {len(rule_set.issues)} problem(s)."
    md: List[str] = [f"# {md_text(title)}", "", md_text(header), ""]
    text: List[str] = [title, "", header, ""]
    if rule_set.duplicates:
        note = (f"{rule_set.duplicates} rule(s) from settings or the rules file were identical to active rules "
                "(for example bundled rules in an exported file) and were skipped.")
        md.extend([md_text(note), ""])
        text.extend([note, ""])
    if rules:
        md.append("| Rule | Source | Terminates by |")
        md.append("| --- | --- | --- |")
    for entry in rules[:MAX_REPORT_ROWS]:
        how = "shrinking" if entry.rule.shrinking else "fire limit"
        where = entry.source if not entry.line else f"{entry.source}:{entry.line}"
        md.append(f"| {md_code(entry.rule.text)} | {md_text(where)} | {how} |")
        text.append(f"{_clip(entry.rule.text, 1000)}    [{where}, {how}]")
    _not_shown(md, text, len(rules), "active rule(s)")
    if rule_set.issues:
        md.append("")
        md.append("## Problems")
        md.append("")
        text.append("")
        text.append("Problems:")
        for issue in rule_set.issues[:MAX_REPORT_ROWS]:
            md.append(f"- {md_text(issue.describe())}" + (f": {md_code(issue.text, table=False)}" if issue.text else ""))
            text.append(f"- {_clip(issue.describe(), 1000)}" + (f": {_clip(issue.text)}" if issue.text else ""))
        _not_shown(md, text, len(rule_set.issues), "problem(s)")
    if blocked:
        md.extend(["", "## Blocked uses", "",
                   "These rules were not applied at the listed widths, because the check at that width failed or the "
                   "width was unknown:", ""])
        text.extend(["", "Blocked uses:"])
        for line in blocked[:MAX_REPORT_ROWS]:
            md.append(f"- {md_text(line)}")
            text.append(f"- {_clip(line, 1000)}")
        _not_shown(md, text, len(blocked), "blocked use(s)")
    if blocked_dropped > 0:
        if not blocked:
            md.extend(["", "## Blocked uses"])
            text.extend(["", "Blocked uses:"])
        note = f"At least {blocked_dropped} more use(s) were blocked (not listed)."
        md.extend(["", md_text(note)])
        text.append(note)
    return "\n".join(md) + "\n", "\n".join(text) + "\n"


def render_test(
    title: str,
    rule_text: str,
    results: Mapping[int, EquivalenceResult],
    findings: Sequence[Finding],
    summary: Optional[AnalysisSummary] = None,
    context: Optional[ReportContext] = None,
) -> Tuple[str, str]:
    """One report for Test a Rule: the verification verdict first, then where the rule applies."""
    failed = [result for result in results.values() if not result.equivalent]
    if not results:
        verdict = "not checked (the test was cancelled before the rule was verified)."
    elif failed:
        verdict = (f"FAIL: this rule is NOT sound ({failed[0].describe()}). The places below show where it would "
                   "fire, but its result would be wrong there.")
    else:
        verdict = f"pass: {_passed(results)}."
    base = context or ReportContext()
    merged = dataclasses.replace(base, preamble=(f"Rule: {rule_text}", f"Verification {verdict}"))
    return render_findings(title, findings, summary, MAX_REPORT_ROWS, merged)


_FORMULA_START = ("=", "+", "-", "@", "\t", "\r")


def _csv_text(value: str) -> str:
    """``value`` with a leading ``'`` when a spreadsheet would read it as a formula."""
    return "'" + value if value.startswith(_FORMULA_START) else value


#: Starts of expression text that the DSL printer never produces, so they can only come from opaque IL text (the
#: binary's symbols); ``-``, ``+`` and ``@`` are left alone.
_EXPRESSION_FORMULA_START = ("=", "\t", "\r")


def _csv_expression(value: str) -> str:
    """Expression ``value`` with a leading ``'`` when it starts like a formula that only opaque text can produce."""
    return "'" + value if value.startswith(_EXPRESSION_FORMULA_START) else value


class _RowWriter:
    """``csv.writer`` that quotes every field of a row holding a carriage return or line feed.

    With ``lineterminator="\\n"``, Python 3.10's minimal quoting does not quote
    a field holding a bare ``\\r`` (3.11 and later do), so such a row would
    split when read back.  Quoting those rows in full gives the same, valid
    CSV on every version.
    """

    def __init__(self, stream: io.StringIO) -> None:
        self._minimal = csv.writer(stream, lineterminator="\n")
        self._quoted = csv.writer(stream, lineterminator="\n", quoting=csv.QUOTE_ALL)

    def writerow(self, row: Sequence[object]) -> None:
        breaks = any("\r" in text or "\n" in text for text in map(str, row))
        (self._quoted if breaks else self._minimal).writerow(row)


def findings_csv(findings: Iterable[Finding]) -> str:
    """CSV text (header row first) with one line per finding.

    ``forwarded`` is ``true`` when single-use temporaries were substituted
    into ``before``: that expression then does not occur in the IL as such.
    A function name (it comes from the binary's symbols) that a spreadsheet
    would evaluate as a formula is written with a leading ``'``; the
    expression columns are written as they are (``-x`` is an expression),
    except that one starting with ``=``, a tab or a carriage return (which
    only opaque IL text, from the binary's symbols, can produce) also gets
    a leading ``'``.
    """
    buffer = io.StringIO()
    writer = _RowWriter(buffer)
    writer.writerow(["function", "function_start", "address", "before", "after", "rules", "nodes_before", "nodes_after",
                     "forwarded"])
    for item in findings:
        writer.writerow([_csv_text(item.function), f"{item.function_start:#x}", f"{item.address:#x}",
                         _csv_expression(item.before), _csv_expression(item.after), " ".join(item.rules),
                         item.nodes_before, item.nodes_after, "true" if item.forwarded else "false"])
    return buffer.getvalue()


def findings_json(findings: Iterable[Finding]) -> str:
    """JSON text: a list of objects with the fields of :class:`Finding`.

    ``forwarded`` is ``true`` when single-use temporaries were substituted
    into ``before`` (see :func:`findings_csv`).
    """
    rows = [
        {
            "function": item.function,
            "function_start": item.function_start,
            "address": item.address,
            "before": item.before,
            "after": item.after,
            "rules": list(item.rules),
            "nodes_before": item.nodes_before,
            "nodes_after": item.nodes_after,
            "forwarded": item.forwarded,
        }
        for item in findings
    ]
    return json.dumps(rows, indent=2, ensure_ascii=False) + "\n"


def group_by_address(findings: Iterable[Finding]) -> Dict[Tuple[int, int], List[Finding]]:
    """Findings keyed by ``(function start, address)``, in input order."""
    grouped: Dict[Tuple[int, int], List[Finding]] = {}
    for finding in findings:
        grouped.setdefault((finding.function_start, finding.address), []).append(finding)
    return grouped

