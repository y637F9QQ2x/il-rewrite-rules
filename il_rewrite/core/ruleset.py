"""Rule sets: the rules-file format and assembly of the active rules.

Rules file format (UTF-8 text, one rule per line)::

    # comment lines and blank lines are ignored
    xor_self: ?x ^ ?x => 0
    ?x - ?x => 0                      # unnamed rules are called <prefix>_<line>
    mask32: ?x & 0xffffffff => ?x @ 32

A ``#`` that starts a token begins a comment that runs to the end of the
line.  :func:`format_rules` writes canonical text that :func:`parse_rules`
reads back to equal rules.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from .equivalence import DEFAULT_WIDTHS, EquivalenceResult, Prover, verify_rule_widths
from .errors import ConfigError, ParseError
from .guard import RuleGuard
from .limits import MAX_RULES, MAX_RULES_TEXT, MAX_TEXT_LENGTH
from .pattern import is_valid_rule_name
from .rewriter import RewriteRule, parse_rule
from .rule_packs import pack_rules

__all__ = [
    "RuleIssue",
    "RuleEntry",
    "RuleSet",
    "parse_rules",
    "parse_rule_list",
    "format_rules",
    "build_rule_set",
    "make_guard",
    "is_pack_source",
]

_SNIPPET = 200


@dataclass(frozen=True)
class RuleIssue:
    """A rule that was rejected, and why."""

    source: str
    line: int
    message: str
    text: str = ""

    def describe(self) -> str:
        where = f"{self.source}:{self.line}" if self.line else self.source
        return f"{where}: {self.message}"


@dataclass(frozen=True)
class RuleEntry:
    """An accepted rule and where it came from.

    ``verification`` holds the load-time results (empty for bundled rules
    and for rules accepted without verification); ``verified`` tells which.
    """

    rule: RewriteRule
    source: str
    line: int
    verified: bool = False
    verification: Tuple[Tuple[int, EquivalenceResult], ...] = ()

    @property
    def from_pack(self) -> bool:
        return is_pack_source(self.source)


def is_pack_source(source: str) -> bool:
    """Whether a rule source names a bundled pack (``pack:<name>``)."""
    return isinstance(source, str) and source.startswith("pack:")


@dataclass(frozen=True)
class RuleSet:
    entries: Tuple[RuleEntry, ...] = ()
    issues: Tuple[RuleIssue, ...] = ()
    #: User or file rules skipped because an identical rule (same name and text) was already active.
    duplicates: int = 0

    @property
    def rules(self) -> Tuple[RewriteRule, ...]:
        return tuple(entry.rule for entry in self.entries)

    @property
    def user_entries(self) -> Tuple[RuleEntry, ...]:
        """Entries that come from settings or a rules file (not from a bundled pack)."""
        return tuple(entry for entry in self.entries if not entry.from_pack)


def _snippet(text: str) -> str:
    text = "".join(char if char.isprintable() else " " for char in text.strip())
    return text if len(text) <= _SNIPPET else text[: _SNIPPET - 3] + "..."


def _check_prefix(prefix: str) -> str:
    if not is_valid_rule_name(prefix):
        raise ConfigError(f"invalid rule name prefix {prefix!r}")
    return prefix


def _parse_lines(
    items: Iterable[Tuple[int, Any]],
    source: str,
    strict: bool,
    prefix: str,
) -> RuleSet:
    entries: List[RuleEntry] = []
    issues: List[RuleIssue] = []
    seen: Dict[str, int] = {}
    for number, raw in items:
        if not isinstance(raw, str):
            issue = RuleIssue(source, number, f"expected text, got {type(raw).__name__}")
            if strict:
                raise ParseError(issue.message, line=number)
            issues.append(issue)
            continue
        line = raw.rstrip("\r")
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if len(entries) >= MAX_RULES:
            message = f"more than {MAX_RULES} rules; the rest are ignored"
            if strict:
                raise ParseError(message, line=number)
            issues.append(RuleIssue(source, number, message))
            break
        if len(line) > MAX_TEXT_LENGTH:
            message = f"line is longer than {MAX_TEXT_LENGTH} characters"
            if strict:
                raise ParseError(message, line=number)
            issues.append(RuleIssue(source, number, message, _snippet(line)))
            continue
        try:
            rule = parse_rule(line, f"{prefix}_{number}")
        except ParseError as exc:
            if strict:
                raise exc.at_line(number) from None
            message = exc.message if exc.column is None else f"{exc.message} (column {exc.column})"
            issues.append(RuleIssue(source, number, message, _snippet(line)))
            continue
        if rule.name in seen:
            message = f"duplicate rule name {rule.name!r} (first defined on line {seen[rule.name]})"
            if strict:
                raise ParseError(message, line=number)
            issues.append(RuleIssue(source, number, message, _snippet(line)))
            continue
        seen[rule.name] = number
        entries.append(RuleEntry(rule, source, number))
    return RuleSet(tuple(entries), tuple(issues))


def parse_rules(text: Any, source: str = "<rules>", strict: bool = False, prefix: str = "rule") -> RuleSet:
    """Parse a rules file.

    In lenient mode (the default) every bad line is reported as a
    :class:`RuleIssue` and skipped; with ``strict=True`` the first problem
    raises :class:`~.errors.ParseError` with its line number.
    """
    if not isinstance(text, str):
        raise ParseError(f"expected text, got {type(text).__name__}")
    if len(text) > MAX_RULES_TEXT:
        raise ParseError(f"rules text is longer than {MAX_RULES_TEXT} characters")
    prefix = _check_prefix(prefix)
    if text.startswith("﻿"):
        text = text[1:]
    return _parse_lines(enumerate(text.split("\n"), 1), source, strict, prefix)


def parse_rule_list(rules: Any, source: str = "settings", strict: bool = False, prefix: str = "user") -> RuleSet:
    """Parse a list of rule strings (one rule per item; items are numbered from 1)."""
    if isinstance(rules, (str, bytes)) or not hasattr(rules, "__iter__"):
        raise ParseError("expected a list of rule strings")
    prefix = _check_prefix(prefix)
    items = []
    for number, item in enumerate(rules, 1):
        if number > MAX_RULES + 1:
            break
        items.append((number, item))
    return _parse_lines(items, source, strict, prefix)


def format_rules(rules: Iterable[RewriteRule], header: Optional[str] = None) -> str:
    """Canonical rules-file text for ``rules``."""
    lines: List[str] = []
    if header:
        for line in header.splitlines():
            lines.append(f"# {line}".rstrip())
    for rule in rules:
        if not isinstance(rule, RewriteRule):
            raise ConfigError(f"expected RewriteRule objects, got {type(rule).__name__}")
        lines.append(rule.text)
    return "\n".join(lines) + "\n" if lines else ""


def build_rule_set(
    packs: Sequence[str] = (),
    user_rules: Sequence[str] = (),
    file_text: Optional[str] = None,
    verify: bool = True,
    samples: int = 2000,
    seed: int = 0,
    widths: Sequence[int] = DEFAULT_WIDTHS,
    prover: Optional[Prover] = None,
) -> RuleSet:
    """Assemble the active rules: bundled packs first, then user rules, then file rules.

    User and file rules are checked with the equivalence checker when
    ``verify`` is true (at their own widths, else at ``widths``); rules that
    fail are dropped and reported.  Bundled rules are trusted (the test
    suite verifies them).  ``prover`` is an optional decision procedure
    for the checks (see :func:`~.equivalence.verify_rule`).  A later rule whose name is already taken is
    dropped and reported, unless it is identical to the active rule (an
    exported rules file loaded back), in which case it is skipped silently
    and counted in :attr:`RuleSet.duplicates`.
    """
    entries: List[RuleEntry] = []
    issues: List[RuleIssue] = []
    names: Dict[str, str] = {}
    active: Dict[str, RewriteRule] = {}
    duplicates = 0
    for pack in packs:
        try:
            loaded = pack_rules(pack)
        except ConfigError as exc:
            issues.append(RuleIssue("packs", 0, str(exc), _snippet(str(pack))))
            continue
        for index, rule in enumerate(loaded, 1):
            if rule.name not in names:
                names[rule.name] = f"pack {pack}"
                active[rule.name] = rule
                entries.append(RuleEntry(rule, f"pack:{pack}", index))
    candidates: List[RuleEntry] = []
    user = parse_rule_list(user_rules, "settings", prefix="user")
    issues.extend(user.issues)
    candidates.extend(user.entries)
    if file_text is not None:
        from_file = parse_rules(file_text, "file", prefix="file")
        issues.extend(from_file.issues)
        candidates.extend(from_file.entries)
    for entry in candidates:
        rule = entry.rule
        if rule.name in names:
            if active.get(rule.name) == rule:
                duplicates += 1
                continue
            issues.append(RuleIssue(entry.source, entry.line, f"rule name {rule.name!r} is already used by {names[rule.name]}", _snippet(rule.text)))
            continue
        verification: Tuple[Tuple[int, EquivalenceResult], ...] = ()
        if verify:
            results = verify_rule_widths(rule, rule.widths or tuple(widths), samples, seed, prover=prover)
            failed = [result for result in results.values() if not result.equivalent]
            if failed:
                issues.append(RuleIssue(entry.source, entry.line, f"rejected: {failed[0].describe()}", _snippet(rule.text)))
                continue
            verification = tuple(results.items())
        names[rule.name] = f"{entry.source} line {entry.line}"
        active[rule.name] = rule
        entries.append(RuleEntry(rule, entry.source, entry.line, verify, verification))
    return RuleSet(tuple(entries), tuple(issues), duplicates)


def make_guard(rule_set: RuleSet, samples: int = 2000, seed: int = 0, prover: Optional[Prover] = None) -> RuleGuard:
    """A :class:`~.guard.RuleGuard` that trusts what :func:`build_rule_set` checked.

    Bundled rules are trusted at the signatures the test suite verifies;
    verified user and file rules at the signatures their load-time check
    covered; rules accepted without verification everywhere.  Every other
    use is verified the first time it occurs (with ``prover``, if given).
    """
    guard = RuleGuard(samples, seed, prover)
    for entry in rule_set.entries:
        if entry.from_pack:
            guard.trust_standard(entry.rule)
        elif entry.verified:
            guard.trust_results(entry.rule, dict(entry.verification))
        else:
            guard.exempt(entry.rule)
    return guard
